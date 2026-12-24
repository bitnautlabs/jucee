static uint64_t ergo_weight_row_bytes(uint32_t qt, uint32_t full_in_dim) {
    if (qt == 30u) return (uint64_t)full_in_dim * 2u;
    if (qt == 16u) return (full_in_dim % 256u == 0u) ? ((uint64_t)full_in_dim / 256u) * 66u : 0u;
    if (qt == 10u) return (full_in_dim % 256u == 0u) ? ((uint64_t)full_in_dim / 256u) * 84u : 0u;
    if (qt == 39u) return (full_in_dim % 32u == 0u) ? ((uint64_t)full_in_dim / 32u) * 17u : 0u;
    if (qt == 8u) return (full_in_dim % 32u == 0u) ? ((uint64_t)full_in_dim / 32u) * 34u : 0u;
    return 0u;
}

static id<MTLBuffer> g_ergo_zero_ids_buf;
static id<MTLBuffer> g_ergo_attn_scratch_buf;
static NSUInteger g_ergo_attn_scratch_bytes;
static id<MTLBuffer> g_ergo_moe_pairs_buf;
static id<MTLBuffer> g_ergo_moe_tiles_buf;
static id<MTLBuffer> g_ergo_moe_indirect_buf;

static void ergo_metal_release_scratch(void) {
    g_ergo_zero_ids_buf = nil;
    g_ergo_attn_scratch_buf = nil;
    g_ergo_attn_scratch_bytes = 0;
    g_ergo_moe_pairs_buf = nil;
    g_ergo_moe_tiles_buf = nil;
    g_ergo_moe_indirect_buf = nil;
}

static bool ergo_moe_tiled_scratch_ready(void) {
    if (g_ergo_moe_pairs_buf && g_ergo_moe_tiles_buf && g_ergo_moe_indirect_buf) return true;
    if (!g_device) return false;
    if (!g_ergo_moe_pairs_buf)
        g_ergo_moe_pairs_buf = [g_device newBufferWithLength:256u * sizeof(uint32_t)
                                                     options:MTLResourceStorageModePrivate];
    if (!g_ergo_moe_tiles_buf)
        g_ergo_moe_tiles_buf = [g_device newBufferWithLength:256u * 4u * sizeof(uint32_t)
                                                     options:MTLResourceStorageModePrivate];
    if (!g_ergo_moe_indirect_buf)
        g_ergo_moe_indirect_buf = [g_device newBufferWithLength:6u * sizeof(uint32_t)
                                                        options:MTLResourceStorageModePrivate];
    return g_ergo_moe_pairs_buf != nil && g_ergo_moe_tiles_buf != nil && g_ergo_moe_indirect_buf != nil;
}

static id<MTLBuffer> ergo_attn_scratch_buffer(NSUInteger need_bytes) {
    if (need_bytes == 0) return nil;
    if (g_ergo_attn_scratch_buf && g_ergo_attn_scratch_bytes >= need_bytes)
        return g_ergo_attn_scratch_buf;
    if (!g_device) return nil;
    NSUInteger alloc = need_bytes < (1024u * 1024u) ? (1024u * 1024u) : need_bytes;
    id<MTLBuffer> buf = [g_device newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
    if (!buf) return nil;
    g_ergo_attn_scratch_buf = buf;
    g_ergo_attn_scratch_bytes = alloc;
    return g_ergo_attn_scratch_buf;
}

static int ergo_encode_rows_buffers(
        const ds4_ergo_args  *args,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *aux,
        const ds4_gpu_tensor *x,
        id<MTLBuffer>         w_buf,
        uint64_t              w_off,
        id<MTLBuffer>         v_buf,
        uint64_t              v_off,
        const ds4_gpu_tensor *map) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!args || !out || !ds4_gpu_tensor_buffer(out) || args->rows == 0) return 0;
    id<MTLBuffer> out_buf = ds4_gpu_tensor_buffer(out);
    uint64_t out_off = ds4_gpu_tensor_offset(out);
    id<MTLBuffer> aux_buf = aux && ds4_gpu_tensor_buffer(aux) ? ds4_gpu_tensor_buffer(aux) : out_buf;
    uint64_t aux_off = aux && ds4_gpu_tensor_buffer(aux) ? ds4_gpu_tensor_offset(aux) : out_off;
    id<MTLBuffer> x_buf = x && ds4_gpu_tensor_buffer(x) ? ds4_gpu_tensor_buffer(x) : out_buf;
    uint64_t x_off = x && ds4_gpu_tensor_buffer(x) ? ds4_gpu_tensor_offset(x) : out_off;
    if (!w_buf) { w_buf = out_buf; w_off = out_off; }
    if (!v_buf) { v_buf = out_buf; v_off = out_off; }
    id<MTLBuffer> map_buf = map && ds4_gpu_tensor_buffer(map) ? ds4_gpu_tensor_buffer(map) : out_buf;
    uint64_t map_off = map && ds4_gpu_tensor_buffer(map) ? ds4_gpu_tensor_offset(map) : out_off;
    const bool aligned16 = ((out_off | aux_off | x_off | w_off | v_off) & 15u) == 0u;
    @autoreleasepool {
        if (args->op == DS4_ERGO_ATTN && aligned16 &&
            (args->head_dim == 128u || args->head_dim == 64u) &&
            args->heads > 0u && args->kv_heads > 0u &&
            (args->heads % args->kv_heads) == 0u && (args->rows % args->heads) == 0u) {
            const uint32_t b = args->rows / args->heads;
            if (b <= 8u || (b <= 16u && args->pos + b > 128u)) {
                id<MTLComputePipelineState> p_red = ds4_gpu_get_pipeline("kernel_ergo_attn_decode_reduce");
                const uint32_t gqa = args->heads / args->kv_heads;
                const bool use_gqa = ds4_gpu_env_bool("DS4_ERGO_ATTN_GQA") != 0;
                const bool use_nax = use_gqa && b >= 2u && b * gqa >= 16u &&
                    ds4_gpu_mpp_available() && ds4_gpu_env_bool("DS4_ERGO_ATTN_GQA_NAX") != 0;
                id<MTLComputePipelineState> p_part = nil;
                bool gqa_ok = false, nax_ok = false;
                uint32_t bt = b == 1u ? 1u : 4u;
                if (use_nax) {
                    p_part = ds4_gpu_get_pipeline(args->head_dim == 64u
                        ? "kernel_ergo_attn_decode_nax_part_d64"
                        : "kernel_ergo_attn_decode_nax_part_d128");
                    nax_ok = p_part != nil;
                    gqa_ok = nax_ok;
                }
                if (!p_part && use_gqa) {
                    const char *gname = args->head_dim == 64u
                        ? (bt == 1u ? "kernel_ergo_attn_decode_gqa_part_d64_b1"
                                    : "kernel_ergo_attn_decode_gqa_part_d64_b4")
                        : (bt == 1u ? "kernel_ergo_attn_decode_gqa_part_d128_b1"
                                    : "kernel_ergo_attn_decode_gqa_part_d128_b4");
                    p_part = ds4_gpu_get_pipeline(gname);
                    gqa_ok = p_part != nil;
                }
                if (!p_part) p_part = ds4_gpu_get_pipeline("kernel_ergo_attn_decode_part");
                if (p_part && p_red) {
                    const uint32_t last_pos = args->pos + b - 1u;
                    const uint32_t max_kv = args->window && last_pos + 1u > args->window ? args->window : last_pos + 1u;
                    uint32_t n_splits = 1u;
                    MTLSize grid;
                    MTLSize tptg;
                    if (gqa_ok) {
                        const uint32_t grid_x = nax_ok ? (b * gqa + 63u) / 64u : (b + bt - 1u) / bt;
                        const uint32_t grid_y = nax_ok ? args->kv_heads : args->kv_heads * ((gqa + 7u) / 8u);
                        const uint32_t base_tgs = grid_x * grid_y;
                        const uint32_t max_splits = 64u;
                        n_splits = max_kv >= 128u ? (max_kv + 127u) / 128u : 1u;
                        if (max_kv >= 256u) {
                            uint32_t want = (320u + base_tgs - 1u) / base_tgs;
                            const uint32_t by_min = max_kv / 32u;
                            if (want > by_min) want = by_min;
                            if (want > n_splits) n_splits = want;
                        }
                        if (n_splits > max_splits) n_splits = max_splits;
                        if (n_splits == 0u) n_splits = 1u;
                        grid = MTLSizeMake(grid_x, grid_y, n_splits);
                        tptg = MTLSizeMake(nax_ok ? 128 : 256, 1, 1);
                    } else {
                        n_splits = max_kv >= 64u ? (max_kv + 63u) / 64u : 1u;
                        if (n_splits > 32u) n_splits = 32u;
                        const uint32_t max_sp = 1024u / (b * args->heads);
                        if (max_sp >= 1u && n_splits > max_sp) n_splits = max_sp;
                        if (n_splits == 0u) n_splits = 1u;
                        grid = MTLSizeMake(args->heads, b, n_splits);
                        tptg = MTLSizeMake(128, 1, 1);
                    }
                    id<MTLBuffer> scratch = out_buf;
                    if (n_splits > 1u) {
                        const NSUInteger need = (NSUInteger)((uint64_t)args->rows * n_splits * (args->head_dim + 2u) * sizeof(float));
                        scratch = ergo_attn_scratch_buffer(need);
                        if (!scratch) {
                            scratch = out_buf;
                            n_splits = 1u;
                            grid.depth = 1u;
                        }
                    }
                    int owned = 0;
                    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
                    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
                    if (!enc) return 0;
                    [enc setComputePipelineState:p_part];
                    [enc setBytes:args length:sizeof(*args) atIndex:0];
                    [enc setBuffer:out_buf offset:out_off atIndex:1];
                    [enc setBuffer:aux_buf offset:aux_off atIndex:2];
                    [enc setBuffer:x_buf offset:x_off atIndex:3];
                    [enc setBuffer:scratch offset:0 atIndex:4];
                    [enc dispatchThreadgroups:grid
                         threadsPerThreadgroup:tptg];
                    if (n_splits > 1u) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        ds4_ergo_args rargs = *args;
                        rargs.used = n_splits;
                        [enc setComputePipelineState:p_red];
                        [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
                        [enc setBuffer:out_buf offset:out_off atIndex:1];
                        [enc setBuffer:scratch offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(args->heads, b, 1)
                             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return ds4_gpu_finish_command_buffer(cb, owned, "Ergo attn decode");
                }
            } else {
                const bool use_nax = args->head_dim == 128u && ds4_gpu_mpp_available() &&
                    ds4_gpu_env_bool("DS4_ERGO_ATTN_NAX") != 0;
                const bool use_m3 = args->head_dim == 128u && !g_quality_mode && !ds4_gpu_mpp_available() &&
                    ds4_gpu_env_bool("DS4_ERGO_ATTN_M3") != 0;
                id<MTLComputePipelineState> p_pf = use_nax
                    ? ds4_gpu_get_pipeline("kernel_ergo_attn_prefill_nax")
                    : (use_m3 ? ds4_gpu_get_pipeline("kernel_ergo_attn_prefill_m3") : nil);
                const bool nax_ok = use_nax && p_pf != nil;
                const bool m3_ok = use_m3 && p_pf != nil;
                if (!p_pf) p_pf = ds4_gpu_get_pipeline("kernel_ergo_attn_prefill");
                if (p_pf) {
                    int owned = 0;
                    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
                    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
                    if (!enc) return 0;
                    [enc setComputePipelineState:p_pf];
                    [enc setBytes:args length:sizeof(*args) atIndex:0];
                    [enc setBuffer:out_buf offset:out_off atIndex:1];
                    [enc setBuffer:aux_buf offset:aux_off atIndex:2];
                    [enc setBuffer:x_buf offset:x_off atIndex:3];
                    if (nax_ok) {
                        [enc dispatchThreadgroups:MTLSizeMake((b + 63u) / 64u, args->heads, 1)
                             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (m3_ok) {
                        [enc dispatchThreadgroups:MTLSizeMake((b + 31u) / 32u, args->heads, 1)
                             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((b + 7u) / 8u, args->heads, 1)
                             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return ds4_gpu_finish_command_buffer(
                        cb, owned, nax_ok ? "Ergo attn prefill nax" : m3_ok ? "Ergo attn prefill m3" : "Ergo attn prefill");
                }
            }
        }
        if ((args->op == DS4_ERGO_NORM || args->op == DS4_ERGO_MIX || args->op == DS4_ERGO_ROUTE) &&
            aligned16 && args->dim >= 512u && (args->dim % 4u) == 0u) {
            id<MTLComputePipelineState> p_norm = ds4_gpu_get_pipeline("kernel_ergo_norm_wide");
            if (p_norm) {
                int owned = 0;
                id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
                id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
                if (!enc) return 0;
                [enc setComputePipelineState:p_norm];
                [enc setBytes:args length:sizeof(*args) atIndex:0];
                [enc setBuffer:out_buf offset:out_off atIndex:1];
                [enc setBuffer:aux_buf offset:aux_off atIndex:2];
                [enc setBuffer:x_buf offset:x_off atIndex:3];
                [enc setBuffer:w_buf offset:w_off atIndex:4];
                [enc setBuffer:v_buf offset:v_off atIndex:5];
                [enc setBuffer:map_buf offset:map_off atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(args->rows, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                return ds4_gpu_finish_command_buffer(cb, owned, "Ergo norm wide");
            }
        }
        if ((args->op == DS4_ERGO_RELU2 || args->op == DS4_ERGO_SUM) &&
            aligned16 && args->dim >= 4u && (args->dim % 4u) == 0u) {
            id<MTLComputePipelineState> p_elem = ds4_gpu_get_pipeline("kernel_ergo_elem_wide");
            if (p_elem) {
                int owned = 0;
                id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
                id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
                if (!enc) return 0;
                [enc setComputePipelineState:p_elem];
                [enc setBytes:args length:sizeof(*args) atIndex:0];
                [enc setBuffer:out_buf offset:out_off atIndex:1];
                [enc setBuffer:aux_buf offset:aux_off atIndex:2];
                [enc setBuffer:x_buf offset:x_off atIndex:3];
                [enc setBuffer:w_buf offset:w_off atIndex:4];
                [enc setBuffer:v_buf offset:v_off atIndex:5];
                [enc setBuffer:map_buf offset:map_off atIndex:6];
                const uint32_t dim4 = args->dim / 4u;
                [enc dispatchThreadgroups:MTLSizeMake((dim4 + 255u) / 256u, args->rows, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                return ds4_gpu_finish_command_buffer(cb, owned, "Ergo elem wide");
            }
        }
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_ergo_rows");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:sizeof(*args) atIndex:0];
        [enc setBuffer:out_buf offset:out_off atIndex:1];
        [enc setBuffer:aux_buf offset:aux_off atIndex:2];
        [enc setBuffer:x_buf offset:x_off atIndex:3];
        [enc setBuffer:w_buf offset:w_off atIndex:4];
        [enc setBuffer:v_buf offset:v_off atIndex:5];
        [enc setBuffer:map_buf offset:map_off atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((args->rows + 3u) / 4u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo rows");
    }
}

// layer: own: Ergo row dispatcher with tensor weights for BF16-bounded norms, ReLU2, residual mix, and BF16-KV attention
int ds4_gpu_ergo_rows_tensor(
        const ds4_ergo_args  *args,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *aux,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *w,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *map) {
    id<MTLBuffer> w_buf = w ? ds4_gpu_tensor_buffer(w) : nil;
    uint64_t w_off = w_buf ? ds4_gpu_tensor_offset(w) : 0;
    id<MTLBuffer> v_buf = v ? ds4_gpu_tensor_buffer(v) : nil;
    uint64_t v_off = v_buf ? ds4_gpu_tensor_offset(v) : 0;
    return ergo_encode_rows_buffers(args, out, aux, x, w_buf, w_off, v_buf, v_off, map);
}

// layer: own: Ergo row dispatcher binding zero-copy mapped model norm and residual weights directly into kernel_ergo_rows
int ds4_gpu_ergo_rows_map(
        const ds4_ergo_args  *args,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *aux,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              w_offset,
        uint64_t              w_bytes,
        uint64_t              v_offset,
        uint64_t              v_bytes,
        const ds4_gpu_tensor *v_tensor,
        const ds4_gpu_tensor *map) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    id<MTLBuffer> w_buf = nil;
    uint64_t w_off = 0;
    if (w_bytes > 0) {
        if (!model_map || w_offset > model_size || w_bytes > model_size - w_offset) return 0;
        w_buf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, w_bytes, &w_off);
        if (!w_buf) return 0;
    }
    id<MTLBuffer> v_buf = nil;
    uint64_t v_off = 0;
    if (v_bytes > 0) {
        if (!model_map || v_offset > model_size || v_bytes > model_size - v_offset) return 0;
        v_buf = ds4_gpu_wrap_model_range(model_map, model_size, v_offset, v_bytes, &v_off);
        if (!v_buf) return 0;
    } else if (v_tensor && ds4_gpu_tensor_buffer(v_tensor)) {
        v_buf = ds4_gpu_tensor_buffer(v_tensor);
        v_off = ds4_gpu_tensor_offset(v_tensor);
    }
    return ergo_encode_rows_buffers(args, out, aux, x, w_buf, w_off, v_buf, v_off, map);
}

static id<MTLBuffer> ergo_zero_ids_buffer(void) {
    if (!g_ergo_zero_ids_buf && g_device) {
        int32_t zeros[8] = {0};
        g_ergo_zero_ids_buf = [g_device newBufferWithBytes:zeros
                                                    length:sizeof(zeros)
                                                   options:MTLResourceStorageModeShared];
    }
    return g_ergo_zero_ids_buf;
}

static int ergo_encode_bf16_mv_wide_chunks(
        ds4_gpu_tensor       *out,
        id<MTLBuffer>         w_buf,
        uint64_t              w_off,
        const ds4_gpu_tensor *x,
        uint32_t              full_in_dim,
        uint32_t              k_off,
        uint32_t              width,
        uint32_t              rows,
        uint32_t              out_stride,
        uint32_t              out_col0,
        uint32_t              batch) {
    if (batch < 2u || (width % 8u) != 0u || (full_in_dim % 8u) != 0u || (k_off % 8u) != 0u) return 0;
    const NSUInteger x_base = ds4_gpu_tensor_offset(x);
    const NSUInteger out_base = ds4_gpu_tensor_offset(out);
    if ((x_base & 15u) != 0u || (((w_off + (uint64_t)k_off * 2u) & 15u) != 0u)) return 0;
    @autoreleasepool {
        const uint32_t mv_args[8] = {
            full_in_dim, k_off, width, rows, out_stride, out_col0, 0u, 0u,
        };
        id<MTLBuffer> x_buf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> out_buf = ds4_gpu_tensor_buffer(out);
        id<MTLComputePipelineState> pipes[3] = { nil, nil, nil };
        uint32_t takes[3] = { 0u, 0u, 0u };
        uint32_t n_uniq = 0u;
        for (uint32_t done = 0u; done < batch;) {
            const uint32_t rem = batch - done;
            const uint32_t take = (rem > 16u && rem - 16u == 1u) ? 9u : (rem > 16u ? 16u : rem);
            bool seen = false;
            for (uint32_t u = 0u; u < n_uniq; u++) if (takes[u] == take) seen = true;
            if (!seen) {
                if (n_uniq >= 3u) return 0;
                char kname[64];
                if (take <= 8u) snprintf(kname, sizeof(kname), "kernel_ergo_bf16_mv_wide_t%u", take);
                else snprintf(kname, sizeof(kname), "kernel_ergo_bf16_mv_wide1_t%u", take);
                id<MTLComputePipelineState> p = ds4_gpu_get_pipeline(kname);
                if (!p) return 0;
                takes[n_uniq] = take;
                pipes[n_uniq++] = p;
            }
            done += take;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setBytes:mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:w_buf offset:(NSUInteger)w_off atIndex:1];
        for (uint32_t done = 0u; done < batch;) {
            const uint32_t rem = batch - done;
            const uint32_t take = (rem > 16u && rem - 16u == 1u) ? 9u : (rem > 16u ? 16u : rem);
            id<MTLComputePipelineState> p = nil;
            for (uint32_t u = 0u; u < n_uniq; u++) if (takes[u] == take) { p = pipes[u]; break; }
            const uint32_t rtg = take <= 8u ? 8u : 4u;
            [enc setComputePipelineState:p];
            [enc setBuffer:x_buf offset:x_base + (NSUInteger)((uint64_t)done * width * sizeof(float)) atIndex:2];
            [enc setBuffer:out_buf offset:out_base + (NSUInteger)((uint64_t)done * out_stride * sizeof(float)) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((rows + rtg - 1u) / rtg, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            done += take;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo BF16 wide mv");
    }
}

static int ergo_encode_q8_0_rows(
        ds4_gpu_tensor       *out,
        id<MTLBuffer>         w_buf,
        uint64_t              w_off,
        uint64_t              row_stride,
        const ds4_gpu_tensor *x,
        uint32_t              width,
        uint32_t              rows,
        uint32_t              batch) {
    ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
    if (rows > 65536u) dispatch.nsg = 8;
    dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_k(dispatch.nsg, width);
    ds4_gpu_q8_0_matvec_args args = ds4_gpu_make_q8_0_mv_args(width, rows);
    args.nb01 = row_stride;
    bool measured = false;
    const char picked = batch >= 2u ? ds4_gpu_q8_exact_rows_form(batch, width, rows, true, &measured) : 'g';
    id<MTLComputePipelineState> regs = picked == 'r' ? ds4_gpu_q8_rows_pipeline(true, dispatch.nsg, false) : nil;
    const bool tok = batch >= 2u && picked == 't';
    if (batch >= 2u) ds4_gpu_q8_exact_rows_say(regs ? 'r' : tok ? 't' : 'g', measured, batch, width, rows);
    char tok_fn[40];
    snprintf(tok_fn, sizeof(tok_fn), "kernel_mul_mv_q8_0_f32_tok%u", (unsigned)batch);
    id<MTLComputePipelineState> pipeline = regs ? nil : ds4_gpu_get_mul_mv_pipeline(
        batch == 1u ? dispatch.function_name : tok ? tok_fn : "kernel_mul_mv_q8_0_f32_grid_rows", dispatch.nsg);
    if (!regs && !pipeline) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x), outbuf = ds4_gpu_tensor_buffer(out);
    if (regs) {
        ds4_gpu_encode_q8_0_mv_rows(cb, regs, args, dispatch.nsg, false, batch, rows, w_buf, (NSUInteger)w_off,
                                    xbuf, ds4_gpu_tensor_offset(x), outbuf, ds4_gpu_tensor_offset(out));
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo Q8_0 rows");
    }
    args.ne11 = args.ne1 = (int32_t)batch;
    args.nb12 = args.nb13 = (uint64_t)batch * width * sizeof(float);
    args.nr0 = dispatch.nr0;
    const NSUInteger groups = ((NSUInteger)rows + (NSUInteger)dispatch.nr0 - 1u) / (NSUInteger)dispatch.nr0;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:w_buf offset:(NSUInteger)w_off atIndex:1];
    [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
    [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
    [enc setThreadgroupMemoryLength:tok ? dispatch.smem * batch : dispatch.smem atIndex:0];
    [enc dispatchThreadgroups:batch == 1u || tok ? MTLSizeMake(groups, 1, 1) : MTLSizeMake(batch, groups, 1)
         threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dispatch.nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, "Ergo Q8_0 rows");
}

static int ergo_encode_q8_0_staged_bf16(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        wbuf,
        NSUInteger           woff,
        uint64_t             stride,
        uint32_t             width,
        uint32_t             rows,
        id<MTLBuffer>        xbuf,
        NSUInteger           xoff,
        id<MTLBuffer>        outbuf,
        NSUInteger           outoff,
        uint32_t             out_stride,
        uint32_t             out_col0,
        uint32_t             batch) {
    if (!cb || !wbuf || !xbuf || !outbuf || g_quality_mode ||
        batch == 0u || batch > (uint32_t)INT32_MAX ||
        width == 0u || width > (uint32_t)INT32_MAX || (width % 32u) != 0u ||
        rows == 0u || rows > (uint32_t)INT32_MAX || (rows % 64u) != 0u ||
        stride < (uint64_t)(width / 32u) * 34u || (stride & 1u) != 0u ||
        out_col0 > out_stride || rows > out_stride - out_col0 ||
        (xoff & 15u) != 0u || (outoff & 3u) != 0u || (woff & 1u) != 0u) {
        return 0;
    }
    const NSUInteger w_bytes = [wbuf length];
    const uint64_t w_need = (uint64_t)(rows - 1u) * stride + (uint64_t)(width / 32u) * 34u;
    if (woff > w_bytes || w_need > (uint64_t)(w_bytes - woff)) return 0;
    const NSUInteger out_bytes = [outbuf length];
    if (outoff > out_bytes || (uint64_t)batch * (uint64_t)out_stride > (uint64_t)(out_bytes - outoff) / sizeof(float)) {
        return 0;
    }
    const uint64_t span = (uint64_t)batch * width;
    ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(width, rows, batch, stride);
    args.dst_nb1 = out_stride;
    args.nb10 = sizeof(uint16_t);
    args.nb11 = (uint64_t)width * sizeof(uint16_t);
    args.nb12 = span * sizeof(uint16_t);
    args.nb13 = args.nb12;
    const uint32_t split = ds4_core_mm_k_partitions(&args, 1u);
    const bool mpp = ds4_gpu_mpp_available() != 0 && (width % 64u) == 0u;
    const uint32_t bm = mpp ? 64u : (batch <= 32u ? 32u : 64u);
    const char *kname = mpp
        ? (split > 1u ? "kernel_ergo_q8_0_bf16_staged_split" : "kernel_ergo_q8_0_bf16_staged")
        : (bm == 32u
            ? (split > 1u ? "kernel_ergo_q8_0_bf16_m3_split_bm32" : "kernel_ergo_q8_0_bf16_m3_bm32")
            : (split > 1u ? "kernel_ergo_q8_0_bf16_m3_split_bm64" : "kernel_ergo_q8_0_bf16_m3_bm64"));
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kname);
    id<MTLComputePipelineState> sum = split > 1u ? ds4_gpu_get_pipeline("kernel_core_mm_splitk_sum") : nil;
    if (!pipeline || (split > 1u && !sum)) return 0;
    const uint64_t out_elems = (uint64_t)batch * (uint64_t)rows;
    if (split > 1u &&
        (out_elems > (uint64_t)NSUIntegerMax / ((uint64_t)split * sizeof(float)) ||
         !ds4_gpu_ensure_scratch_buffer(&g_core_mm_split_part, &g_core_mm_split_part_bytes,
                                        (NSUInteger)(out_elems * (uint64_t)split * sizeof(float)),
                                        "core matmul K partials"))) {
        return 0;
    }
    id<MTLBuffer> bfbuf = ds4_core_mm_ensure_bf16_x(cb, xbuf, xoff, span);
    if (!bfbuf) return 0;
    const NSUInteger dst_off = outoff + (NSUInteger)((uint64_t)out_col0 * sizeof(float));
    const int32_t k_part = (int32_t)(width / split);
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wbuf offset:woff atIndex:1];
    [enc setBuffer:bfbuf offset:0 atIndex:2];
    if (split > 1u) [enc setBuffer:g_core_mm_split_part offset:0 atIndex:3];
    else            [enc setBuffer:outbuf offset:dst_off atIndex:3];
    [enc setBytes:&k_part length:sizeof(k_part) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(((uint64_t)batch + (uint64_t)bm - 1u) / (uint64_t)bm),
                                          (NSUInteger)(rows / 64u),
                                          split)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    if (split > 1u) {
        const uint32_t p[4] = { rows, batch, split, out_stride };
        enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:sum];
        [enc setBuffer:g_core_mm_split_part offset:0 atIndex:0];
        [enc setBuffer:outbuf offset:dst_off atIndex:1];
        [enc setBytes:p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + 63u) / 64u, (NSUInteger)batch, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
    }
    return 1;
}

static int ergo_encode_project_buffer(
        ds4_gpu_tensor       *out,
        id<MTLBuffer>         w_buf,
        uint64_t              w_off,
        const ds4_gpu_tensor *x,
        uint32_t              qt,
        uint32_t              full_in_dim,
        uint32_t              k_off,
        uint32_t              width,
        uint32_t              rows,
        uint32_t              out_stride,
        uint32_t              out_col0,
        uint32_t              batch) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !w_buf || !x || !ds4_gpu_tensor_buffer(out) || !ds4_gpu_tensor_buffer(x)) return 0;
    if (rows == 0 || width == 0 || batch == 0 || out_stride < out_col0 + rows) return 0;
    if (k_off > full_in_dim || width > full_in_dim - k_off) return 0;
    const bool sliced = k_off != 0u || width != full_in_dim;
    const bool q8 = qt == 8u;
    if (sliced && qt != 30u && !(q8 && (k_off % 32u) == 0u && (width % 32u) == 0u)) return 0;
    const uint64_t stride = ergo_weight_row_bytes(qt, full_in_dim);
    if (stride == 0 || stride > UINT32_MAX) return 0;
    if (q8) {
        w_off += (uint64_t)k_off / 32u * 34u;
        k_off = 0u;
    }
    const uint64_t need_out = (uint64_t)batch * out_stride * sizeof(float);
    const uint64_t need_x = (uint64_t)batch * width * sizeof(float);
    if (ds4_gpu_tensor_bytes(out) < need_out || ds4_gpu_tensor_bytes(x) < need_x) return 0;

    const bool contiguous = k_off == 0u && width == full_in_dim && out_stride == rows && out_col0 == 0u;
    const char *wide_env = getenv("DS4_ERGO_BF16_MV_WIDE");
    const bool wide_allow = ds4_gpu_env_bool("DS4_ERGO_BF16_MV_WIDE") != 0;
    if (qt == 30u && batch >= 2u && batch <= 8u && wide_allow &&
        (!contiguous || (batch >= 5u && rows >= 1024u))) {
        if (ergo_encode_bf16_mv_wide_chunks(out, w_buf, w_off, x, full_in_dim, k_off,
                                            width, rows, out_stride, out_col0, batch))
            return 1;
    }
    if (qt == 30u && batch >= 9u && batch <= 16u && wide_env && wide_allow) {
        if (ergo_encode_bf16_mv_wide_chunks(out, w_buf, w_off, x, full_in_dim, k_off,
                                            width, rows, out_stride, out_col0, batch))
            return 1;
    }
    if (qt == 30u && batch <= 8u && contiguous) {
        @autoreleasepool {
            return core_gpu_run_bf16_matmul(w_buf, w_off, width, rows, x, out, batch);
        }
    }
    if (q8 && batch <= 8u && out_stride == rows && out_col0 == 0u) {
        @autoreleasepool {
            return ergo_encode_q8_0_rows(out, w_buf, w_off, stride, x, width, rows, batch);
        }
    }
    const uint32_t q_align = qt == 39u ? 32u : 256u;
    if ((qt == 16u || qt == 10u || qt == 39u) && batch <= 8u && contiguous && (width % q_align) == 0u) {
        const uint32_t nr0 = ds4_gpu_routed_mv_nr0(qt);
        id<MTLComputePipelineState> mv_pipe = ds4_gpu_routed_mv_pipeline(qt);
        id<MTLBuffer> zero_ids = ergo_zero_ids_buffer();
        if (nr0 > 0u && (rows % nr0) == 0u && mv_pipe && zero_ids) {
            @autoreleasepool {
                ds4_gpu_mul_mv_id_args args =
                    ds4_gpu_make_mul_mv_id_args(width, rows, 1u, stride, (uint64_t)rows * stride,
                                                1u, 1u, batch, nr0);
                args.tp_rank = 0;
                args.tp_world = 1;
                args.tp_own_first = 0;
                args.tp_own_count = 1;
                args.tp_expert_base = 0;
                int owned = 0;
                id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
                if (!cb) return 0;
                if (!ds4_gpu_encode_mul_mv_id(cb, mv_pipe, &args, w_buf, (NSUInteger)w_off,
                                              ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_offset(x),
                                              ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out),
                                              zero_ids, 0, ds4_gpu_routed_mv_smem(qt),
                                              ds4_gpu_routed_mv_nsg(qt),
                                              ds4_gpu_routed_mv_rows_per_group_is_nr0(qt)))
                    return 0;
                return ds4_gpu_finish_command_buffer(cb, owned, "Ergo core quant mv");
            }
        }
    }

    if (qt == 30u && batch >= 9u && !g_quality_mode &&
        (rows % 64u) == 0u && (width % 64u) == 0u && (full_in_dim % 8u) == 0u &&
        (ds4_gpu_tensor_offset(x) & 15u) == 0u && (ds4_gpu_tensor_offset(out) & 3u) == 0u &&
        (((w_off + (uint64_t)k_off * sizeof(uint16_t)) & 15u) == 0u) &&
        ds4_gpu_env_bool("DS4_ERGO_BF16_STAGED") != 0) {
        @autoreleasepool {
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            const int ok = ds4_core_mm_encode_bf16_act(
                cb, w_buf, (NSUInteger)w_off, full_in_dim, k_off, width, rows,
                ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_offset(x),
                ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out),
                out_stride, out_col0, batch);
            if (ok) return ds4_gpu_finish_command_buffer(cb, owned, "Ergo BF16 staged");
            if (owned) (void)ds4_gpu_finish_command_buffer(cb, owned, "Ergo BF16 staged fallback");
        }
    }
    if (q8 && batch >= 9u && !g_quality_mode &&
        (rows % 64u) == 0u && (width % 32u) == 0u &&
        (ds4_gpu_tensor_offset(x) & 15u) == 0u && (ds4_gpu_tensor_offset(out) & 3u) == 0u &&
        (w_off & 1u) == 0u &&
        ds4_gpu_env_bool("DS4_ERGO_Q8_STAGED") != 0) {
        @autoreleasepool {
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            const int ok = ergo_encode_q8_0_staged_bf16(
                cb, w_buf, (NSUInteger)w_off, stride, width, rows,
                ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_offset(x),
                ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out),
                out_stride, out_col0, batch);
            if (ok) return ds4_gpu_finish_command_buffer(cb, owned, "Ergo Q8_0 staged");
            if (owned) (void)ds4_gpu_finish_command_buffer(cb, owned, "Ergo Q8_0 staged fallback");
        }
    }
    const uint32_t w_align = qt == 10u ? 4u : qt == 16u ? 2u : 1u;
    if ((qt == 16u || qt == 10u || qt == 39u) && batch >= 9u && !g_quality_mode &&
        k_off == 0u && width == full_in_dim && (width % 64u) == 0u && (width % q_align) == 0u &&
        (rows % 4u) == 0u && (out_col0 % 4u) == 0u && (out_stride % 4u) == 0u &&
        (ds4_gpu_tensor_offset(x) & 15u) == 0u && (ds4_gpu_tensor_offset(out) & 15u) == 0u &&
        (w_off & (w_align - 1u)) == 0u &&
        ds4_gpu_env_bool("DS4_ERGO_QUANT_MM_BF16") != 0) {
        @autoreleasepool {
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            const int ok = ds4_core_quant_mm_bf16_encode(
                cb, w_buf, (NSUInteger)w_off,
                ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_offset(x),
                ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out),
                qt, width, rows, out_stride, out_col0, batch);
            if (ok) return ds4_gpu_finish_command_buffer(cb, owned, "Ergo quant BF16");
            if (owned) (void)ds4_gpu_finish_command_buffer(cb, owned, "Ergo quant BF16 fallback");
        }
    }

    const bool can_tensor =
        ds4_gpu_mpp_available() &&
        batch >= 9u &&
        (rows % 64u) == 0u &&
        (width % 32u) == 0u &&
        (qt == 30u || q8 || (k_off == 0u && (width % q_align) == 0u));
    if (qt == 30u && batch >= 2u && wide_allow && (batch <= 16u || !can_tensor) &&
        ergo_encode_bf16_mv_wide_chunks(out, w_buf, w_off, x, full_in_dim, k_off,
                                        width, rows, out_stride, out_col0, batch)) {
        return 1;
    }

    const uint32_t params[8] = {
        qt, width, rows, (uint32_t)stride, batch, out_stride, out_col0, k_off,
    };
    const char *kname = can_tensor
        ? (qt == 30u ? "kernel_ergo_bf16_mm" : "kernel_ergo_quant_mm")
        : "kernel_ergo_project";
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kname);
        if (!pipeline && can_tensor) {
            pipeline = ds4_gpu_get_pipeline("kernel_ergo_project");
            kname = "kernel_ergo_project";
        }
        if (!pipeline) return 0;
        const bool is_mm = strcmp(kname, "kernel_ergo_project") != 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:0];
        [enc setBuffer:w_buf offset:w_off atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        if (is_mm) {
            [enc dispatchThreadgroups:MTLSizeMake(rows / 64u, (batch + 31u) / 32u, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, batch, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo projection");
    }
}

// layer: own: Ergo projection from device tensor buffer for streamed IQ2_XXS/Q2_K/MXFP4 expert slots and unit tests
int ds4_gpu_ergo_project_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *weight,
        const ds4_gpu_tensor *x,
        uint32_t              qt,
        uint32_t              width,
        uint32_t              rows,
        uint32_t              batch) {
    if (!weight || !ds4_gpu_tensor_buffer(weight)) return 0;
    const uint64_t stride = ergo_weight_row_bytes(qt, width);
    if (stride == 0 || ds4_gpu_tensor_bytes(weight) < (uint64_t)rows * stride) return 0;
    return ergo_encode_project_buffer(out, ds4_gpu_tensor_buffer(weight), ds4_gpu_tensor_offset(weight),
                                      x, qt, width, 0u, width, rows, rows, 0u, batch);
}

// layer: own: Ergo zero-copy mapped projection supporting row and K-slices for dense, resident expert, and TP layers
int ds4_gpu_ergo_project_slice_map(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              weight_bytes,
        const ds4_gpu_tensor *x,
        uint32_t              qt,
        uint32_t              full_in_dim,
        uint32_t              k_off,
        uint32_t              width,
        uint32_t              rows,
        uint32_t              out_stride,
        uint32_t              out_col0,
        uint32_t              batch) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t stride = ergo_weight_row_bytes(qt, full_in_dim);
    const uint64_t need_w = (uint64_t)rows * stride;
    if (!model_map || stride == 0 || need_w == 0 || weight_bytes < need_w ||
        weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> w_buf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, weight_bytes, &inner);
    if (!w_buf) return 0;
    return ergo_encode_project_buffer(out, w_buf, inner, x, qt, full_in_dim, k_off,
                                      width, rows, out_stride, out_col0, batch);
}

// layer: own: Ergo zero-copy mapped full projection for dense BF16 weights and resident IQ2_XXS/Q2_K/MXFP4 experts
int ds4_gpu_ergo_project_map(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              weight_bytes,
        const ds4_gpu_tensor *x,
        uint32_t              qt,
        uint32_t              width,
        uint32_t              rows,
        uint32_t              batch) {
    return ds4_gpu_ergo_project_slice_map(out, model_map, model_size, weight_offset, weight_bytes,
                                          x, qt, width, 0u, width, rows, rows, 0u, batch);
}

// layer: own: Ergo resident multi-expert decode wrapper dispatching engine/core IQ2_XXS, Q2_K, and MXFP4 routed matvecs across all active experts
int ds4_gpu_ergo_moe_id_map(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              weight_bytes,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        uint32_t              qt,
        uint32_t              in_dim,
        uint32_t              out_dim,
        uint32_t              n_total_expert,
        uint32_t              src1_expert_rows,
        uint32_t              n_used,
        uint32_t              n_tokens,
        uint32_t              tp_rank,
        uint32_t              tp_world,
        uint32_t              tp_own_first,
        uint32_t              tp_own_count) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !x || !ids ||
        !ds4_gpu_tensor_buffer(out) || !ds4_gpu_tensor_buffer(x) || !ds4_gpu_tensor_buffer(ids))
        return 0;
    const uint32_t k_align = qt == 39u ? 32u : 256u;
    if (n_total_expert == 0u || n_used == 0u || n_tokens == 0u || src1_expert_rows == 0u ||
        in_dim == 0u || out_dim == 0u || (in_dim % k_align) != 0u)
        return 0;
    const uint64_t row_bytes = ergo_weight_row_bytes(qt, in_dim);
    const uint64_t expert_bytes = row_bytes * out_dim;
    const uint32_t nr0 = ds4_gpu_routed_mv_nr0(qt);
    id<MTLComputePipelineState> pipeline = ds4_gpu_routed_mv_pipeline(qt);
    if (!row_bytes || !expert_bytes || !nr0 || (out_dim % nr0) != 0u || !pipeline) return 0;
    if (weight_bytes < (uint64_t)n_total_expert * expert_bytes) return 0;
    if (tp_world <= 1u) {
        tp_rank = 0u;
        tp_world = 1u;
        tp_own_first = 0u;
        tp_own_count = n_total_expert;
    }
    if (tp_own_count == 0u || tp_own_first > n_total_expert || tp_own_count > n_total_expert - tp_own_first)
        return 0;
    const uint64_t bind_off = weight_offset + (uint64_t)tp_own_first * expert_bytes;
    const uint64_t bind_bytes = (uint64_t)tp_own_count * expert_bytes;
    if (bind_off > model_size || bind_bytes > model_size - bind_off) return 0;
    const uint64_t need_out = (uint64_t)n_tokens * n_used * out_dim * sizeof(float);
    const uint64_t need_x = (uint64_t)n_tokens * src1_expert_rows * in_dim * sizeof(float);
    const uint64_t need_ids = (uint64_t)n_tokens * n_used * sizeof(int32_t);
    if (ds4_gpu_tensor_bytes(out) < need_out || ds4_gpu_tensor_bytes(x) < need_x ||
        ds4_gpu_tensor_bytes(ids) < need_ids)
        return 0;
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> w_buf = ds4_gpu_wrap_model_range(model_map, model_size, bind_off, bind_bytes, &inner);
        if (!w_buf) return 0;
        ds4_gpu_mul_mv_id_args args =
            ds4_gpu_make_mul_mv_id_args(in_dim, out_dim, n_total_expert,
                                        row_bytes, expert_bytes,
                                        src1_expert_rows, n_used, n_tokens, nr0);
        args.tp_rank = (int32_t)tp_rank;
        args.tp_world = (int32_t)tp_world;
        args.tp_own_first = (int32_t)tp_own_first;
        args.tp_own_count = (int32_t)tp_own_count;
        args.tp_expert_base = (int32_t)tp_own_first;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!ds4_gpu_encode_mul_mv_id(cb, pipeline, &args, w_buf, (NSUInteger)inner,
                                      ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_offset(x),
                                      ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out),
                                      ds4_gpu_tensor_buffer(ids), ds4_gpu_tensor_offset(ids),
                                      ds4_gpu_routed_mv_smem(qt),
                                      ds4_gpu_routed_mv_nsg(qt),
                                      ds4_gpu_routed_mv_rows_per_group_is_nr0(qt)))
            return 0;
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo routed MoE");
    }
}

// layer: own: Ergo single-dispatch threadgroup-cached TP-sliced BF16 QKV projection across three weight spans
int ds4_gpu_ergo_project_qkv_map(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_offset,
        uint64_t              k_offset,
        uint64_t              v_offset,
        const ds4_gpu_tensor *x,
        uint32_t              in_dim,
        uint32_t              q_rows,
        uint32_t              kv_rows,
        uint32_t              batch) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !x || !ds4_gpu_tensor_buffer(out) || !ds4_gpu_tensor_buffer(x)) return 0;
    if (batch == 0u || batch > 16u || in_dim == 0u || (in_dim % 8u) != 0u || q_rows == 0u || kv_rows == 0u) return 0;
    if ((ds4_gpu_tensor_offset(x) & 15u) != 0u) return 0;
    const uint64_t row_bytes = (uint64_t)in_dim * 2u;
    const uint64_t q_bytes = (uint64_t)q_rows * row_bytes;
    const uint64_t kv_bytes = (uint64_t)kv_rows * row_bytes;
    const uint64_t total_rows = (uint64_t)q_rows + 2u * (uint64_t)kv_rows;
    if (q_offset > model_size || q_bytes > model_size - q_offset ||
        k_offset > model_size || kv_bytes > model_size - k_offset ||
        v_offset > model_size || kv_bytes > model_size - v_offset)
        return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)batch * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)batch * total_rows * sizeof(float))
        return 0;
    char kname[64];
    if (batch <= 8u) snprintf(kname, sizeof(kname), "kernel_ergo_bf16_mv_qkv_t%u", batch);
    else snprintf(kname, sizeof(kname), "kernel_ergo_bf16_mv_qkv1_t%u", batch);
    const uint32_t rtg = batch <= 8u ? 8u : 4u;
    @autoreleasepool {
        uint64_t q_in = 0, k_in = 0, v_in = 0;
        id<MTLBuffer> q_buf = ds4_gpu_wrap_model_range(model_map, model_size, q_offset, q_bytes, &q_in);
        id<MTLBuffer> k_buf = ds4_gpu_wrap_model_range(model_map, model_size, k_offset, kv_bytes, &k_in);
        id<MTLBuffer> v_buf = ds4_gpu_wrap_model_range(model_map, model_size, v_offset, kv_bytes, &v_in);
        if (!q_buf || !k_buf || !v_buf || ((q_in | k_in | v_in) & 15u) != 0u) return 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kname);
        if (!pipeline) return 0;
        const uint32_t qkv_args[4] = { in_dim, q_rows, kv_rows, 0u };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:qkv_args length:sizeof(qkv_args) atIndex:0];
        [enc setBuffer:q_buf offset:(NSUInteger)q_in atIndex:1];
        [enc setBuffer:k_buf offset:(NSUInteger)k_in atIndex:2];
        [enc setBuffer:v_buf offset:(NSUInteger)v_in atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)((total_rows + rtg - 1u) / rtg), 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo BF16 QKV");
    }
}

static const char *ergo_moe_tiled_kernel_name(uint32_t qt, bool is_up, uint32_t *nsg_out, uint32_t *rtg_out) {
    if (qt == 16u) {
        *nsg_out = 8u;
        *rtg_out = 16u;
        return is_up ? "kernel_ergo_moe_tiled_up_iq2xxs" : "kernel_ergo_moe_tiled_down_iq2xxs";
    }
    if (qt == 10u) {
        *nsg_out = 4u;
        *rtg_out = 8u;
        return is_up ? "kernel_ergo_moe_tiled_up_q2k" : "kernel_ergo_moe_tiled_down_q2k";
    }
    if (qt == 39u) {
        *nsg_out = 2u;
        *rtg_out = 8u;
        return is_up ? "kernel_ergo_moe_tiled_up_mxfp4" : "kernel_ergo_moe_tiled_down_mxfp4";
    }
    return NULL;
}

// layer: own: Ergo GPU-driven active-expert tiled MoE dispatcher fusing up+ReLU2 and down for IQ2_XXS, Q2_K, and MXFP4
int ds4_gpu_ergo_moe_tiled_map(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              up_offset,
        uint64_t              up_bytes,
        uint64_t              down_offset,
        uint64_t              down_bytes,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        uint32_t              up_qt,
        uint32_t              down_qt,
        uint32_t              in_dim,
        uint32_t              ff_dim,
        uint32_t              out_dim,
        uint32_t              n_total_expert,
        uint32_t              n_used,
        uint32_t              n_tokens,
        uint32_t              tp_own_first,
        uint32_t              tp_own_count) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !mid || !model_map || !x || !ids ||
        !ds4_gpu_tensor_buffer(out) || !ds4_gpu_tensor_buffer(mid) ||
        !ds4_gpu_tensor_buffer(x) || !ds4_gpu_tensor_buffer(ids))
        return 0;
    if (n_total_expert == 0u || n_total_expert > 512u || n_used == 0u || n_tokens == 0u ||
        (uint64_t)n_tokens * n_used > 256u || in_dim == 0u || ff_dim == 0u || out_dim == 0u)
        return 0;
    if (tp_own_count == 0u || tp_own_first > n_total_expert || tp_own_count > n_total_expert - tp_own_first)
        return 0;
    uint32_t up_nsg = 0u, up_rtg = 0u, dn_nsg = 0u, dn_rtg = 0u;
    const char *up_kname = ergo_moe_tiled_kernel_name(up_qt, true, &up_nsg, &up_rtg);
    const char *dn_kname = ergo_moe_tiled_kernel_name(down_qt, false, &dn_nsg, &dn_rtg);
    if (!up_kname || !dn_kname) return 0;
    const uint64_t up_rb = ergo_weight_row_bytes(up_qt, in_dim);
    const uint64_t dn_rb = ergo_weight_row_bytes(down_qt, ff_dim);
    if (!up_rb || !dn_rb || up_rb > UINT32_MAX || dn_rb > UINT32_MAX) return 0;
    if (((ds4_gpu_tensor_offset(x) | ds4_gpu_tensor_offset(mid)) & 15u) != 0u)
        return 0;
    const uint64_t up_exp = up_rb * ff_dim;
    const uint64_t dn_exp = dn_rb * out_dim;
    if (up_bytes < (uint64_t)n_total_expert * up_exp || down_bytes < (uint64_t)n_total_expert * dn_exp)
        return 0;
    const uint64_t up_bind_off = up_offset + (uint64_t)tp_own_first * up_exp;
    const uint64_t up_bind_bytes = (uint64_t)tp_own_count * up_exp;
    const uint64_t dn_bind_off = down_offset + (uint64_t)tp_own_first * dn_exp;
    const uint64_t dn_bind_bytes = (uint64_t)tp_own_count * dn_exp;
    if (up_bind_off > model_size || up_bind_bytes > model_size - up_bind_off ||
        dn_bind_off > model_size || dn_bind_bytes > model_size - dn_bind_off)
        return 0;
    const uint64_t pairs = (uint64_t)n_tokens * n_used;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_tokens * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(mid) < pairs * ff_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < pairs * out_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(ids) < pairs * sizeof(int32_t))
        return 0;
    if (!ergo_moe_tiled_scratch_ready()) return 0;
    @autoreleasepool {
        uint64_t up_in = 0, dn_in = 0;
        id<MTLBuffer> up_buf = ds4_gpu_wrap_model_range(model_map, model_size, up_bind_off, up_bind_bytes, &up_in);
        id<MTLBuffer> dn_buf = ds4_gpu_wrap_model_range(model_map, model_size, dn_bind_off, dn_bind_bytes, &dn_in);
        if (!up_buf || !dn_buf) return 0;
        if (((up_qt == 10u || up_qt == 16u) && (up_in & 1u) != 0u) ||
            ((down_qt == 10u || down_qt == 16u) && (dn_in & 1u) != 0u))
            return 0;
        id<MTLComputePipelineState> p_plan = ds4_gpu_get_pipeline("kernel_ergo_moe_active_tiles");
        id<MTLComputePipelineState> p_up = ds4_gpu_get_pipeline(up_kname);
        id<MTLComputePipelineState> p_dn = ds4_gpu_get_pipeline(dn_kname);
        if (!p_plan || !p_up || !p_dn) return 0;
        struct {
            uint32_t n_tokens, n_slots, n_total_expert, own_first, own_count, up_row_groups, down_row_groups, pad0;
        } targs = {
            n_tokens, n_used, n_total_expert, tp_own_first, tp_own_count,
            (ff_dim + up_rtg - 1u) / up_rtg, (out_dim + dn_rtg - 1u) / dn_rtg, 0u,
        };
        struct {
            uint32_t in_dim, out_rows, row_bytes, n_slots, own_first, pad0;
            uint64_t expert_bytes;
        } uargs = { in_dim, ff_dim, (uint32_t)up_rb, n_used, tp_own_first, 0u, up_exp },
          dargs = { ff_dim, out_dim, (uint32_t)dn_rb, n_used, tp_own_first, 0u, dn_exp };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:p_plan];
        [enc setBytes:&targs length:sizeof(targs) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(ids) offset:ds4_gpu_tensor_offset(ids) atIndex:1];
        [enc setBuffer:g_ergo_moe_pairs_buf offset:0 atIndex:2];
        [enc setBuffer:g_ergo_moe_tiles_buf offset:0 atIndex:3];
        [enc setBuffer:g_ergo_moe_indirect_buf offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_up];
        [enc setBytes:&uargs length:sizeof(uargs) atIndex:0];
        [enc setBuffer:up_buf offset:(NSUInteger)up_in atIndex:1];
        [enc setBuffer:g_ergo_moe_pairs_buf offset:0 atIndex:2];
        [enc setBuffer:g_ergo_moe_tiles_buf offset:0 atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_ergo_moe_indirect_buf
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(32u * up_nsg, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_dn];
        [enc setBytes:&dargs length:sizeof(dargs) atIndex:0];
        [enc setBuffer:dn_buf offset:(NSUInteger)dn_in atIndex:1];
        [enc setBuffer:g_ergo_moe_pairs_buf offset:0 atIndex:2];
        [enc setBuffer:g_ergo_moe_tiles_buf offset:0 atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:g_ergo_moe_indirect_buf
                               indirectBufferOffset:3u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(32u * dn_nsg, 1, 1)];

        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo tiled MoE");
    }
}

typedef struct {
    uint64_t kv_addr;
    uint32_t pos;
    uint32_t cap;
    uint32_t kv0;
    uint32_t kv_stride;
} ergo_attn_row_desc_host;

typedef struct {
    uint32_t n_rows;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t window;
    uint32_t split_qkv;
    float eps;
    uint32_t pad0;
    ergo_attn_row_desc_host rows[16];
} ergo_attn_batch_args_host;

// layer: own: Ergo multi-session batched Q/K norm, RoPE, KV store, and GQA FlashDecoding in one compute encoder
int ds4_gpu_ergo_attn_batch_map(
        const ds4_gpu_ergo_attn_row *rows,
        uint32_t                     n_rows,
        uint32_t                     heads,
        uint32_t                     kv_heads,
        uint32_t                     head_dim,
        uint32_t                     window,
        bool                         split_qkv,
        float                        eps,
        ds4_gpu_tensor              *q_buf,
        ds4_gpu_tensor              *attn_out,
        const ds4_gpu_tensor        *qkv_in,
        const ds4_gpu_tensor        *rope_in,
        const void                  *model_map,
        uint64_t                     model_size,
        uint64_t                     q_norm_offset,
        uint64_t                     q_norm_bytes,
        uint64_t                     k_norm_offset,
        uint64_t                     k_norm_bytes) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!rows || n_rows == 0u || n_rows > 16u || !q_buf || !attn_out || !qkv_in || !model_map) return 0;
    if ((head_dim != 64u && head_dim != 128u) || heads == 0u || kv_heads == 0u || (heads % kv_heads) != 0u)
        return 0;
    if (!ds4_gpu_tensor_buffer(q_buf) || !ds4_gpu_tensor_buffer(attn_out) || !ds4_gpu_tensor_buffer(qkv_in))
        return 0;
    if (window != 0u && (!rope_in || !ds4_gpu_tensor_buffer(rope_in) ||
                         ds4_gpu_tensor_bytes(rope_in) < (uint64_t)n_rows * head_dim * sizeof(float)))
        return 0;
    const uint32_t total_heads = heads + 2u * kv_heads;
    const uint64_t q_bytes = (uint64_t)n_rows * heads * head_dim * sizeof(float);
    const uint64_t qkv_bytes = (uint64_t)n_rows * total_heads * head_dim * sizeof(float);
    const uint64_t norm_need = (uint64_t)head_dim * sizeof(float);
    if (ds4_gpu_tensor_bytes(q_buf) < q_bytes || ds4_gpu_tensor_bytes(attn_out) < q_bytes ||
        ds4_gpu_tensor_bytes(qkv_in) < qkv_bytes || q_norm_bytes < norm_need || k_norm_bytes < norm_need ||
        q_norm_offset > model_size || q_norm_bytes > model_size - q_norm_offset ||
        k_norm_offset > model_size || k_norm_bytes > model_size - k_norm_offset)
        return 0;
    if (((ds4_gpu_tensor_offset(q_buf) | ds4_gpu_tensor_offset(attn_out) | ds4_gpu_tensor_offset(qkv_in)) & 15u) != 0u)
        return 0;

    ergo_attn_batch_args_host bargs;
    memset(&bargs, 0, sizeof(bargs));
    bargs.n_rows = n_rows;
    bargs.heads = heads;
    bargs.kv_heads = kv_heads;
    bargs.head_dim = head_dim;
    bargs.window = window;
    bargs.split_qkv = split_qkv ? 1u : 0u;
    bargs.eps = eps;

    id<MTLBuffer> kv_bufs[16];
    uint32_t max_kv = 1u;
    for (uint32_t r = 0u; r < n_rows; r++) {
        ds4_gpu_tensor *kv = rows[r].kv;
        if (!kv || !ds4_gpu_tensor_buffer(kv) || rows[r].cap == 0u) return 0;
        const uint32_t kvs = rows[r].kv_stride ? rows[r].kv_stride : kv_heads;
        if (rows[r].kv0 > kvs || kv_heads > kvs - rows[r].kv0) return 0;
        const uint64_t kv_need = 2ull * (uint64_t)kvs * rows[r].cap * head_dim * sizeof(uint16_t);
        if (ds4_gpu_tensor_bytes(kv) < kv_need || (ds4_gpu_tensor_offset(kv) & 15u) != 0u) return 0;
        const uint64_t addr = ds4_gpu_buffer_address(ds4_gpu_tensor_buffer(kv), ds4_gpu_tensor_offset(kv));
        if (!addr) return 0;
        kv_bufs[r] = ds4_gpu_tensor_buffer(kv);
        bargs.rows[r].kv_addr = addr;
        bargs.rows[r].pos = rows[r].pos;
        bargs.rows[r].cap = rows[r].cap;
        bargs.rows[r].kv0 = rows[r].kv0;
        bargs.rows[r].kv_stride = kvs;
        const uint32_t len = window != 0u && rows[r].pos + 1u > window ? window : rows[r].pos + 1u;
        if (len > max_kv) max_kv = len;
    }

    @autoreleasepool {
        uint64_t qn_off = 0, kn_off = 0;
        id<MTLBuffer> qn_buf = ds4_gpu_wrap_model_range(model_map, model_size, q_norm_offset, q_norm_bytes, &qn_off);
        id<MTLBuffer> kn_buf = ds4_gpu_wrap_model_range(model_map, model_size, k_norm_offset, k_norm_bytes, &kn_off);
        if (!qn_buf || !kn_buf) return 0;
        id<MTLComputePipelineState> p_prep = ds4_gpu_get_pipeline("kernel_ergo_prep_batch");
        id<MTLComputePipelineState> p_part = ds4_gpu_get_pipeline(head_dim == 64u
            ? "kernel_ergo_attn_decode_batch_gqa_part_d64"
            : "kernel_ergo_attn_decode_batch_gqa_part_d128");
        id<MTLComputePipelineState> p_red = ds4_gpu_get_pipeline("kernel_ergo_attn_decode_reduce");
        if (!p_prep || !p_part || !p_red) return 0;

        const uint32_t gqa = heads / kv_heads;
        const uint32_t grid_y = kv_heads * ((gqa + 7u) / 8u);
        const uint32_t base_tgs = n_rows * grid_y;
        uint32_t n_splits = max_kv >= 128u ? (max_kv + 127u) / 128u : 1u;
        if (max_kv >= 256u) {
            uint32_t want = (320u + base_tgs - 1u) / base_tgs;
            const uint32_t by_min = max_kv / 32u;
            if (want > by_min) want = by_min;
            if (want > n_splits) n_splits = want;
        }
        if (n_splits > 64u) n_splits = 64u;
        if (n_splits == 0u) n_splits = 1u;

        id<MTLBuffer> scratch = ds4_gpu_tensor_buffer(attn_out);
        if (n_splits > 1u) {
            const NSUInteger need = (NSUInteger)((uint64_t)n_rows * heads * n_splits * (head_dim + 2u) * sizeof(float));
            scratch = ergo_attn_scratch_buffer(need);
            if (!scratch) {
                scratch = ds4_gpu_tensor_buffer(attn_out);
                n_splits = 1u;
            }
        }
        id<MTLBuffer> rope_buf = rope_in && ds4_gpu_tensor_buffer(rope_in)
            ? ds4_gpu_tensor_buffer(rope_in) : ds4_gpu_tensor_buffer(q_buf);
        const NSUInteger rope_off = rope_in && ds4_gpu_tensor_buffer(rope_in)
            ? ds4_gpu_tensor_offset(rope_in) : ds4_gpu_tensor_offset(q_buf);

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        for (uint32_t r = 0u; r < n_rows; r++)
            [enc useResource:kv_bufs[r] usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc setComputePipelineState:p_prep];
        [enc setBytes:&bargs length:sizeof(bargs) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q_buf) offset:ds4_gpu_tensor_offset(q_buf) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(qkv_in) offset:ds4_gpu_tensor_offset(qkv_in) atIndex:2];
        [enc setBuffer:qn_buf offset:(NSUInteger)qn_off atIndex:3];
        [enc setBuffer:kn_buf offset:(NSUInteger)kn_off atIndex:4];
        [enc setBuffer:rope_buf offset:rope_off atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((total_heads + 3u) / 4u, n_rows, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_part];
        [enc setBytes:&bargs length:sizeof(bargs) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(attn_out) offset:ds4_gpu_tensor_offset(attn_out) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(q_buf) offset:ds4_gpu_tensor_offset(q_buf) atIndex:2];
        [enc setBuffer:scratch offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, grid_y, n_splits)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (n_splits > 1u) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ds4_ergo_args rargs;
            memset(&rargs, 0, sizeof(rargs));
            rargs.op = DS4_ERGO_ATTN;
            rargs.rows = n_rows * heads;
            rargs.heads = heads;
            rargs.kv_heads = kv_heads;
            rargs.head_dim = head_dim;
            rargs.used = n_splits;
            [enc setComputePipelineState:p_red];
            [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(attn_out) offset:ds4_gpu_tensor_offset(attn_out) atIndex:1];
            [enc setBuffer:scratch offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(heads, n_rows, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo attn batch");
    }
}

// layer: own: Ergo resident F32 token embedding gather from zero-copy mmap table
int ds4_gpu_ergo_embed_map(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              table_offset,
        uint64_t              table_bytes,
        uint32_t              n_vocab,
        uint32_t              n_tokens,
        uint32_t              n_embd) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !tokens || !model_map || n_vocab == 0u || n_tokens == 0u || n_embd == 0u) return 0;
    if (!ds4_gpu_tensor_buffer(out) || !ds4_gpu_tensor_buffer(tokens)) return 0;
    const uint64_t out_need = (uint64_t)n_tokens * n_embd * sizeof(float);
    const uint64_t tok_need = (uint64_t)n_tokens * sizeof(int32_t);
    const uint64_t tbl_need = (uint64_t)n_vocab * n_embd * sizeof(float);
    if (ds4_gpu_tensor_bytes(out) < out_need || ds4_gpu_tensor_bytes(tokens) < tok_need ||
        table_bytes < tbl_need || table_offset > model_size || tbl_need > model_size - table_offset)
        return 0;
    if (((ds4_gpu_tensor_offset(out) | table_offset) & 3u) != 0u ||
        (ds4_gpu_tensor_offset(tokens) & 3u) != 0u)
        return 0;
    if ((n_embd & 3u) == 0u && ((ds4_gpu_tensor_offset(out) | table_offset) & 15u) != 0u)
        return 0;
    @autoreleasepool {
        uint64_t tbl_off = 0u;
        id<MTLBuffer> tbl_buf = ds4_gpu_wrap_model_range(model_map, model_size, table_offset, tbl_need, &tbl_off);
        if (!tbl_buf) return 0;
        if ((n_embd & 3u) == 0u && (tbl_off & 15u) != 0u) return 0;
        id<MTLComputePipelineState> pso = ds4_gpu_get_pipeline("kernel_ergo_embed_f32");
        if (!pso) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        const uint32_t params[4] = { n_vocab, n_tokens, n_embd, 0u };
        const uint32_t cols4 = (n_embd + 3u) / 4u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(tokens) offset:ds4_gpu_tensor_offset(tokens) atIndex:1];
        [enc setBuffer:tbl_buf offset:(NSUInteger)tbl_off atIndex:2];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((cols4 + 255u) / 256u, n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo embed");
    }
}
