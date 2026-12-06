static uint64_t ergo_weight_row_bytes(uint32_t qt, uint32_t full_in_dim) {
    if (qt == 30u) return (uint64_t)full_in_dim * 2u;
    if (qt == 16u) return (full_in_dim % 256u == 0u) ? ((uint64_t)full_in_dim / 256u) * 66u : 0u;
    if (qt == 10u) return (full_in_dim % 256u == 0u) ? ((uint64_t)full_in_dim / 256u) * 84u : 0u;
    if (qt == 39u) return (full_in_dim % 32u == 0u) ? ((uint64_t)full_in_dim / 32u) * 17u : 0u;
    return 0u;
}

static id<MTLBuffer> g_ergo_zero_ids_buf;
static id<MTLBuffer> g_ergo_attn_scratch_buf;
static NSUInteger g_ergo_attn_scratch_bytes;

static void ergo_metal_release_scratch(void) {
    g_ergo_zero_ids_buf = nil;
    g_ergo_attn_scratch_buf = nil;
    g_ergo_attn_scratch_bytes = 0;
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
            if (b <= 8u) {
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
    if (qt != 30u && (k_off != 0u || width != full_in_dim)) return 0;
    const uint64_t stride = ergo_weight_row_bytes(qt, full_in_dim);
    if (stride == 0 || stride > UINT32_MAX) return 0;
    const uint64_t need_out = (uint64_t)batch * out_stride * sizeof(float);
    const uint64_t need_x = (uint64_t)batch * width * sizeof(float);
    if (ds4_gpu_tensor_bytes(out) < need_out || ds4_gpu_tensor_bytes(x) < need_x) return 0;

    const bool contiguous = k_off == 0u && width == full_in_dim && out_stride == rows && out_col0 == 0u;
    if (qt == 30u && batch <= 8u && contiguous) {
        @autoreleasepool {
            return core_gpu_run_bf16_matmul(w_buf, w_off, width, rows, x, out, batch);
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

    const uint32_t params[8] = {
        qt, width, rows, (uint32_t)stride, batch, out_stride, out_col0, k_off,
    };
    const bool can_tensor =
        ds4_gpu_mpp_available() &&
        batch >= 9u &&
        (rows % 64u) == 0u &&
        (width % 32u) == 0u &&
        (qt == 30u || (k_off == 0u && (width % q_align) == 0u));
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

// layer: own: Ergo resident multi-expert decode wrapper dispatching ds4/core IQ2_XXS, Q2_K, and MXFP4 routed matvecs across all active experts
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
