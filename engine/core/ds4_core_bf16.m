typedef struct {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t n_rows;
} core_gpu_bf16_matmul_args;

static int core_gpu_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || (a != 0 && b > UINT64_MAX / a)) return 0;
    *out = a * b;
    return 1;
}

static int core_gpu_tensor_has(
        const ds4_gpu_tensor *tensor,
        uint64_t              elements,
        uint64_t              element_size) {
    uint64_t bytes = 0;
    return tensor &&
           core_gpu_mul_u64(elements, element_size, &bytes) &&
           ds4_gpu_tensor_buffer(tensor) != nil &&
           ds4_gpu_tensor_bytes(tensor) >= bytes;
}

static id<MTLBuffer> core_gpu_weight_buffer(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    bytes,
        uint64_t   *inner_offset,
        const char *label) {
    if (!model_map || offset > model_size || bytes > model_size - offset) {
        fprintf(stderr, "ds4: GLM-5.3 %s range is outside the mapped model\n",
                label ? label : "weight");
        return nil;
    }
    return ds4_gpu_wrap_model_range(model_map, model_size, offset, bytes,
                                    inner_offset);
}

static uint32_t core_gpu_bf16_mv_nsg(void) {
    return ds4_gpu_device_name_contains("M3 Ultra") &&
           getenv("DS4_METAL_DISABLE_M3_ULTRA_GLM53_DECODE") == NULL &&
           getenv("DS4_METAL_DISABLE_M3_ULTRA_GLM53_BF16_NSG4") == NULL
               ? 4u : 8u;
}

static uint32_t core_gpu_bf16_splitk_max_rows(void) {
    const char *v = getenv("DS4_METAL_GLM53_BF16_SPLITK_MAX_ROWS");
    return v && v[0] ? (uint32_t)strtoul(v, NULL, 10) : 512u;
}

static uint32_t core_gpu_bf16_tok_max(void) {
    return getenv("DS4_METAL_DISABLE_BF16_ROWS_TOK16") != NULL ? 8u : 16u;
}

static bool core_gpu_bf16_wide_sh16_wanted(uint64_t in_dim, uint64_t out_dim) {
    if (core_gpu_bf16_tok_max() < 16u) return false;
    const uint64_t min_bytes = ds4_gpu_env_u64("DS4_METAL_BF16_WIDE_SH16_MIN_BYTES",
                                               64ull * 1024ull * 1024ull + 1ull, 0ull, 1ull << 34);
    return in_dim * out_dim * sizeof(uint16_t) >= min_bytes;
}

static int g_core_gpu_vision_scope;

static bool core_gpu_bf16_mpp_enabled(void) {
    static int text = -1;
    if (text < 0) { const char *e = getenv("DS4_GLM53_BF16_CORE"); text = !(e && strcmp(e, "0") == 0); }
    return g_core_gpu_vision_scope > 0 || text;
}

static bool core_gpu_bf16_narrow_core_enabled(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DS4_GLM53_BF16_NARROW_CORE"); on = !(e && strcmp(e, "0") == 0); }
    return on && g_core_gpu_vision_scope == 0;
}

static bool core_gpu_bf16_vector_inputs_aligned(uint64_t width, uint64_t weight_off, const ds4_gpu_tensor *x) {
    return width % 8u == 0 && weight_off % 16u == 0 && ds4_gpu_tensor_offset(x) % 16u == 0;
}

static int core_gpu_run_bf16_matmul(
        id<MTLBuffer>          weightbuf,
        uint64_t               weight_off,
        uint32_t               in_dim,
        uint32_t               out_dim,
        const ds4_gpu_tensor  *x,
        ds4_gpu_tensor        *out,
        uint32_t               n_rows) {
    const bool vector_aligned = core_gpu_bf16_vector_inputs_aligned(in_dim, weight_off, x);
    const bool narrow_tail = core_gpu_bf16_narrow_core_enabled();
    const bool core_off = ds4_core_mm_switched_off("DS4_GLM53_BF16_CORE");
    const bool narrow_off = ds4_core_mm_switched_off("DS4_GLM53_BF16_NARROW_CORE");
    const uint64_t bf16_default_min = getenv("DS4_CORE_NAX_MIN_ROWS") != NULL ? ds4_core_nax_min_rows() : 17u;
    const uint64_t nax_min = (core_off || narrow_off || !ds4_core_mm_small_nax_enabled(n_rows))
        ? 32u : bf16_default_min;
    if (n_rows >= nax_min && n_rows < 32u && vector_aligned && core_gpu_bf16_mpp_enabled() &&
        (in_dim % 32u) == 0 && (out_dim % 64u) == 0) {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (ds4_core_mm_encode_exact_bf16(cb,
                                          ds4_gpu_make_mm_args(in_dim, out_dim, n_rows,
                                                               (uint64_t)in_dim * sizeof(uint16_t)),
                                          weightbuf, (NSUInteger)weight_off,
                                          ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_offset(x),
                                          ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out))) {
            return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 BF16 tensor-op matmul");
        }
    }
    if (n_rows >= 32u && n_rows >= ds4_core_nax_min_rows() &&
        vector_aligned && core_gpu_bf16_mpp_enabled() &&
        (in_dim % 32u) == 0 && (out_dim % 64u) == 0 &&
        ((n_rows % 32u) == 0 || out_dim >= 1024u || narrow_tail)) {
        const uint32_t aligned = n_rows & ~31u;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (narrow_tail &&
            ds4_core_mm_encode_rows(cb, DS4_CORE_MM_BF16, in_dim, out_dim, n_rows,
                                    (uint64_t)in_dim * sizeof(uint16_t), 32u, weightbuf, (NSUInteger)weight_off,
                                    ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_offset(x),
                                    ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out), NULL)) {
            return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 BF16 tensor-op matmul");
        }
        if (ds4_core_mm_encode(cb, DS4_CORE_MM_BF16,
                               ds4_gpu_make_mm_args(in_dim, out_dim, aligned,
                                                    (uint64_t)in_dim * sizeof(uint16_t)), 1u,
                               weightbuf, (NSUInteger)weight_off,
                               ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_offset(x),
                               ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out), NULL)) {
            const bool tail = aligned != n_rows && narrow_tail &&
                ds4_core_mm_encode_tail(cb, DS4_CORE_MM_BF16, in_dim, out_dim, n_rows - aligned,
                                        (uint64_t)in_dim * sizeof(uint16_t), weightbuf, (NSUInteger)weight_off,
                                        ds4_gpu_tensor_buffer(x),
                                        ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)aligned * in_dim * sizeof(float)),
                                        ds4_gpu_tensor_buffer(out),
                                        ds4_gpu_tensor_offset(out) + (NSUInteger)((uint64_t)aligned * out_dim * sizeof(float)), NULL);
            if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 BF16 tensor-op matmul")) return 0;
            if (aligned == n_rows || tail) return 1;
            ds4_gpu_tensor *xt = ds4_gpu_tensor_view(x, (uint64_t)aligned * in_dim * sizeof(float),
                                                     (uint64_t)(n_rows - aligned) * in_dim * sizeof(float));
            ds4_gpu_tensor *ot = ds4_gpu_tensor_view(out, (uint64_t)aligned * out_dim * sizeof(float),
                                                     (uint64_t)(n_rows - aligned) * out_dim * sizeof(float));
            const int ok = xt && ot && core_gpu_run_bf16_matmul(weightbuf, weight_off, in_dim, out_dim,
                                                                  xt, ot, n_rows - aligned);
            ds4_gpu_tensor_free(ot);
            ds4_gpu_tensor_free(xt);
            return ok;
        }
    }
    const uint32_t tok_max = core_gpu_bf16_tok_max();
    const bool use_mv = n_rows <= 8u || !vector_aligned || in_dim % 32u != 0;
    const bool bc_out = (out_dim % 64u) != 0u || (n_rows % 32u) != 0u;
    const bool use_wide = n_rows <= tok_max && vector_aligned &&
        (n_rows <= 8u || in_dim % 32u != 0 || out_dim < core_gpu_bf16_splitk_max_rows()) &&
        getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE") == NULL;
    const bool use_splitk = use_wide && out_dim < core_gpu_bf16_splitk_max_rows() &&
        getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK") == NULL;
    char wide_name[64];
    if (use_splitk) {
        snprintf(wide_name, sizeof(wide_name), "kernel_core_mul_mv_bf16_f32_splitk_t%u", n_rows);
    } else if (n_rows > 8u) {
        snprintf(wide_name, sizeof(wide_name), "kernel_core_mul_mv_bf16_f32_wide_sh16");
    } else {
        snprintf(wide_name, sizeof(wide_name), "kernel_core_mul_mv_bf16_f32_wide_t%u", n_rows);
    }
    id<MTLComputePipelineState> pipeline = use_wide
        ? ds4_gpu_get_pipeline(wide_name)
        : use_mv
        ? ds4_gpu_get_pipeline("kernel_core_mul_mv_bf16_f32")
        : ds4_gpu_get_mul_mm_pipeline("kernel_core_mul_mm_bf16_f32", false, bc_out);
    if (!pipeline) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (use_wide) {
        const uint32_t nsg = 8u;
        const uint32_t rows_per_tg = use_splitk ? 1u : nsg;
        core_gpu_bf16_matmul_args args = {
            .in_dim = in_dim,
            .out_dim = out_dim,
            .n_rows = n_rows,
        };
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_off atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x)
                offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((out_dim + rows_per_tg - 1u) / rows_per_tg,
                                              1, 1)
            threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1, 1)];
    } else if (use_mv) {
        const uint32_t nsg = core_gpu_bf16_mv_nsg();
        core_gpu_bf16_matmul_args args = {
            .in_dim = in_dim,
            .out_dim = out_dim,
            .n_rows = n_rows,
        };
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_off atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x)
                offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((out_dim + nsg - 1u) / nsg,
                                              n_rows, 1)
            threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1, 1)];
    } else {
        ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(
            in_dim, out_dim, n_rows, (uint64_t)in_dim * sizeof(uint16_t));
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_off atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x)
                offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:(bc_out ? 8192u : 6144u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((n_rows + 31u) / 32u,
                                              (out_dim + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 BF16 matmul");}

int ds4_gpu_core_matmul_bf16(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t weights = 0, input = 0, output = 0;
    if (in_dim == 0 || out_dim == 0 || n_rows == 0 ||
        !core_gpu_mul_u64(in_dim, out_dim, &weights) ||
        !core_gpu_mul_u64(in_dim, n_rows, &input) ||
        !core_gpu_mul_u64(out_dim, n_rows, &output) ||
        !core_gpu_tensor_has(x, input, sizeof(float)) ||
        !core_gpu_tensor_has(out, output, sizeof(float))) {
        fprintf(stderr, "ds4: GLM-5.3 BF16 matmul received invalid buffers\n");
        return 0;
    }
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> weightbuf = core_gpu_weight_buffer(
            model_map, model_size, weight_offset, weights * sizeof(uint16_t),
            &inner, "BF16 matrix");
        if (!weightbuf) return 0;
        return core_gpu_run_bf16_matmul(weightbuf, inner, in_dim, out_dim,
                                         x, out, n_rows);
    }
}

int ds4_gpu_core_matmul_bf16_pair_rows(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t weights = 0, input = 0, output = 0;
    if (n_rows < 2u || n_rows > 16u || in_dim == 0 || (in_dim % 8u) != 0u || out_dim == 0 ||
        out_dim >= core_gpu_bf16_splitk_max_rows() ||
        getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE") != NULL ||
        getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK") != NULL ||
        !core_gpu_mul_u64(in_dim, out_dim, &weights) ||
        !core_gpu_mul_u64(in_dim, n_rows, &input) ||
        !core_gpu_mul_u64(out_dim, n_rows, &output) ||
        !core_gpu_tensor_has(x, input, sizeof(float)) ||
        (ds4_gpu_tensor_offset(x) % 16u) != 0u ||
        !core_gpu_tensor_has(out0, output, sizeof(float)) ||
        !core_gpu_tensor_has(out1, output, sizeof(float))) {
        return 0;
    }
    @autoreleasepool {
        uint64_t inner0 = 0, inner1 = 0;
        id<MTLBuffer> weight0 = core_gpu_weight_buffer(
            model_map, model_size, weight0_offset, weights * sizeof(uint16_t),
            &inner0, "BF16 pair matrix");
        id<MTLBuffer> weight1 = core_gpu_weight_buffer(
            model_map, model_size, weight1_offset, weights * sizeof(uint16_t),
            &inner1, "BF16 pair matrix");
        if (!weight0 || !weight1 || (inner0 % 16u) != 0u || (inner1 % 16u) != 0u) return 0;
        const uint32_t max_chunk = core_gpu_bf16_tok_max();
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        for (uint32_t row0 = 0u; row0 < n_rows; ) {
            const uint32_t rem = n_rows - row0;
            const uint32_t chunk = rem <= max_chunk ? rem : (rem + 1u) / 2u;
            char name[64];
            snprintf(name, sizeof(name), "kernel_core_mul_mv_bf16_f32_splitk_pair_t%u", chunk);
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(name);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            const core_gpu_bf16_matmul_args args = {
                .in_dim = in_dim,
                .out_dim = out_dim,
                .n_rows = chunk,
            };
            const NSUInteger x_off = ds4_gpu_tensor_offset(x) +
                (NSUInteger)((uint64_t)row0 * in_dim * sizeof(float));
            const NSUInteger o0_off = ds4_gpu_tensor_offset(out0) +
                (NSUInteger)((uint64_t)row0 * out_dim * sizeof(float));
            const NSUInteger o1_off = ds4_gpu_tensor_offset(out1) +
                (NSUInteger)((uint64_t)row0 * out_dim * sizeof(float));
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weight0 offset:(NSUInteger)inner0 atIndex:1];
            [enc setBuffer:weight1 offset:(NSUInteger)inner1 atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:x_off atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(out0) offset:o0_off atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(out1) offset:o1_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(out_dim, 2, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            row0 += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "BF16 pair rows matvec");
    }
}

int ds4_gpu_core_matmul_bf16_qkv(
        ds4_gpu_tensor       *out_q,
        ds4_gpu_tensor       *out_k,
        ds4_gpu_tensor       *out_v,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_q_offset,
        uint64_t              weight_k_offset,
        uint64_t              weight_v_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_device_name_contains("M3 Ultra")) return 0;
    uint64_t weights = 0;
    if (in_dim == 0 || out_dim == 0 ||
        !core_gpu_mul_u64(in_dim, out_dim, &weights) ||
        !core_gpu_tensor_has(x, in_dim, sizeof(float)) ||
        !core_gpu_tensor_has(out_q, out_dim, sizeof(float)) ||
        !core_gpu_tensor_has(out_k, out_dim, sizeof(float)) ||
        !core_gpu_tensor_has(out_v, out_dim, sizeof(float))) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t weight_bytes = weights * sizeof(uint16_t);
        uint64_t inner_q = 0, inner_k = 0, inner_v = 0;
        id<MTLBuffer> weight_q = core_gpu_weight_buffer(
            model_map, model_size, weight_q_offset, weight_bytes,
            &inner_q, "BF16 Q matrix");
        id<MTLBuffer> weight_k = core_gpu_weight_buffer(
            model_map, model_size, weight_k_offset, weight_bytes,
            &inner_k, "BF16 K matrix");
        id<MTLBuffer> weight_v = core_gpu_weight_buffer(
            model_map, model_size, weight_v_offset, weight_bytes,
            &inner_v, "BF16 V matrix");
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_core_mul_mv_bf16_f32_qkv");
        if (!weight_q || !weight_k || !weight_v || !pipeline) return 0;

        const uint32_t nsg = core_gpu_bf16_mv_nsg();
        core_gpu_bf16_matmul_args args = {
            .in_dim = in_dim,
            .out_dim = out_dim,
            .n_rows = 1u,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weight_q offset:(NSUInteger)inner_q atIndex:1];
        [enc setBuffer:weight_k offset:(NSUInteger)inner_k atIndex:2];
        [enc setBuffer:weight_v offset:(NSUInteger)inner_v atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(x)
                offset:ds4_gpu_tensor_offset(x) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out_q)
                offset:ds4_gpu_tensor_offset(out_q) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(out_k)
                offset:ds4_gpu_tensor_offset(out_k) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(out_v)
                offset:ds4_gpu_tensor_offset(out_v) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((out_dim + nsg - 1u) / nsg,
                                              1u, 3u)
            threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1u, 1u)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned,
                                              "GLM-5.3 BF16 QKV matmul");
    }
}

int ds4_gpu_core_matmul_bf16_multi_decode_tensor(
        const ds4_gpu_matvec_item *items,
        int                        count,
        const void                *model_map,
        uint64_t                   model_size) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!items || count < 1 || count > 3 || !model_map) return 0;
    if (getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE") != NULL ||
        getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_MULTI") != NULL) {
        return 0;
    }
    const uint32_t splitk_max = core_gpu_bf16_splitk_max_rows();
    int narrow = -1;
    uint64_t max_rows = 0;
    for (int i = 0; i < count; i++) {
        const ds4_gpu_matvec_item *it = &items[i];
        uint64_t weights = 0;
        if (!it->out || !it->x || it->in_dim == 0 || it->out_dim == 0 ||
            (it->in_dim % 8u) != 0u || (it->weight_offset % 16u) != 0u ||
            it->in_dim > UINT32_MAX || it->out_dim > UINT32_MAX ||
            !core_gpu_mul_u64(it->in_dim, it->out_dim, &weights) ||
            !core_gpu_tensor_has(it->x, it->in_dim, sizeof(float)) ||
            !core_gpu_tensor_has(it->out, it->out_dim, sizeof(float)) ||
            (ds4_gpu_tensor_offset(it->x) % 16u) != 0u) {
            return 0;
        }
        const int this_narrow = it->out_dim < splitk_max;
        if (narrow == -1) narrow = this_narrow;
        else if (narrow != this_narrow) return 0;
        if (it->out_dim > max_rows) max_rows = it->out_dim;
    }
    if (getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK") != NULL && narrow) return 0;

    @autoreleasepool {
        id<MTLBuffer> wbuf[3] = { nil, nil, nil };
        uint64_t inner[3] = { 0, 0, 0 };
        core_gpu_bf16_matmul_args args[3];
        for (int i = 0; i < count; i++) {
            uint64_t weights = 0;
            (void)core_gpu_mul_u64(items[i].in_dim, items[i].out_dim, &weights);
            wbuf[i] = core_gpu_weight_buffer(
                model_map, model_size, items[i].weight_offset,
                weights * sizeof(uint16_t), &inner[i], "BF16 multi matrix");
            if (!wbuf[i]) return 0;
            args[i] = (core_gpu_bf16_matmul_args) {
                .in_dim = (uint32_t)items[i].in_dim,
                .out_dim = (uint32_t)items[i].out_dim,
                .n_rows = 1u,
            };
        }
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            narrow ? "kernel_core_mul_mv_bf16_f32_splitk_multi3"
                   : "kernel_core_mul_mv_bf16_f32_wide_multi3");
        if (!pipeline) return 0;
        const uint32_t nsg = 8u;
        const uint64_t rows_per_tg = narrow ? 1u : nsg;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        for (int slot = 0; slot < 3; slot++) {
            const int i = slot < count ? slot : count - 1;
            [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)slot];
            [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(3 + slot)];
            [enc setBuffer:ds4_gpu_tensor_buffer(items[i].x)
                    offset:ds4_gpu_tensor_offset(items[i].x) atIndex:(NSUInteger)(6 + slot)];
            [enc setBuffer:ds4_gpu_tensor_buffer(items[i].out)
                    offset:ds4_gpu_tensor_offset(items[i].out) atIndex:(NSUInteger)(9 + slot)];
        }
        [enc dispatchThreadgroups:MTLSizeMake((max_rows + rows_per_tg - 1u) / rows_per_tg,
                                              (NSUInteger)count, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1u, 1u)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 BF16 multi matvec");
    }
}

int ds4_gpu_core_matmul_bf16_decode_rows_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t weights = 0, input = 0, output = 0;
    if (in_dim == 0 || out_dim == 0 || n_rows == 0 ||
        !core_gpu_mul_u64(in_dim, out_dim, &weights) ||
        !core_gpu_mul_u64(in_dim, n_rows, &input) ||
        !core_gpu_mul_u64(out_dim, n_rows, &output) ||
        !core_gpu_tensor_has(x, input, sizeof(float)) ||
        !core_gpu_tensor_has(out, output, sizeof(float))) {
        return 0;
    }
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> weightbuf = core_gpu_weight_buffer(
            model_map, model_size, weight_offset, weights * sizeof(uint16_t),
            &inner, "BF16 matrix");
        if (!weightbuf) return 0;
        const bool use_wide =
            getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE") == NULL &&
            (in_dim % 8u) == 0u && (inner % 16u) == 0u &&
            (ds4_gpu_tensor_offset(x) % 16u) == 0u;
        const bool use_splitk = use_wide && out_dim < core_gpu_bf16_splitk_max_rows() &&
            getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK") == NULL;
        const bool use_tok = use_wide && n_rows >= 2u &&
            getenv("DS4_METAL_DISABLE_BF16_ROWS_TOK") == NULL;
        const uint32_t nsg = use_wide ? 8u : core_gpu_bf16_mv_nsg();
        const uint32_t rows_per_tg = use_splitk ? 1u : nsg;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (use_tok) {
            const uint32_t max_chunk =
                (use_splitk || core_gpu_bf16_wide_sh16_wanted(in_dim, out_dim)) ? core_gpu_bf16_tok_max() : 8u;
            for (uint32_t row0 = 0u; row0 < n_rows; ) {
                const uint32_t rem = n_rows - row0;
                const uint32_t chunk = rem <= max_chunk ? rem : (rem <= 2u * max_chunk ? (rem + 1u) / 2u : max_chunk);
                char name[64];
                if (use_splitk) {
                    snprintf(name, sizeof(name), "kernel_core_mul_mv_bf16_f32_splitk_t%u", chunk);
                } else if (chunk > 8u) {
                    snprintf(name, sizeof(name), "kernel_core_mul_mv_bf16_f32_wide_sh16");
                } else {
                    snprintf(name, sizeof(name), "kernel_core_mul_mv_bf16_f32_wide_t%u", chunk);
                }
                id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(name);
                if (!pipeline) {
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return 0;
                }
                const core_gpu_bf16_matmul_args args = {
                    .in_dim = in_dim,
                    .out_dim = out_dim,
                    .n_rows = chunk,
                };
                const NSUInteger x_off = ds4_gpu_tensor_offset(x) +
                    (NSUInteger)((uint64_t)row0 * in_dim * sizeof(float));
                const NSUInteger o_off = ds4_gpu_tensor_offset(out) +
                    (NSUInteger)((uint64_t)row0 * out_dim * sizeof(float));
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:weightbuf offset:(NSUInteger)inner atIndex:1];
                [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:x_off atIndex:2];
                [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:o_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((out_dim + rows_per_tg - 1u) / rows_per_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1, 1)];
                row0 += chunk;
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            return ds4_gpu_finish_command_buffer(cb, owned, "BF16 decode rows matvec");
        }
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            use_splitk ? "kernel_core_mul_mv_bf16_f32_splitk_rows" :
            use_wide ? "kernel_core_mul_mv_bf16_f32_wide_rows" : "kernel_core_mul_mv_bf16_f32_row_rows");
        if (!pipeline) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        const core_gpu_bf16_matmul_args args = {
            .in_dim = in_dim,
            .out_dim = out_dim,
            .n_rows = n_rows,
        };
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)inner atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x)
                offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, (out_dim + rows_per_tg - 1u) / rows_per_tg, 1)
            threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "BF16 decode rows matvec");
    }
}

int ds4_gpu_core_matmul_bf16_qkv_rows(
        ds4_gpu_tensor       *out_q,
        ds4_gpu_tensor       *out_k,
        ds4_gpu_tensor       *out_v,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_q_offset,
        uint64_t              weight_k_offset,
        uint64_t              weight_v_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_device_name_contains("M3 Ultra")) return 0;
    uint64_t weights = 0, input = 0, output = 0;
    if (in_dim == 0 || out_dim == 0 || n_rows == 0 ||
        !core_gpu_mul_u64(in_dim, out_dim, &weights) ||
        !core_gpu_mul_u64(in_dim, n_rows, &input) ||
        !core_gpu_mul_u64(out_dim, n_rows, &output) ||
        !core_gpu_tensor_has(x, input, sizeof(float)) ||
        !core_gpu_tensor_has(out_q, output, sizeof(float)) ||
        !core_gpu_tensor_has(out_k, output, sizeof(float)) ||
        !core_gpu_tensor_has(out_v, output, sizeof(float))) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t weight_bytes = weights * sizeof(uint16_t);
        uint64_t inner_q = 0, inner_k = 0, inner_v = 0;
        id<MTLBuffer> weight_q = core_gpu_weight_buffer(
            model_map, model_size, weight_q_offset, weight_bytes,
            &inner_q, "BF16 Q matrix");
        id<MTLBuffer> weight_k = core_gpu_weight_buffer(
            model_map, model_size, weight_k_offset, weight_bytes,
            &inner_k, "BF16 K matrix");
        id<MTLBuffer> weight_v = core_gpu_weight_buffer(
            model_map, model_size, weight_v_offset, weight_bytes,
            &inner_v, "BF16 V matrix");
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_core_mul_mv_bf16_f32_qkv_rows");
        if (!weight_q || !weight_k || !weight_v || !pipeline) return 0;

        const uint32_t nsg = core_gpu_bf16_mv_nsg();
        core_gpu_bf16_matmul_args args = {
            .in_dim = in_dim,
            .out_dim = out_dim,
            .n_rows = n_rows,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:weight_q offset:(NSUInteger)inner_q atIndex:1];
        [enc setBuffer:weight_k offset:(NSUInteger)inner_k atIndex:2];
        [enc setBuffer:weight_v offset:(NSUInteger)inner_v atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(x)
                offset:ds4_gpu_tensor_offset(x) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out_q)
                offset:ds4_gpu_tensor_offset(out_q) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(out_k)
                offset:ds4_gpu_tensor_offset(out_k) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(out_v)
                offset:ds4_gpu_tensor_offset(out_v) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, (out_dim + nsg - 1u) / nsg, 3u)
            threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1u, 1u)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "BF16 QKV rows matvec");
    }
}

int ds4_gpu_core_matmul_bf16_multi_rows_tensor(
        const ds4_gpu_matvec_item *items,
        int                        count,
        uint32_t                   n_rows,
        const void                *model_map,
        uint64_t                   model_size) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!items || count < 1 || count > 3 || n_rows == 0 || !model_map) return 0;
    const uint32_t splitk_max = core_gpu_bf16_splitk_max_rows();
    const bool splitk_disabled = getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK") != NULL;
    if (getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE") != NULL ||
        getenv("DS4_METAL_DISABLE_GLM53_BF16_MV_MULTI") != NULL ||
        (splitk_disabled && count == 1 && items[0].out_dim < splitk_max)) {
        if (count != 1 || items[0].in_dim > UINT32_MAX || items[0].out_dim > UINT32_MAX) return 0;
        const ds4_gpu_matvec_item *it = &items[0];
        return ds4_gpu_core_matmul_bf16(it->out, model_map, model_size, it->weight_offset,
                                       (uint32_t)it->in_dim, (uint32_t)it->out_dim, it->x, n_rows);
    }
    int narrow = -1;
    uint64_t max_rows = 0;
    for (int i = 0; i < count; i++) {
        const ds4_gpu_matvec_item *it = &items[i];
        uint64_t weights = 0, input = 0, output = 0;
        if (!it->out || !it->x || it->in_dim == 0 || it->out_dim == 0 ||
            it->in_dim > UINT32_MAX || it->out_dim > UINT32_MAX ||
            !core_gpu_mul_u64(it->in_dim, it->out_dim, &weights) ||
            !core_gpu_mul_u64(it->in_dim, n_rows, &input) ||
            !core_gpu_mul_u64(it->out_dim, n_rows, &output) ||
            !core_gpu_tensor_has(it->x, input, sizeof(float)) ||
            !core_gpu_tensor_has(it->out, output, sizeof(float))) {
            return 0;
        }
        const int this_narrow = it->out_dim < splitk_max;
        if (narrow == -1) narrow = this_narrow;
        else if (narrow != this_narrow) return 0;
        if (it->out_dim > max_rows) max_rows = it->out_dim;
    }
    if (splitk_disabled && narrow) return 0;

    @autoreleasepool {
        id<MTLBuffer> wbuf[3] = { nil, nil, nil };
        uint64_t inner[3] = { 0, 0, 0 };
        core_gpu_bf16_matmul_args args[3];
        for (int i = 0; i < count; i++) {
            uint64_t weights = 0;
            (void)core_gpu_mul_u64(items[i].in_dim, items[i].out_dim, &weights);
            wbuf[i] = core_gpu_weight_buffer(
                model_map, model_size, items[i].weight_offset,
                weights * sizeof(uint16_t), &inner[i], "BF16 multi matrix");
            if (!wbuf[i]) return 0;
            if (!core_gpu_bf16_vector_inputs_aligned(items[i].in_dim, inner[i], items[i].x)) {
                if (count != 1) return 0;
                return core_gpu_run_bf16_matmul(wbuf[i], inner[i], (uint32_t)items[i].in_dim,
                                               (uint32_t)items[i].out_dim, items[i].x, items[i].out, n_rows);
            }
            args[i] = (core_gpu_bf16_matmul_args) {
                .in_dim = (uint32_t)items[i].in_dim,
                .out_dim = (uint32_t)items[i].out_dim,
                .n_rows = 1u,
            };
        }
        const uint32_t nsg = 8u;
        const uint64_t rows_per_tg = narrow ? 1u : nsg;
        const bool use_tok = n_rows >= 2u && getenv("DS4_METAL_DISABLE_BF16_ROWS_TOK") == NULL;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (use_tok) {
            bool wide_sh16_ok = !narrow && core_gpu_bf16_tok_max() >= 16u;
            for (int i = 0; wide_sh16_ok && i < count; i++) {
                wide_sh16_ok = core_gpu_bf16_wide_sh16_wanted(items[i].in_dim, items[i].out_dim);
            }
            const uint32_t max_chunk = (narrow || wide_sh16_ok) ? core_gpu_bf16_tok_max() : 8u;
            for (uint32_t row0 = 0u; row0 < n_rows; ) {
                const uint32_t rem = n_rows - row0;
                const uint32_t chunk = rem <= max_chunk ? rem : (rem <= 2u * max_chunk ? (rem + 1u) / 2u : max_chunk);
                char name[64];
                if (chunk == 1u) {
                    snprintf(name, sizeof(name),
                             narrow ? "kernel_core_mul_mv_bf16_f32_splitk_multi3"
                                    : "kernel_core_mul_mv_bf16_f32_wide_multi3");
                } else if (!narrow && chunk > 8u) {
                    snprintf(name, sizeof(name), "kernel_core_mul_mv_bf16_f32_wide_multi3_sh16");
                } else {
                    snprintf(name, sizeof(name),
                             narrow ? "kernel_core_mul_mv_bf16_f32_splitk_multi3_t%u"
                                    : "kernel_core_mul_mv_bf16_f32_wide_multi3_t%u", chunk);
                }
                id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(name);
                if (!pipeline) {
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return 0;
                }
                [enc setComputePipelineState:pipeline];
                for (int slot = 0; slot < 3; slot++) {
                    const int i = slot < count ? slot : count - 1;
                    core_gpu_bf16_matmul_args a = args[i];
                    a.n_rows = chunk;
                    const NSUInteger x_off = ds4_gpu_tensor_offset(items[i].x) +
                        (NSUInteger)((uint64_t)row0 * items[i].in_dim * sizeof(float));
                    const NSUInteger o_off = ds4_gpu_tensor_offset(items[i].out) +
                        (NSUInteger)((uint64_t)row0 * items[i].out_dim * sizeof(float));
                    [enc setBytes:&a length:sizeof(a) atIndex:(NSUInteger)slot];
                    [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(3 + slot)];
                    [enc setBuffer:ds4_gpu_tensor_buffer(items[i].x) offset:x_off atIndex:(NSUInteger)(6 + slot)];
                    [enc setBuffer:ds4_gpu_tensor_buffer(items[i].out) offset:o_off atIndex:(NSUInteger)(9 + slot)];
                }
                [enc dispatchThreadgroups:MTLSizeMake((max_rows + rows_per_tg - 1u) / rows_per_tg,
                                                      (NSUInteger)count, 1u)
                    threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1u, 1u)];
                row0 += chunk;
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            return ds4_gpu_finish_command_buffer(cb, owned, "BF16 multi rows matvec");
        }
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            narrow ? "kernel_core_mul_mv_bf16_f32_splitk_multi3_rows"
                   : "kernel_core_mul_mv_bf16_f32_wide_multi3_rows");
        if (!pipeline) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc setComputePipelineState:pipeline];
        for (int slot = 0; slot < 3; slot++) {
            const int i = slot < count ? slot : count - 1;
            [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)slot];
            [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(3 + slot)];
            [enc setBuffer:ds4_gpu_tensor_buffer(items[i].x)
                    offset:ds4_gpu_tensor_offset(items[i].x) atIndex:(NSUInteger)(6 + slot)];
            [enc setBuffer:ds4_gpu_tensor_buffer(items[i].out)
                    offset:ds4_gpu_tensor_offset(items[i].out) atIndex:(NSUInteger)(9 + slot)];
        }
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, (max_rows + rows_per_tg - 1u) / rows_per_tg,
                                              (NSUInteger)count)
            threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1u, 1u)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "BF16 multi rows matvec");
    }
}

int ds4_gpu_core_vision_matmul_bf16(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    g_core_gpu_vision_scope++;
    const int ok = ds4_gpu_core_matmul_bf16(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_rows);
    g_core_gpu_vision_scope--;
    return ok;
}
