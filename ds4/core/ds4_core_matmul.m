typedef enum {
    DS4_CORE_MM_Q8_0,
    DS4_CORE_MM_Q4_0,
    DS4_CORE_MM_Q4_K,
    DS4_CORE_MM_Q5_K,
    DS4_CORE_MM_Q6_K,
    DS4_CORE_MM_Q2_K,
    DS4_CORE_MM_IQ2_XXS,
    DS4_CORE_MM_MXFP4,
    DS4_CORE_MM_F16,
    DS4_CORE_MM_BF16,
    DS4_CORE_MM_F32,
    DS4_CORE_MM_FORMAT_COUNT,
} ds4_core_mm_format;

static const char *ds4_core_mm_format_name(ds4_core_mm_format format) {
    switch (format) {
    case DS4_CORE_MM_Q8_0:    return "q8_0";
    case DS4_CORE_MM_Q4_0:    return "q4_0";
    case DS4_CORE_MM_Q4_K:    return "q4_K";
    case DS4_CORE_MM_Q5_K:    return "q5_K";
    case DS4_CORE_MM_Q6_K:    return "q6_K";
    case DS4_CORE_MM_Q2_K:    return "q2_K";
    case DS4_CORE_MM_IQ2_XXS: return "iq2_xxs";
    case DS4_CORE_MM_MXFP4:   return "mxfp4";
    case DS4_CORE_MM_F16:     return "f16";
    case DS4_CORE_MM_BF16:    return "bf16";
    case DS4_CORE_MM_F32:     return "f32";
    case DS4_CORE_MM_FORMAT_COUNT: break;
    }
    return NULL;
}

static int ds4_core_mm_format_of_tensor(uint32_t weight_type) {
    switch (weight_type) {
    case DS4_METAL_TENSOR_Q8_0:    return DS4_CORE_MM_Q8_0;
    case DS4_METAL_TENSOR_Q4_0:    return DS4_CORE_MM_Q4_0;
    case DS4_METAL_TENSOR_Q4_K:    return DS4_CORE_MM_Q4_K;
    case DS4_METAL_TENSOR_Q5_K:    return DS4_CORE_MM_Q5_K;
    case DS4_METAL_TENSOR_Q6_K:    return DS4_CORE_MM_Q6_K;
    case DS4_METAL_TENSOR_Q2_K:    return DS4_CORE_MM_Q2_K;
    case DS4_METAL_TENSOR_IQ2_XXS: return DS4_CORE_MM_IQ2_XXS;
    case DS4_METAL_TENSOR_MXFP4:   return DS4_CORE_MM_MXFP4;
    }
    return -1;
}

static bool ds4_core_quant_row_bytes(uint32_t weight_type, uint32_t in_dim, uint64_t *out) {
    if (ds4_gpu_quant_row_bytes(weight_type, in_dim, out)) return true;
    if (!out || in_dim == 0) return false;
    switch (weight_type) {
    case DS4_METAL_TENSOR_Q2_K:
        if ((in_dim % 256u) != 0u) return false;
        *out = (uint64_t)(in_dim / 256u) * 84ull;
        return true;
    case DS4_METAL_TENSOR_IQ2_XXS:
        if ((in_dim % 256u) != 0u) return false;
        *out = (uint64_t)(in_dim / 256u) * 66ull;
        return true;
    case DS4_METAL_TENSOR_MXFP4:
        if ((in_dim % 32u) != 0u) return false;
        *out = (uint64_t)(in_dim / 32u) * 17ull;
        return true;
    default:
        return false;
    }
}

static int ds4_core_mm_tail_enabled(void);

static bool ds4_core_mm_switched_off(const char *name) {
    const char *e = getenv(name);
    return e && strcmp(e, "0") == 0;
}

static uint64_t ds4_core_nax_min_rows(void) {
    return ds4_gpu_env_u64("DS4_CORE_NAX_MIN_ROWS", 8u, 1u, 65536u);
}

static bool ds4_core_mm_small_nax_enabled(uint64_t n_tok) {
    return ds4_gpu_mpp_available() &&
           n_tok >= ds4_core_nax_min_rows() &&
           !ds4_core_mm_switched_off("DS4_CORE_MM_STAGED_SMALL");
}

static bool ds4_core_mm_small_nax_takes(uint64_t in_dim, uint64_t out_dim, uint64_t n_tok) {
    if (!ds4_core_mm_small_nax_enabled(n_tok) || n_tok > INT32_MAX ||
        in_dim == 0 || in_dim > INT32_MAX || (in_dim % 32u) != 0u ||
        out_dim == 0 || out_dim > INT32_MAX || (out_dim % 64u) != 0u) {
        return false;
    }
    const char *force = getenv("DS4_CORE_MM_KERNEL");
    if (force && strcmp(force, "staged") != 0 && !ds4_core_mm_tail_enabled()) {
        return (n_tok % 32u) == 0u;
    }
    return true;
}

static int ds4_gpu_nax_w8_enabled(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DS4_NAX_W8"); v = (e && e[0] == '0') ? 0 : 1; }
    return v;
}

static id<MTLBuffer> g_core_mm_x_half;
static NSUInteger    g_core_mm_x_half_bytes;

static int g_core_mm_same_input;
static struct {
    void      *cb;
    void      *xbuf;
    void      *half;
    NSUInteger xoff;
    uint64_t   span;
    const ds4_gpu_tensor *xh;
    bool       is_bf16;
} g_core_mm_x_half_holds;

void ds4_gpu_core_mm_same_input(int on) {
    g_core_mm_same_input = on != 0;
    memset(&g_core_mm_x_half_holds, 0, sizeof(g_core_mm_x_half_holds));
}

int ds4_gpu_core_mm_rows_have_half(const ds4_gpu_tensor *x, const ds4_gpu_tensor *xh, uint64_t n) {
    ds4_gpu_core_mm_same_input(1);
    id<MTLBuffer> xbuf = x ? ds4_gpu_tensor_buffer(x) : nil;
    id<MTLBuffer> hbuf = xh ? ds4_gpu_tensor_buffer(xh) : nil;
    if (!xbuf || !hbuf || n == 0 ||
        ds4_gpu_tensor_bytes(x) < n * sizeof(float) ||
        ds4_gpu_tensor_bytes(xh) < n * sizeof(uint16_t)) {
        return 0;
    }
    g_core_mm_x_half_holds.cb = NULL;
    g_core_mm_x_half_holds.xbuf = (__bridge void *)xbuf;
    g_core_mm_x_half_holds.half = (__bridge void *)hbuf;
    g_core_mm_x_half_holds.xoff = (NSUInteger)ds4_gpu_tensor_offset(x);
    g_core_mm_x_half_holds.span = n;
    g_core_mm_x_half_holds.xh = xh;
    g_core_mm_x_half_holds.is_bf16 = false;
    return 1;
}

static const ds4_gpu_tensor *ds4_core_mm_half_rows_of(const ds4_gpu_tensor *x, uint64_t n) {
    if (!g_core_mm_same_input || g_core_mm_x_half_holds.is_bf16 || !g_core_mm_x_half_holds.xh || !x) return NULL;
    id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
    if (!xbuf || g_core_mm_x_half_holds.xbuf != (__bridge void *)xbuf ||
        g_core_mm_x_half_holds.xoff != (NSUInteger)ds4_gpu_tensor_offset(x) ||
        n > g_core_mm_x_half_holds.span) {
        return NULL;
    }
    return g_core_mm_x_half_holds.xh;
}

typedef enum {
    DS4_CORE_KERNEL_NONE,
    DS4_CORE_KERNEL_RHS,
    DS4_CORE_KERNEL_TILE,
    DS4_CORE_KERNEL_STAGED,
} ds4_core_mm_kernel;

static int ds4_core_tune_pick_mm(uint32_t format, uint64_t k, uint64_t n, uint64_t rows,
                                 int default_variant);

static int g_core_mm_tune_variant = -1;

static bool ds4_core_mm_staged_rows(ds4_core_mm_format format, uint64_t in_dim,
                                    uint64_t out_dim, uint64_t rows) {
    const char *force = getenv("DS4_CORE_MM_KERNEL");
    if (force && strcmp(force, "staged") == 0) return true;
    return ds4_core_tune_pick_mm((uint32_t)format, in_dim, out_dim, rows,
                                 (int)DS4_CORE_KERNEL_STAGED) == (int)DS4_CORE_KERNEL_STAGED;
}

static bool ds4_core_mm_staged_fits(const ds4_gpu_mul_mm_args *args, NSUInteger halfoff) {
    return (args->ne00 % 32) == 0 && (halfoff % 8u) == 0 &&
           (args->nb11 % 16u) == 0 && (args->nb12 % 16u) == 0 && (args->nb13 % 16u) == 0;
}

static ds4_core_mm_kernel ds4_core_mm_kernel_for(ds4_core_mm_format format,
                                                 const ds4_gpu_mul_mm_args *args,
                                                 NSUInteger halfoff) {
    const bool staged = ds4_core_mm_staged_fits(args, halfoff);
    if ((args->ne1 % 32) != 0) return staged ? DS4_CORE_KERNEL_STAGED : DS4_CORE_KERNEL_NONE;
    const bool tile = (args->ne1 % 64) == 0 && (args->ne00 % 64) == 0;
    const char *force = getenv("DS4_CORE_MM_KERNEL");
    if (force && strcmp(force, "rhs") == 0) return DS4_CORE_KERNEL_RHS;
    if (force && strcmp(force, "tile") == 0) return tile ? DS4_CORE_KERNEL_TILE : DS4_CORE_KERNEL_RHS;
    if (force && strcmp(force, "staged") == 0)
        return staged ? DS4_CORE_KERNEL_STAGED : tile ? DS4_CORE_KERNEL_TILE : DS4_CORE_KERNEL_RHS;
    const ds4_core_mm_kernel fallback = staged ? DS4_CORE_KERNEL_STAGED :
        tile ? DS4_CORE_KERNEL_TILE : DS4_CORE_KERNEL_RHS;
    if (g_core_mm_tune_variant >= 0) return (ds4_core_mm_kernel)g_core_mm_tune_variant;
    const ds4_core_mm_kernel kernel = (ds4_core_mm_kernel)ds4_core_tune_pick_mm(
        (uint32_t)format, (uint64_t)args->ne00, (uint64_t)args->ne0, (uint64_t)args->ne1,
        (int)fallback);
    if (kernel == DS4_CORE_KERNEL_STAGED && !staged)
        return tile ? DS4_CORE_KERNEL_TILE : DS4_CORE_KERNEL_RHS;
    if (kernel == DS4_CORE_KERNEL_TILE && !tile) return DS4_CORE_KERNEL_RHS;
    return kernel;
}

static uint32_t ds4_core_mm_k_partitions(const ds4_gpu_mul_mm_args *args, uint32_t batch) {
    const char *e = getenv("DS4_CORE_MM_SPLITK");
    const bool on = !(e && strcmp(e, "0") == 0);
    if (!on || batch != 1u) return 1u;
    const uint64_t tiles = (uint64_t)(args->ne0 / 64) * (uint64_t)((args->ne1 + 63) / 64);
    const int64_t K = args->ne00;
    uint32_t split = 1u;
    while (split < 4u && tiles * split * 2u <= 256u &&
           K % ((int64_t)split * 2 * 64) == 0 && K / ((int64_t)split * 2) >= 256) {
        split *= 2u;
    }
    return split;
}

static id<MTLBuffer> g_core_mm_split_part;
static NSUInteger    g_core_mm_split_part_bytes;

static int ds4_core_mm_encode_impl(
        id<MTLCommandBuffer>  cb,
        ds4_core_mm_format    format,
        ds4_gpu_mul_mm_args   args,
        uint32_t              batch,
        id<MTLBuffer>         wbuf,
        NSUInteger            woff,
        id<MTLBuffer>         xbuf,
        NSUInteger            xoff,
        id<MTLBuffer>         outbuf,
        NSUInteger            outoff,
        bool                  any_rows,
        ds4_core_mm_kernel    pin,
        bool                 *rbf16) {
    const bool round_asked = rbf16 && *rbf16;
    if (rbf16) *rbf16 = false;
    const char *fmt = ds4_core_mm_format_name(format);
    if (!fmt || !cb || !wbuf || !xbuf || !outbuf || batch == 0 ||
        !ds4_gpu_mpp_available() ||
        args.ne1 < 1 || (!any_rows && (args.ne1 < 32 || (args.ne1 % 32) != 0)) ||
        args.ne00 <= 0 || (args.ne00 % 32) != 0 ||
        args.ne0 <= 0 || (args.ne0 % 64) != 0 ||
        args.ne12 <= 0 || args.nb10 != sizeof(float) ||
        (args.nb11 % sizeof(float)) != 0 || (args.nb12 % sizeof(float)) != 0 ||
        (args.nb13 % sizeof(float)) != 0) {
        return 0;
    }

    const uint64_t i12_max = (uint64_t)MIN((int64_t)batch, (int64_t)args.ne12) - 1u;
    const uint64_t i13_max = (uint64_t)(batch - 1u) / (uint64_t)args.ne12;
    const uint64_t span = (i12_max * args.nb12 + i13_max * args.nb13 +
                           (uint64_t)(args.ne1 - 1) * args.nb11) / sizeof(float) +
                          (uint64_t)args.ne00;
    const NSUInteger x_bytes = [xbuf length];
    if (xoff > x_bytes || span > (x_bytes - xoff) / sizeof(float)) return 0;

    if (!ds4_gpu_ensure_scratch_buffer(&g_core_mm_x_half, &g_core_mm_x_half_bytes,
                                       (NSUInteger)(span * sizeof(uint16_t)),
                                       "core matmul half activations")) {
        return 0;
    }

    const bool external = g_core_mm_x_half_holds.xh != NULL;
    const bool held = g_core_mm_same_input && !g_core_mm_x_half_holds.is_bf16 &&
        (external || (g_core_mm_x_half_holds.cb == (__bridge void *)cb &&
                      g_core_mm_x_half_holds.half == (__bridge void *)g_core_mm_x_half)) &&
        g_core_mm_x_half_holds.xbuf == (__bridge void *)xbuf &&
        g_core_mm_x_half_holds.xoff == xoff &&
        span <= g_core_mm_x_half_holds.span;
    id<MTLBuffer> halfbuf = g_core_mm_x_half;
    NSUInteger halfoff = 0;
    if (held && external) {
        halfbuf = ds4_gpu_tensor_buffer(g_core_mm_x_half_holds.xh);
        halfoff = (NSUInteger)ds4_gpu_tensor_offset(g_core_mm_x_half_holds.xh);
    }

    const ds4_core_mm_kernel kernel = pin == DS4_CORE_KERNEL_NONE ? ds4_core_mm_kernel_for(format, &args, halfoff) :
        pin == DS4_CORE_KERNEL_STAGED && ds4_core_mm_staged_fits(&args, halfoff) ? pin : DS4_CORE_KERNEL_NONE;
    if (kernel == DS4_CORE_KERNEL_NONE) return 0;
    const uint32_t split = kernel == DS4_CORE_KERNEL_STAGED && pin == DS4_CORE_KERNEL_NONE ?
        ds4_core_mm_k_partitions(&args, batch) : 1u;
    char name[64];
    const bool rounds = round_asked && format == DS4_CORE_MM_Q8_0;
    const char *store = rounds && split == 1u ? "_rbf16" : "";
    uint64_t tile_n = 64u;
    uint64_t staged_bm = 64u;
    NSUInteger threads = 128u;
    if (kernel == DS4_CORE_KERNEL_STAGED) {
        const char *bm_tag = "";
        if ((args.ne00 % 64) != 0 || args.ne1 <= 16) {
            staged_bm = 16u;
            threads = 64u;
            bm_tag = "_bm16";
        } else if (args.ne1 <= 32) {
            staged_bm = 32u;
            bm_tag = "_bm32";
        }
        snprintf(name, sizeof(name), "kernel_core_mm_staged%s%s_%s%s", bm_tag, split > 1u ? "_split" : "", fmt, store);
    } else if (kernel == DS4_CORE_KERNEL_TILE) {
        snprintf(name, sizeof(name), "kernel_core_mm_tile_%s%s", fmt, store);
    } else {
        tile_n = (args.ne1 % 128) == 0 ? 128u : (args.ne1 % 64) == 0 ? 64u : 32u;
        const bool w8 = tile_n == 128u && format == DS4_CORE_MM_Q4_K && ds4_gpu_nax_w8_enabled();
        snprintf(name, sizeof(name), "kernel_core_mm_%s_n%u%s%s", fmt, (unsigned)tile_n, w8 ? "_w8" : "", store);
        if (w8) threads = 256u;
    }
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mm_pipeline(name, false, false);
    id<MTLComputePipelineState> convert = ds4_gpu_get_pipeline("kernel_core_f32_to_f16");
    id<MTLComputePipelineState> sum = split > 1u ?
        ds4_gpu_get_pipeline(rounds ? "kernel_core_mm_splitk_sum_rbf16" : "kernel_core_mm_splitk_sum") : nil;
    if (!pipeline || !convert || (split > 1u && !sum)) {
        ds4_gpu_warn_mpp_fallback();
        return 0;
    }
    const uint64_t part_floats = (uint64_t)split * (uint64_t)args.ne1 * (uint64_t)args.ne0;
    if (split > 1u &&
        !ds4_gpu_ensure_scratch_buffer(&g_core_mm_split_part, &g_core_mm_split_part_bytes,
                                       (NSUInteger)(part_floats * sizeof(float)), "core matmul K partials")) {
        return 0;
    }

    id<MTLComputeCommandEncoder> enc;
    if (!held) {
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:convert];
        [enc setBuffer:xbuf offset:xoff atIndex:0];
        [enc setBuffer:g_core_mm_x_half offset:0 atIndex:1];
        [enc setBytes:&span length:sizeof(span) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((span + 1023u) / 1024u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (g_core_mm_same_input) {
            g_core_mm_x_half_holds.cb = (__bridge void *)cb;
            g_core_mm_x_half_holds.xbuf = (__bridge void *)xbuf;
            g_core_mm_x_half_holds.half = (__bridge void *)g_core_mm_x_half;
            g_core_mm_x_half_holds.xoff = xoff;
            g_core_mm_x_half_holds.span = span;
            g_core_mm_x_half_holds.xh = NULL;
            g_core_mm_x_half_holds.is_bf16 = false;
        } else {
            memset(&g_core_mm_x_half_holds, 0, sizeof(g_core_mm_x_half_holds));
        }
    }

    args.nb10 = sizeof(uint16_t);
    args.nb11 /= 2u;
    args.nb12 /= 2u;
    args.nb13 /= 2u;

    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wbuf offset:woff atIndex:1];
    [enc setBuffer:halfbuf offset:halfoff atIndex:2];
    if (kernel == DS4_CORE_KERNEL_STAGED) {
        const int32_t k_part = args.ne00 / (int32_t)split;
        if (split > 1u) [enc setBuffer:g_core_mm_split_part offset:0 atIndex:3];
        else            [enc setBuffer:outbuf offset:outoff atIndex:3];
        [enc setBytes:&k_part length:sizeof(k_part) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(((uint64_t)args.ne1 + staged_bm - 1u) / staged_bm),
                                              (NSUInteger)(args.ne0 / 64),
                                              split > 1u ? split : batch)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    } else {
        [enc setBuffer:outbuf offset:outoff atIndex:3];
        if (kernel == DS4_CORE_KERNEL_RHS) {
            [enc setThreadgroupMemoryLength:2u * 64u * 32u * sizeof(uint16_t) atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint64_t)args.ne1 / tile_n),
                                              (NSUInteger)(args.ne0 / 64),
                                              batch)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    ds4_gpu_end_compute_encoder(cb, enc);
    if (split > 1u) {
        const uint32_t p[4] = {
            (uint32_t)args.ne0, (uint32_t)args.ne1, split,
            (uint32_t)(args.dst_nb1 ? args.dst_nb1 : (uint64_t)args.ne0),
        };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:sum];
        [enc setBuffer:g_core_mm_split_part offset:0 atIndex:0];
        [enc setBuffer:outbuf offset:outoff atIndex:1];
        [enc setBytes:p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)args.ne0 + 63u) / 64u, (NSUInteger)args.ne1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
    }
    if (rbf16) *rbf16 = rounds;
    return 1;
}

static int ds4_core_mm_encode_exact_bf16(
        id<MTLCommandBuffer> cb,
        ds4_gpu_mul_mm_args  args,
        id<MTLBuffer>        wbuf,
        NSUInteger           woff,
        id<MTLBuffer>        xbuf,
        NSUInteger           xoff,
        id<MTLBuffer>        outbuf,
        NSUInteger           outoff) {
    if (!cb || !wbuf || !xbuf || !outbuf || !ds4_gpu_mpp_available() ||
        args.ne1 < 1 || args.ne1 > 32 || args.ne00 <= 0 || (args.ne00 % 32) != 0 ||
        args.ne0 <= 0 || (args.ne0 % 64) != 0 ||
        args.ne12 <= 0 || args.nb10 != sizeof(float) ||
        (args.nb11 % 16u) != 0 || (woff & 15u) != 0u || (xoff & 15u) != 0u) {
        return 0;
    }
    const uint64_t span = (uint64_t)(args.ne1 - 1) * (args.nb11 / sizeof(float)) + (uint64_t)args.ne00;
    const NSUInteger x_bytes = [xbuf length];
    if (xoff > x_bytes || span > (x_bytes - xoff) / sizeof(float)) return 0;

    const bool use_bm16 = args.ne1 <= 16 || (args.ne00 % 64) != 0;
    const uint32_t bm = use_bm16 ? 16u : 32u;
    const NSUInteger threads = use_bm16 ? 64u : 128u;
    const uint32_t split = ds4_core_mm_k_partitions(&args, 1u);
    const char *name = use_bm16
        ? (split > 1u ? "kernel_core_mm_staged_bm16_split_exact_bf16" : "kernel_core_mm_staged_bm16_exact_bf16")
        : (split > 1u ? "kernel_core_mm_staged_bm32_split_exact_bf16" : "kernel_core_mm_staged_bm32_exact_bf16");
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mm_pipeline(name, false, false);
    id<MTLComputePipelineState> sum = split > 1u ? ds4_gpu_get_pipeline("kernel_core_mm_splitk_sum") : nil;
    if (!pipeline || (split > 1u && !sum)) {
        ds4_gpu_warn_mpp_fallback();
        return 0;
    }
    const uint64_t part_floats = (uint64_t)split * (uint64_t)args.ne1 * (uint64_t)args.ne0;
    if (split > 1u &&
        !ds4_gpu_ensure_scratch_buffer(&g_core_mm_split_part, &g_core_mm_split_part_bytes,
                                       (NSUInteger)(part_floats * sizeof(float)), "core matmul K partials")) {
        return 0;
    }
    const int32_t k_part = args.ne00 / (int32_t)split;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wbuf offset:woff atIndex:1];
    [enc setBuffer:xbuf offset:xoff atIndex:2];
    if (split > 1u) [enc setBuffer:g_core_mm_split_part offset:0 atIndex:3];
    else            [enc setBuffer:outbuf offset:outoff atIndex:3];
    [enc setBytes:&k_part length:sizeof(k_part) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(((uint64_t)args.ne1 + bm - 1u) / bm),
                                          (NSUInteger)(args.ne0 / 64),
                                          split)
         threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    if (split > 1u) {
        const uint32_t p[4] = {
            (uint32_t)args.ne0, (uint32_t)args.ne1, split,
            (uint32_t)(args.dst_nb1 ? args.dst_nb1 : (uint64_t)args.ne0),
        };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:sum];
        [enc setBuffer:g_core_mm_split_part offset:0 atIndex:0];
        [enc setBuffer:outbuf offset:outoff atIndex:1];
        [enc setBytes:p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)args.ne0 + 63u) / 64u, (NSUInteger)args.ne1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
    }
    return 1;
}

static id<MTLBuffer> ds4_core_mm_ensure_bf16_x(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        xbuf,
        NSUInteger           xoff,
        uint64_t             span) {
    if (!cb || !xbuf || span == 0 || (xoff & 15u) != 0u) return nil;
    const NSUInteger x_bytes = [xbuf length];
    if (xoff > x_bytes || span > (x_bytes - xoff) / sizeof(float)) return nil;
    if (!ds4_gpu_ensure_scratch_buffer(&g_core_mm_x_half, &g_core_mm_x_half_bytes,
                                       (NSUInteger)(span * sizeof(uint16_t)),
                                       "core matmul bf16 activations")) {
        return nil;
    }
    const bool held = g_core_mm_same_input && g_core_mm_x_half_holds.is_bf16 &&
        g_core_mm_x_half_holds.xh == NULL &&
        g_core_mm_x_half_holds.cb == (__bridge void *)cb &&
        g_core_mm_x_half_holds.half == (__bridge void *)g_core_mm_x_half &&
        g_core_mm_x_half_holds.xbuf == (__bridge void *)xbuf &&
        g_core_mm_x_half_holds.xoff == xoff &&
        span <= g_core_mm_x_half_holds.span;
    if (!held) {
        id<MTLComputePipelineState> convert = ds4_gpu_get_pipeline("kernel_core_f32_to_bf16");
        if (!convert) return nil;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:convert];
        [enc setBuffer:xbuf offset:xoff atIndex:0];
        [enc setBuffer:g_core_mm_x_half offset:0 atIndex:1];
        [enc setBytes:&span length:sizeof(span) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((span + 1023u) / 1024u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (g_core_mm_same_input) {
            g_core_mm_x_half_holds.cb = (__bridge void *)cb;
            g_core_mm_x_half_holds.xbuf = (__bridge void *)xbuf;
            g_core_mm_x_half_holds.half = (__bridge void *)g_core_mm_x_half;
            g_core_mm_x_half_holds.xoff = xoff;
            g_core_mm_x_half_holds.span = span;
            g_core_mm_x_half_holds.xh = NULL;
            g_core_mm_x_half_holds.is_bf16 = true;
        } else {
            memset(&g_core_mm_x_half_holds, 0, sizeof(g_core_mm_x_half_holds));
        }
    }
    return g_core_mm_x_half;
}

static int ds4_core_mm_encode_bf16_act(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        wbuf,
        NSUInteger           woff,
        uint32_t             full_in_dim,
        uint32_t             k_off,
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
        batch == 0 || width == 0 || (width % 64u) != 0 ||
        rows == 0 || (rows % 64u) != 0 || (full_in_dim % 8u) != 0 ||
        k_off > full_in_dim || width > full_in_dim - k_off ||
        out_stride < out_col0 + rows || (xoff & 15u) != 0u || (outoff & 3u) != 0u) {
        return 0;
    }
    const NSUInteger w_bytes = [wbuf length];
    const uint64_t k_off_bytes = (uint64_t)k_off * sizeof(uint16_t);
    if (woff > w_bytes || k_off_bytes > (uint64_t)(w_bytes - woff)) return 0;
    const NSUInteger w_slice_off = woff + (NSUInteger)k_off_bytes;
    const uint64_t w_need = ((uint64_t)(rows - 1u) * full_in_dim + width) * sizeof(uint16_t);
    if ((w_slice_off & 15u) != 0u || w_need > (uint64_t)(w_bytes - w_slice_off)) return 0;
    const NSUInteger out_bytes = [outbuf length];
    if (outoff > out_bytes || (uint64_t)batch * out_stride * sizeof(float) > (uint64_t)(out_bytes - outoff)) {
        return 0;
    }
    const uint64_t span = (uint64_t)batch * width;
    ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(width, rows, batch, (uint64_t)full_in_dim * sizeof(uint16_t));
    args.dst_nb1 = out_stride;
    args.nb10 = sizeof(uint16_t);
    args.nb11 = (uint64_t)width * sizeof(uint16_t);
    args.nb12 = span * sizeof(uint16_t);
    args.nb13 = args.nb12;
    const uint32_t split = ds4_core_mm_k_partitions(&args, 1u);
    const bool mpp = ds4_gpu_mpp_available() != 0;
    const uint32_t bm = mpp ? (batch <= 16u ? 16u : (batch <= 32u ? 32u : 64u))
                            : (batch <= 32u ? 32u : 64u);
    const NSUInteger threads = (mpp && bm == 16u) ? 64u : 128u;
    const char *kname = mpp
        ? (bm == 16u
            ? (split > 1u ? "kernel_core_mm_staged_bm16_split_bf16_bf16" : "kernel_core_mm_staged_bm16_bf16_bf16")
            : bm == 32u
                ? (split > 1u ? "kernel_core_mm_staged_bm32_split_bf16_bf16" : "kernel_core_mm_staged_bm32_bf16_bf16")
                : (split > 1u ? "kernel_core_mm_staged_split_bf16_bf16" : "kernel_core_mm_staged_bf16_bf16"))
        : (bm == 32u
            ? (split > 1u ? "kernel_core_mm_split_bf16_bf16_m3_bm32" : "kernel_core_mm_bf16_bf16_m3_bm32")
            : (split > 1u ? "kernel_core_mm_split_bf16_bf16_m3_bm64" : "kernel_core_mm_bf16_bf16_m3_bm64"));
    id<MTLComputePipelineState> pipeline = mpp
        ? ds4_gpu_get_mul_mm_pipeline(kname, false, false)
        : ds4_gpu_get_pipeline(kname);
    id<MTLComputePipelineState> sum = split > 1u ? ds4_gpu_get_pipeline("kernel_core_mm_splitk_sum") : nil;
    if (!pipeline || (split > 1u && !sum)) return 0;
    const uint64_t part_floats = (uint64_t)split * (uint64_t)batch * (uint64_t)rows;
    if (split > 1u &&
        !ds4_gpu_ensure_scratch_buffer(&g_core_mm_split_part, &g_core_mm_split_part_bytes,
                                       (NSUInteger)(part_floats * sizeof(float)), "core matmul K partials")) {
        return 0;
    }
    id<MTLBuffer> bfbuf = ds4_core_mm_ensure_bf16_x(cb, xbuf, xoff, span);
    if (!bfbuf) return 0;
    const NSUInteger dst_off = outoff + (NSUInteger)((uint64_t)out_col0 * sizeof(float));
    const int32_t k_part = (int32_t)(width / split);
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wbuf offset:w_slice_off atIndex:1];
    [enc setBuffer:bfbuf offset:0 atIndex:2];
    if (split > 1u) [enc setBuffer:g_core_mm_split_part offset:0 atIndex:3];
    else            [enc setBuffer:outbuf offset:dst_off atIndex:3];
    [enc setBytes:&k_part length:sizeof(k_part) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(((uint64_t)batch + (uint64_t)bm - 1u) / (uint64_t)bm),
                                          (NSUInteger)(rows / 64u),
                                          split)
         threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    if (split > 1u) {
        const uint32_t p[4] = { rows, batch, split, out_stride };
        enc = ds4_gpu_compute_encoder(cb);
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

static int ds4_core_mm_encode_exact_q8_0(
        id<MTLCommandBuffer>  cb,
        ds4_gpu_mul_mm_args   args,
        uint32_t              batch,
        id<MTLBuffer>         wbuf,
        NSUInteger            woff,
        id<MTLBuffer>         xbuf,
        NSUInteger            xoff,
        id<MTLBuffer>         outbuf,
        NSUInteger            outoff,
        bool                 *rbf16) {
    const bool rounds = rbf16 && *rbf16;
    if (rbf16) *rbf16 = false;
    if (!cb || !wbuf || !xbuf || !outbuf || batch == 0 ||
        !ds4_gpu_mpp_available() ||
        args.ne1 < 1 || args.ne00 <= 0 || (args.ne00 % 32) != 0 ||
        args.ne0 <= 0 || (args.ne0 % 64) != 0 ||
        args.ne12 <= 0 || args.nb10 != sizeof(float) ||
        (args.nb11 % sizeof(float)) != 0 || (args.nb12 % sizeof(float)) != 0 ||
        (args.nb13 % sizeof(float)) != 0) {
        return 0;
    }

    const uint64_t i12_max = (uint64_t)MIN((int64_t)batch, (int64_t)args.ne12) - 1u;
    const uint64_t i13_max = (uint64_t)(batch - 1u) / (uint64_t)args.ne12;
    const uint64_t span = (i12_max * args.nb12 + i13_max * args.nb13 +
                           (uint64_t)(args.ne1 - 1) * args.nb11) / sizeof(float) +
                          (uint64_t)args.ne00;
    const NSUInteger x_bytes = [xbuf length];
    if (xoff > x_bytes || span > (x_bytes - xoff) / sizeof(float)) return 0;

    const char *e = getenv("DS4_CORE_MM_SPLITK");
    const bool split_on = !(e && strcmp(e, "0") == 0);
    uint32_t split = 1u;
    if (split_on && batch == 1u) {
        const uint64_t tiles = (uint64_t)(args.ne0 / 64) * (uint64_t)((args.ne1 + 63) / 64);
        const int64_t K = args.ne00;
        while (split < 4u && tiles * split * 2u <= 256u &&
               K % ((int64_t)split * 2 * 32) == 0 && K / ((int64_t)split * 2) >= 128) {
            split *= 2u;
        }
    }

    const char *name = split > 1u ? "kernel_core_mm_staged_split_exact_q8_0" :
                       rounds ? "kernel_core_mm_staged_exact_q8_0_rbf16" :
                       "kernel_core_mm_staged_exact_q8_0";
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mm_pipeline(name, false, false);
    id<MTLComputePipelineState> sum = split > 1u ?
        ds4_gpu_get_pipeline(rounds ? "kernel_core_mm_splitk_sum_rbf16" : "kernel_core_mm_splitk_sum") : nil;
    if (!pipeline || (split > 1u && !sum)) {
        ds4_gpu_warn_mpp_fallback();
        return 0;
    }
    const uint64_t part_floats = (uint64_t)split * (uint64_t)args.ne1 * (uint64_t)args.ne0;
    if (split > 1u &&
        !ds4_gpu_ensure_scratch_buffer(&g_core_mm_split_part, &g_core_mm_split_part_bytes,
                                       (NSUInteger)(part_floats * sizeof(float)), "core matmul K partials")) {
        return 0;
    }

    const int32_t k_part = args.ne00 / (int32_t)split;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wbuf offset:woff atIndex:1];
    [enc setBuffer:xbuf offset:xoff atIndex:2];
    if (split > 1u) [enc setBuffer:g_core_mm_split_part offset:0 atIndex:3];
    else            [enc setBuffer:outbuf offset:outoff atIndex:3];
    [enc setBytes:&k_part length:sizeof(k_part) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(((uint64_t)args.ne1 + 63u) / 64u),
                                          (NSUInteger)(args.ne0 / 64),
                                          split > 1u ? split : batch)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    if (split > 1u) {
        const uint32_t p[4] = {
            (uint32_t)args.ne0, (uint32_t)args.ne1, split,
            (uint32_t)(args.dst_nb1 ? args.dst_nb1 : (uint64_t)args.ne0),
        };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:sum];
        [enc setBuffer:g_core_mm_split_part offset:0 atIndex:0];
        [enc setBuffer:outbuf offset:outoff atIndex:1];
        [enc setBytes:p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)args.ne0 + 63u) / 64u, (NSUInteger)args.ne1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
    }
    if (rbf16) *rbf16 = rounds;
    return 1;
}

int ds4_gpu_matmul_q8_0_exact_nax_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok) {
    if (!out || !x || !model_map || !n_tok || n_tok > INT32_MAX ||
        !in_dim || in_dim > INT32_MAX || (in_dim % 32u) != 0 ||
        !out_dim || out_dim > INT32_MAX || (out_dim % 64u) != 0) {
        return 0;
    }
    if ((!g_initialized && !ds4_gpu_init()) || !ds4_gpu_mpp_available()) return 0;
    const uint64_t row_bytes = (in_dim / 32u) * 34u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
    if (ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float)) {
        return 0;
    }
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, weight_bytes, &inner);
        if (!wbuf || (inner % sizeof(uint16_t)) != 0) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        bool rbf16 = ds4_gpu_store_bf16_wanted();
        const int ok = ds4_core_mm_encode_exact_q8_0(
            cb, ds4_gpu_make_mm_args(in_dim, out_dim, n_tok, row_bytes), 1u,
            wbuf, (NSUInteger)inner,
            ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_offset(x),
            ds4_gpu_tensor_buffer(out), ds4_gpu_tensor_offset(out), &rbf16);
        if (!ok) return 0;
        if (rbf16) ds4_gpu_store_bf16_took();
        return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 exact NAX matmul");
    }
}

static int ds4_core_mm_encode(
        id<MTLCommandBuffer>  cb,
        ds4_core_mm_format    format,
        ds4_gpu_mul_mm_args   args,
        uint32_t              batch,
        id<MTLBuffer>         wbuf,
        NSUInteger            woff,
        id<MTLBuffer>         xbuf,
        NSUInteger            xoff,
        id<MTLBuffer>         outbuf,
        NSUInteger            outoff,
        bool                 *rbf16) {
    return ds4_core_mm_encode_impl(cb, format, args, batch, wbuf, woff, xbuf, xoff, outbuf, outoff, false,
                                   DS4_CORE_KERNEL_NONE, rbf16);
}

static int ds4_core_attn_out_low_encode(
        id<MTLCommandBuffer>           cb,
        ds4_core_mm_format             format,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>                  src0,
        NSUInteger                     src0_off,
        id<MTLBuffer>                  src1,
        NSUInteger                     src1_off,
        id<MTLBuffer>                  dst,
        NSUInteger                     dst_off,
        bool                          *rbf16) {
    if (!cb || !mm_args || !src0 || !src1 || !dst ||
        mm_args->ne00 <= 0 || mm_args->ne0 <= 0 ||
        mm_args->ne02 <= 0 || mm_args->ne1 <= 0 || mm_args->ne21 <= 0) {
        return 0;
    }
    const uint32_t groups = (uint32_t)mm_args->ne02;
    const ds4_gpu_mul_mm_args args = {
        .ne00 = mm_args->ne00,
        .ne02 = 1,
        .nb01 = mm_args->nb01,
        .nb02 = mm_args->nb02,
        .nb03 = mm_args->nb03,
        .ne12 = (int32_t)groups,
        .nb10 = sizeof(float),
        .nb11 = mm_args->nb12,
        .nb12 = mm_args->nb11,
        .nb13 = mm_args->nb13,
        .ne0 = mm_args->ne0,
        .ne1 = mm_args->ne21,
        .r2 = 1,
        .r3 = 1,
        .dst_nb1 = (uint64_t)groups * (uint64_t)mm_args->ne0,
        .dst_nb2 = (uint64_t)mm_args->ne0,
    };
    return ds4_core_mm_encode_impl(cb, format, args, groups, src0, src0_off, src1, src1_off, dst, dst_off,
                                   true, DS4_CORE_KERNEL_STAGED, rbf16);
}

static int ds4_core_mm_tail_enabled(void);

static int ds4_core_mm_encode_rows(
        id<MTLCommandBuffer>  cb,
        ds4_core_mm_format    format,
        uint64_t              in_dim,
        uint64_t              out_dim,
        uint64_t              n_tok,
        uint64_t              row_bytes,
        uint64_t              exact_from,
        id<MTLBuffer>         wbuf,
        NSUInteger            woff,
        id<MTLBuffer>         xbuf,
        NSUInteger            xoff,
        id<MTLBuffer>         outbuf,
        NSUInteger            outoff,
        bool                 *rbf16) {
    const char *e = getenv("DS4_CORE_MM_STAGED_SMALL");
    const bool small = !(e && strcmp(e, "0") == 0);
    const char *force = getenv("DS4_CORE_MM_KERNEL");
    const bool exact = n_tok >= exact_from && ds4_core_mm_tail_enabled();
    if (n_tok < ds4_core_nax_min_rows() || (n_tok % 32u) == 0u || n_tok > INT32_MAX ||
        !(exact || (small && n_tok < exact_from)) ||
        (force && strcmp(force, "staged") != 0) ||
        !ds4_core_mm_staged_rows(format, in_dim, out_dim, n_tok)) {
        return 0;
    }
    return ds4_core_mm_encode_impl(cb, format, ds4_gpu_make_mm_args(in_dim, out_dim, n_tok, row_bytes), 1u,
                                   wbuf, woff, xbuf, xoff, outbuf, outoff, true, DS4_CORE_KERNEL_NONE, rbf16);
}

static id<MTLBuffer> g_core_tail_x;
static NSUInteger g_core_tail_x_bytes;
static id<MTLBuffer> g_core_tail_out;
static NSUInteger g_core_tail_out_bytes;
static id<MTLBuffer> g_core_tail_half;
static NSUInteger g_core_tail_half_bytes;

static int ds4_core_mm_tail_enabled(void) {
    const char *e = getenv("DS4_CORE_MM_TAIL");
    return !(e && strcmp(e, "0") == 0);
}

static int ds4_core_mm_encode_tail(
        id<MTLCommandBuffer>  cb,
        ds4_core_mm_format    format,
        uint64_t              in_dim,
        uint64_t              out_dim,
        uint64_t              rows,
        uint64_t              row_bytes,
        id<MTLBuffer>         wbuf,
        NSUInteger            woff,
        id<MTLBuffer>         xbuf,
        NSUInteger            xoff,
        id<MTLBuffer>         outbuf,
        NSUInteger            outoff,
        bool                 *rbf16) {
    if (!ds4_core_mm_tail_enabled() || rows == 0u || rows >= 32u || !cb) return 0;
    const uint64_t nx = 32u * in_dim, nx_src = rows * in_dim, no = rows * out_dim;
    if (nx > UINT32_MAX || 32u * out_dim > UINT32_MAX) return 0;
    if (xoff + nx_src * sizeof(float) > [xbuf length] || outoff + no * sizeof(float) > [outbuf length]) return 0;
    id<MTLComputePipelineState> pad = ds4_gpu_get_pipeline("kernel_core_rows_pad");
    if (!pad ||
        !ds4_gpu_ensure_scratch_buffer(&g_core_tail_x, &g_core_tail_x_bytes, (NSUInteger)(nx * sizeof(float)),
                                       "core matmul tail rows") ||
        !ds4_gpu_ensure_scratch_buffer(&g_core_tail_out, &g_core_tail_out_bytes,
                                       (NSUInteger)(32u * out_dim * sizeof(float)), "core matmul tail out")) {
        return 0;
    }
    const uint32_t n_src = (uint32_t)nx_src, n_dst = (uint32_t)nx;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pad];
    [enc setBuffer:xbuf offset:xoff atIndex:0];
    [enc setBuffer:g_core_tail_x offset:0 atIndex:1];
    [enc setBytes:&n_src length:sizeof(n_src) atIndex:2];
    [enc setBytes:&n_dst length:sizeof(n_dst) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_dst + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    const int same = g_core_mm_same_input;
    id<MTLBuffer> held_half = g_core_mm_x_half;
    const NSUInteger held_half_bytes = g_core_mm_x_half_bytes;
    g_core_mm_same_input = 0;
    g_core_mm_x_half = g_core_tail_half;
    g_core_mm_x_half_bytes = g_core_tail_half_bytes;
    const int ok = ds4_core_mm_encode(cb, format, ds4_gpu_make_mm_args(in_dim, out_dim, 32u, row_bytes), 1u,
                                      wbuf, woff, g_core_tail_x, 0, g_core_tail_out, 0, rbf16);
    g_core_tail_half = g_core_mm_x_half;
    g_core_tail_half_bytes = g_core_mm_x_half_bytes;
    g_core_mm_x_half = held_half;
    g_core_mm_x_half_bytes = held_half_bytes;
    g_core_mm_same_input = same;
    if (!ok) return 0;
    const uint32_t n_out = (uint32_t)no;
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pad];
    [enc setBuffer:g_core_tail_out offset:0 atIndex:0];
    [enc setBuffer:outbuf offset:outoff atIndex:1];
    [enc setBytes:&n_out length:sizeof(n_out) atIndex:2];
    [enc setBytes:&n_out length:sizeof(n_out) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_out + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int core_gpu_mul_u64(uint64_t a, uint64_t b, uint64_t *out);

typedef struct {
    uint64_t head_bytes, weight_bytes;
    uint64_t x_row, out_row;
} ds4_core_head_layout;

static bool ds4_core_head_layout_make(ds4_core_head_layout *layout,
                                     ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                     uint64_t model_size, uint64_t weight_offset, uint64_t row_bytes,
                                     uint32_t n_head_total, uint32_t x_stride, uint32_t n_out, uint32_t rows) {
    layout->x_row = (uint64_t)n_head_total * x_stride;
    layout->out_row = (uint64_t)n_head_total * n_out;
    return core_gpu_mul_u64(row_bytes, n_out, &layout->head_bytes) &&
           core_gpu_mul_u64(layout->head_bytes, n_head_total, &layout->weight_bytes) &&
           weight_offset <= model_size && layout->weight_bytes <= model_size - weight_offset &&
           layout->x_row <= ds4_gpu_tensor_bytes(x) / sizeof(float) / rows &&
           layout->out_row <= ds4_gpu_tensor_bytes(out) / sizeof(float) / rows;
}

static int ds4_core_head_mm_format(uint32_t weight_type, uint32_t n_in, uint32_t x_stride, uint32_t n_out,
                                  uint64_t *row_bytes) {
    if (!n_out || n_out > INT32_MAX || n_in > INT32_MAX || x_stride > INT32_MAX ||
        n_in % 32u != 0 || n_out % 64u != 0 || x_stride % 4u != 0 || x_stride < n_in ||
        !ds4_core_quant_row_bytes(weight_type, n_in, row_bytes)) return -1;
    return ds4_core_mm_format_of_tensor(weight_type);
}

bool ds4_gpu_core_head_mm_rows_available(uint32_t weight_type, uint32_t n_in, uint32_t x_stride, uint32_t n_out) {
    uint64_t row_bytes = 0;
    return ds4_core_head_mm_format(weight_type, n_in, x_stride, n_out, &row_bytes) >= 0 &&
           (g_initialized || ds4_gpu_init()) && ds4_gpu_mpp_available();
}

int ds4_gpu_core_head_mm_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t weight_offset, uint32_t weight_type,
                                     uint32_t n_head, uint32_t n_head_total, uint32_t head0,
                                     uint32_t n_in, uint32_t x_stride, uint32_t n_out,
                                     uint32_t rows) {
    if (!out || !x || !model_map || !rows || rows > INT32_MAX || !n_head || n_head > INT32_MAX ||
        head0 > n_head_total || n_head > n_head_total - head0 ||
        ds4_gpu_tensor_offset(x) % (4u * sizeof(float)) || ds4_gpu_tensor_offset(out) % sizeof(float)) return 0;
    uint64_t row_bytes = 0;
    const int format = ds4_core_head_mm_format(weight_type, n_in, x_stride, n_out, &row_bytes);
    if (format < 0) return 0;
    ds4_core_head_layout layout;
    if (!ds4_core_head_layout_make(&layout, out, x, model_size, weight_offset, row_bytes,
                                   n_head_total, x_stride, n_out, rows)) {
        fprintf(stderr, "ds4: Metal head matmul received undersized buffers\n");
        return 0;
    }
    if (layout.x_row > INT32_MAX) return 0;
    const uint64_t span = (rows - 1u) * layout.x_row + (uint64_t)(n_head - 1u) * x_stride + n_in;
    if (span > ((uint64_t)UINT32_MAX + 1u) * 4u ||
        (!g_initialized && !ds4_gpu_init()) || !ds4_gpu_mpp_available()) return 0;
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> weight = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, layout.weight_bytes,
                                                       &inner);
        if (!weight || inner % sizeof(uint16_t)) return 0;
        const ds4_gpu_mul_mm_args args = {
            .ne00 = (int32_t)n_in,
            .ne02 = (int32_t)n_head,
            .nb01 = row_bytes,
            .nb02 = layout.head_bytes,
            .nb03 = layout.head_bytes * n_head,
            .ne12 = (int32_t)n_head,
            .nb10 = sizeof(float),
            .nb11 = layout.x_row * sizeof(float),
            .nb12 = (uint64_t)x_stride * sizeof(float),
            .nb13 = (uint64_t)n_head * x_stride * sizeof(float),
            .ne0 = (int32_t)n_out,
            .ne1 = (int32_t)rows,
            .r2 = 1,
            .r3 = 1,
            .dst_nb1 = layout.out_row,
            .dst_nb2 = n_out,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const int same = g_core_mm_same_input;
        g_core_mm_same_input = 0;
        const int ok = ds4_core_mm_encode_impl(cb, (ds4_core_mm_format)format, args,
                                               n_head, weight, (NSUInteger)(inner + (uint64_t)head0 * layout.head_bytes),
                                               ds4_gpu_tensor_buffer(x),
                                               ds4_gpu_tensor_offset(x) + (NSUInteger)head0 * x_stride * sizeof(float),
                                               ds4_gpu_tensor_buffer(out),
                                               ds4_gpu_tensor_offset(out) + (NSUInteger)head0 * n_out * sizeof(float),
                                               true, DS4_CORE_KERNEL_STAGED, NULL);
        g_core_mm_same_input = same;
        if (!ok) return 0;
        return ds4_gpu_finish_command_buffer(cb, owned, "head matmul");
    }
}

