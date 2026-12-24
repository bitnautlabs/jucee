typedef struct {
    int64_t n_embd;
    int64_t n_hc;
    int64_t n_tokens;
    uint64_t nb_x0;
    uint64_t nb_x1;
    uint64_t nb_x2;
    uint64_t nb_w0;
    uint64_t nb_w1;
    uint64_t nb0;
    uint64_t nb1;
} ds4_gpu_hc_weighted_sum_args;

static int ds4_gpu_hc_weighted_sum_strided(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint64_t                weight_offset,
        uint64_t                weight_row_stride,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint64_t                out_row_stride,
        uint64_t                rows,
        const char             *label) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !residual_hc || !weights || n_embd == 0 || n_hc == 0 ||
        (weight_row_stride < (uint64_t)n_hc * sizeof(float) && !(rows && weight_row_stride == 0))) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> wbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t out_row_bytes = (uint64_t)n_embd * sizeof(float);
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out);
        if (!rows && (out_row_bytes == 0 || out_tensor_bytes < out_row_bytes || out_tensor_bytes % out_row_bytes != 0)) {
            fprintf(stderr, "ds4: Metal HC weighted sum output size is not a whole token row\n");
            return 0;
        }
        if (rows && (out_row_stride < out_row_bytes || rows > UINT32_MAX ||
                     out_tensor_bytes < (rows - 1u) * out_row_stride + out_row_bytes)) return 0;

        const uint64_t n_tokens64 = rows ? rows : out_tensor_bytes / out_row_bytes;
        if (n_tokens64 == 0 || n_tokens64 > UINT32_MAX) {
            fprintf(stderr, "ds4: Metal HC weighted sum token count is outside supported range\n");
            return 0;
        }

        const uint64_t x_row_values = (uint64_t)n_hc * n_embd;
        if (x_row_values == 0 ||
            x_row_values > UINT64_MAX / sizeof(float) ||
            n_tokens64 > UINT64_MAX / (x_row_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / ((uint64_t)n_hc * sizeof(float))) {
            fprintf(stderr, "ds4: Metal HC weighted sum activation size overflow\n");
            return 0;
        }

        const uint64_t xs = ds4_gpu_tensor_is_stream_bf16(residual_hc) ? 2u : sizeof(float);
        const uint64_t x_bytes = n_tokens64 * x_row_values * xs;
        const uint64_t w_last = weight_offset +
                                (n_tokens64 - 1u) * weight_row_stride +
                                (uint64_t)n_hc * sizeof(float);
        if (!xbuf || !wbuf || !outbuf ||
            ds4_gpu_tensor_bytes(residual_hc) < x_bytes ||
            ds4_gpu_tensor_bytes(weights) < w_last) {
            fprintf(stderr, "ds4: Metal HC weighted sum received undersized activation buffers\n");
            return 0;
        }

        ds4_gpu_hc_weighted_sum_args args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = (int64_t)n_tokens64,
            .nb_x0 = xs,
            .nb_x1 = (uint64_t)n_embd * xs,
            .nb_x2 = (uint64_t)n_hc * n_embd * xs,
            .nb_w0 = sizeof(float),
            .nb_w1 = weight_row_stride,
            .nb0 = sizeof(float),
            .nb1 = rows ? out_row_stride : (uint64_t)n_embd * sizeof(float),
        };
        const uint64_t n_elem = (uint64_t)n_embd * n_tokens64;
        const NSUInteger nth = MIN((NSUInteger)256, MAX((NSUInteger)1, (NSUInteger)n_elem));
        const NSUInteger n_tg = ((NSUInteger)n_elem + nth - 1u) / nth;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        id<MTLComputePipelineState> ws = xs == 2u ? ds4_gpu_get_pipeline("kernel_core_hc_weighted_sum_sbf16")
                                                  : g_hc_weighted_sum_pipeline;
        if (ws && xs != 2u) ws = ds4_gpu_store_bf16_pipeline(ws, "kernel_core_hc_weighted_sum_rbf16");
        if (!ws) { ds4_gpu_end_compute_encoder(cb, enc); return 0; }
        [enc setComputePipelineState:ws];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:1];
        [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(weights) + (NSUInteger)weight_offset atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, label)) return 0;
    }

    return 1;
}

int ds4_gpu_hc_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    return ds4_gpu_hc_weighted_sum_strided(out,
                                             residual_hc,
                                             weights,
                                             0,
                                             (uint64_t)n_hc * sizeof(float),
                                             n_embd,
                                             n_hc,
                                             0,
                                             0,
                                             "HC weighted sum");
}

int ds4_gpu_hc_weighted_sum_split_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
    return ds4_gpu_hc_weighted_sum_strided(out,
                                             residual_hc,
                                             split,
                                             0,
                                             mix_hc * sizeof(float),
                                             n_embd,
                                             n_hc,
                                             0,
                                             0,
                                             "HC weighted sum split");
}

int ds4_gpu_hc_weighted_sum_rows_tensor(
        ds4_gpu_tensor       *out,
        uint64_t                out_row_stride,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint64_t                weight_row_stride,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                rows) {
    if (!rows) return 0;
    return ds4_gpu_hc_weighted_sum_strided(out,
                                             residual_hc,
                                             weights,
                                             0,
                                             weight_row_stride,
                                             n_embd,
                                             n_hc,
                                             out_row_stride,
                                             rows,
                                             "HC weighted sum rows");
}

typedef struct {
    int32_t  n_hc;
    int32_t  sinkhorn_iters;
    int64_t  n_rows;
    int64_t  mix_hc;
    uint64_t nb01;
    uint64_t nb1;
    float    eps;
} ds4_gpu_hc_split_args;

typedef struct {
    int64_t n_embd;
    int32_t n_hc;
    int32_t sinkhorn_iters;
    int64_t n_rows;
    int64_t mix_hc;
    uint64_t nb_mix1;
    uint64_t nb_split1;
    uint64_t nb_x0;
    uint64_t nb_x1;
    uint64_t nb_x2;
    uint64_t nb0;
    uint64_t nb1;
    float eps;
} ds4_gpu_hc_split_weighted_sum_args;

int ds4_gpu_stream_to_f32_tensor(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !src || n == 0 || n > UINT32_MAX || !ds4_gpu_tensor_is_stream_bf16(src) ||
        ds4_gpu_tensor_bytes(src) < n * 2u || ds4_gpu_tensor_bytes(dst) < n * sizeof(float)) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> p = ds4_gpu_get_pipeline("kernel_stream_bf16_to_f32");
        if (!p) return 0;
        const uint32_t n32 = (uint32_t)n;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:p];
        [enc setBuffer:ds4_gpu_tensor_buffer(src) offset:ds4_gpu_tensor_offset(src) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(dst) offset:ds4_gpu_tensor_offset(dst) atIndex:1];
        [enc setBytes:&n32 length:sizeof(n32) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "stream widening");
    }
}

int ds4_gpu_tensor_read_stream_f32(const ds4_gpu_tensor *tensor, uint64_t offset, float *data, uint64_t n) {
    if (!tensor || !data || n == 0 || n > UINT64_MAX / sizeof(float)) return 0;
    if (!ds4_gpu_tensor_is_stream_bf16(tensor))
        return ds4_gpu_tensor_read(tensor, offset * sizeof(float), data, n * sizeof(float));
    if (offset > UINT64_MAX / sizeof(uint16_t) || n > UINT64_MAX / sizeof(uint16_t)) return 0;
    uint16_t *halves = malloc((size_t)n * sizeof(halves[0]));
    if (!halves) return 0;
    const int ok = ds4_gpu_tensor_read(tensor, offset * sizeof(uint16_t), halves, n * sizeof(halves[0]));
    if (ok) {
        for (uint64_t i = 0; i < n; i++) {
            const uint32_t u = (uint32_t)halves[i] << 16;
            memcpy(&data[i], &u, sizeof(u));
        }
    }
    free(halves);
    return ok;
}

int ds4_gpu_tensor_write_stream_f32(ds4_gpu_tensor *tensor, uint64_t offset, const float *data, uint64_t n) {
    if (!tensor || !data || n == 0 || n > UINT64_MAX / sizeof(float)) return 0;
    if (!ds4_gpu_tensor_is_stream_bf16(tensor))
        return ds4_gpu_tensor_write(tensor, offset * sizeof(float), data, n * sizeof(float));
    if (offset > UINT64_MAX / sizeof(uint16_t) || n > UINT64_MAX / sizeof(uint16_t)) return 0;
    uint16_t *halves = malloc((size_t)n * sizeof(halves[0]));
    if (!halves) return 0;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &data[i], sizeof(u));
        if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) {
            halves[i] = (uint16_t)((u >> 16) | 0x0040u);
        } else {
            halves[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
    }
    const int ok = ds4_gpu_tensor_write(tensor, offset * sizeof(uint16_t), halves, n * sizeof(halves[0]));
    free(halves);
    return ok;
}

static int ds4_gpu_encode_hc_repeat_rows_sbf16(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        rows,
        NSUInteger           rows_offset,
        id<MTLBuffer>        out,
        NSUInteger           out_offset,
        uint32_t             n_tokens,
        uint32_t             n_embd,
        uint32_t             n_hc) {
    id<MTLComputePipelineState> rp = ds4_gpu_get_pipeline("kernel_hc_repeat_rows_sbf16");
    const uint64_t n = (uint64_t)n_embd * n_tokens;
    if (!cb || !rows || !out || !rp || n == 0 || n > UINT32_MAX) return 0;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:rp];
    [enc setBuffer:rows offset:rows_offset atIndex:0];
    [enc setBuffer:out offset:out_offset atIndex:1];
    [enc setBytes:&n_embd length:sizeof(n_embd) atIndex:2];
    [enc setBytes:&n_hc length:sizeof(n_hc) atIndex:3];
    [enc setBytes:&n_tokens length:sizeof(n_tokens) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

int ds4_gpu_embed_tokens_hc_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    return ds4_gpu_embed_tokens_hc_2b(out_hc, NULL, tokens, model_map, model_size, weight_offset,
                                      n_vocab, n_tokens, n_embd, n_hc, 0);
}

int ds4_gpu_embed_tokens_hc_rows_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *rows,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!rows) return 0;
    return ds4_gpu_embed_tokens_hc_2b(out_hc, rows, tokens, model_map, model_size, weight_offset,
                                      n_vocab, n_tokens, n_embd, n_hc, 0);
}

int ds4_gpu_embed_tokens_hc_bf16_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    return ds4_gpu_embed_tokens_hc_2b(out_hc, NULL, tokens, model_map, model_size, weight_offset,
                                      n_vocab, n_tokens, n_embd, n_hc, 1);
}

static int ds4_gpu_embed_tokens_hc_2b(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *rows,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc,
        int                     bf16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || !tokens || !model_map || n_vocab == 0 || n_tokens == 0 || n_embd == 0 || n_hc == 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out_hc);
        id<MTLBuffer> tokbuf = ds4_gpu_tensor_buffer(tokens);
        const int sbf = ds4_gpu_tensor_is_stream_bf16(out_hc);
        const uint64_t out_bytes = (uint64_t)n_tokens * n_embd * n_hc * (sbf ? 2u : sizeof(float));
        const uint64_t token_bytes = (uint64_t)n_tokens * sizeof(int32_t);
        if (!outbuf || !tokbuf ||
            ds4_gpu_tensor_bytes(out_hc) < out_bytes ||
            ds4_gpu_tensor_bytes(tokens) < token_bytes) {
            fprintf(stderr, "ds4: Metal graph batched embedding received undersized buffers\n");
            return 0;
        }

        const uint64_t weight_bytes = (uint64_t)n_vocab * n_embd * sizeof(uint16_t);
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal graph batched embedding range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf =
            ds4_gpu_wrap_model_range(model_map,
                                     model_size,
                                     weight_offset,
                                     weight_bytes,
                                     &inner_offset);
        if (!wbuf) return 0;

        const NSUInteger rows_bytes = (NSUInteger)n_tokens * n_embd * sizeof(float);
        if (rows && (!ds4_gpu_tensor_buffer(rows) || ds4_gpu_tensor_bytes(rows) < rows_bytes)) {
            fprintf(stderr, "ds4: Metal graph batched embedding received an undersized rows buffer\n");
            return 0;
        }
        if (!rows && !ds4_gpu_ensure_scratch_buffer(&g_embed_rows_buffer,
                                                    &g_embed_rows_bytes,
                                                    rows_bytes,
                                                    "ds4_embed_rows")) {
            return 0;
        }
        id<MTLBuffer> rowsbuf = rows ? ds4_gpu_tensor_buffer(rows) : g_embed_rows_buffer;
        const NSUInteger rows_offset = rows ? (NSUInteger)ds4_gpu_tensor_offset(rows) : 0u;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_get_rows_2b(cb,
                                          bf16 ? ds4_gpu_get_pipeline("kernel_get_rows_bf16") : g_get_rows_f16_pipeline,
                                           wbuf,
                                           (NSUInteger)inner_offset,
                                           tokbuf,
                                           ds4_gpu_tensor_offset(tokens),
                                           rowsbuf,
                                           rows_offset,
                                           n_vocab,
                                           n_tokens,
                                           n_embd) ||
            (sbf ? !ds4_gpu_encode_hc_repeat_rows_sbf16(cb, rowsbuf, rows_offset, outbuf,
                                                         ds4_gpu_tensor_offset(out_hc), n_tokens, n_embd, n_hc)
                 : !ds4_gpu_encode_repeat_hc_embedding(cb,
                                                  rowsbuf,
                                                  rows_offset,
                                                  outbuf,
                                                  ds4_gpu_tensor_offset(out_hc),
                                                  n_tokens,
                                                  n_embd,
                                                  n_hc))) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph embed tokens")) return 0;
    }

    return 1;
}

int ds4_gpu_repeat_hc_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *rows,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !rows || n_tokens == 0 || n_embd == 0 || n_hc == 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> rowsbuf = ds4_gpu_tensor_buffer(rows);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t row_bytes = (uint64_t)n_embd * sizeof(float);
        const uint64_t rows_bytes = (uint64_t)n_tokens * row_bytes;
        const int sbf = ds4_gpu_tensor_is_stream_bf16(out);
        const uint64_t out_bytes = rows_bytes * n_hc / (sbf ? 2u : 1u);
        if (!rowsbuf || !outbuf ||
            ds4_gpu_tensor_bytes(rows) < rows_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal HC row repeat received undersized buffers\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (sbf) {
            if (!ds4_gpu_encode_hc_repeat_rows_sbf16(cb, rowsbuf, ds4_gpu_tensor_offset(rows), outbuf,
                                                     ds4_gpu_tensor_offset(out), n_tokens, n_embd, n_hc)) return 0;
            if (!ds4_gpu_finish_command_buffer(cb, owned, "HC row repeat")) return 0;
            return 1;
        }
        if (!ds4_gpu_encode_repeat_hc_embedding(cb,
                                                  rowsbuf,
                                                  ds4_gpu_tensor_offset(rows),
                                                  outbuf,
                                                  ds4_gpu_tensor_offset(out),
                                                  n_tokens,
                                                  n_embd,
                                                  n_hc)) {
            return 0;
        }
        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC row repeat")) return 0;
    }

    return 1;
}

static int ds4_gpu_hc_rms_scale_project_mode(
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_rows) {
    const bool hard_shape = n_rows > 8u &&
        (in_dim == 16384u || in_dim == 20480u || in_dim == 28672u) && out_dim == 24u;
    if (!hard_shape) return 0;
    if (in_dim == 20480u && n_rows < 512u) return 0;

    if ((in_dim != 20480u && !ds4_gpu_device_name_contains("M3") &&
         (g_test_flags & DS4_GPU_TEST_HC_RMS_SCALE_PROJ) == 0u) ||
        getenv("DS4_METAL_DISABLE_HC_RMS_SCALE_PROJ") != NULL) {
        return 0;
    }
    if (g_rms_norm_scale_pipeline == nil) {
        return 0;
    }
    return 1;
}

int ds4_gpu_hc_rms_scale_project_f16_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scale_scratch,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *x,
        uint32_t                n_rows,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !scale_scratch || !model_map || !x ||
        in_dim == 0u || out_dim == 0u || n_rows == 0u ||
        n_rows > INT32_MAX) {
        return 0;
    }

    if (ds4_gpu_hc_rms_project_rows_tensor(out, x, model_map, model_size, weight_offset, 0,
                                           in_dim, out_dim, n_rows, eps)) {
        return 1;
    }
    if (ds4_gpu_tensor_is_stream_bf16(x)) {
        fprintf(stderr, "ds4: HC pre: the projection refused %u rows of a bfloat stream\n", n_rows);
        return 0;
    }
    const int mode =
        ds4_gpu_hc_rms_scale_project_mode(in_dim, out_dim, n_rows);
    if (mode < 0) return 0;
    if (mode == 0) {
        return ds4_gpu_rms_norm_plain_rows_tensor(
                   scale_scratch, x, in_dim, n_rows, eps) != 0 &&
               ds4_gpu_matmul_f16_tensor(
                   out, model_map, model_size, weight_offset,
                   in_dim, out_dim, scale_scratch, n_rows) != 0;
    }

    @autoreleasepool {
        const uint64_t x_elems = (uint64_t)in_dim * n_rows;
        const uint64_t out_elems = (uint64_t)out_dim * n_rows;
        if (x_elems > UINT64_MAX / sizeof(float) ||
            out_elems > UINT64_MAX / sizeof(float)) {
            return 0;
        }
        const uint64_t x_bytes = x_elems * sizeof(float);
        const uint64_t out_bytes = out_elems * sizeof(float);
        const uint64_t scale_bytes = (uint64_t)n_rows * sizeof(float);

        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> scalebuf = ds4_gpu_tensor_buffer(scale_scratch);
        if (!xbuf || !outbuf || !scalebuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(scale_scratch) < scale_bytes) {
            fprintf(stderr, "ds4: Metal HC RMS scale projection received undersized activation buffers\n");
            return 0;
        }

        const uint64_t weight_row_bytes = (uint64_t)in_dim * sizeof(uint16_t);
        if ((uint64_t)out_dim > UINT64_MAX / weight_row_bytes) return 0;
        const uint64_t weight_bytes = (uint64_t)out_dim * weight_row_bytes;
        if (weight_offset > model_size ||
            weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal HC RMS scale projection weight range is outside the mapped model\n");
            return 0;
        }

        const bool bc_inp = (in_dim % 32u) != 0u;
        const bool bc_out = (out_dim % 64u) != 0u ||
                            (n_rows % 32u) != 0u;
        id<MTLComputePipelineState> mm_pipeline =
            ds4_gpu_get_mul_mm_pipeline(
                "kernel_mul_mm_f16_f32_scaled", bc_inp, bc_out);
        if (!mm_pipeline) {
            return ds4_gpu_rms_norm_plain_rows_tensor(
                       scale_scratch, x, in_dim, n_rows, eps) != 0 &&
                   ds4_gpu_matmul_f16_tensor(
                       out, model_map, model_size, weight_offset,
                       in_dim, out_dim, scale_scratch, n_rows) != 0;
        }

        id<MTLComputePipelineState> scale_pipeline = ds4_gpu_hot_pipeline(
            g_rms_norm_scale_pipeline, "kernel_rms_norm_scale_f32_4");
        if (!scale_pipeline) return 0;

        uint64_t weight_inner = 0;
        id<MTLBuffer> weightbuf = ds4_gpu_wrap_model_range(
            model_map, model_size, weight_offset, weight_bytes, &weight_inner);
        if (!weightbuf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_rms_norm_args norm_args =
            ds4_gpu_make_rms_norm_args(in_dim, n_rows, eps);
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:scale_pipeline];
        [enc setBytes:&norm_args length:sizeof(norm_args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:scalebuf
                offset:ds4_gpu_tensor_offset(scale_scratch)
               atIndex:2];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(
                 ds4_gpu_rms_norm_threads(in_dim), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        ds4_gpu_mul_mm_args mm_args = ds4_gpu_make_mm_args(
            in_dim, out_dim, n_rows, weight_row_bytes);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:mm_pipeline];
        [enc setBytes:&mm_args length:sizeof(mm_args) atIndex:0];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_inner atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setBuffer:scalebuf
                offset:ds4_gpu_tensor_offset(scale_scratch)
               atIndex:4];
        [enc setThreadgroupMemoryLength:(bc_out ? 8192u : 6144u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(
                                          ((NSUInteger)n_rows + 31u) / 32u,
                                          ((NSUInteger)out_dim + 63u) / 64u,
                                          1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "HC RMS scale F16 projection")) {
            return 0;
        }
    }

    return 1;
}

static id<MTLBuffer> g_hc_project_part;

static NSUInteger g_hc_project_part_bytes;

static id<MTLBuffer> g_hc_project_sq;

static NSUInteger g_hc_project_sq_bytes;

int ds4_gpu_hc_rms_project_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        int                   weight_bf16,
        uint32_t              in_dim,
        uint32_t              out_dim,
        uint32_t              n_rows,
        float                 eps) {
    if (!ds4_gpu_hc_project_rows_enabled()) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || out_dim != 24u || n_rows < 32u || (in_dim % 64u) != 0u) return 0;
    const uint32_t blocks = (n_rows + 31u) / 32u;
    uint32_t slices = 1;
    while (blocks * slices < 480u && slices < 32u && (in_dim % (slices * 2u * 64u)) == 0u) slices *= 2u;
    @autoreleasepool {
        const int sbf = ds4_gpu_tensor_is_stream_bf16(x);
        const uint64_t x_bytes = (uint64_t)in_dim * n_rows * (sbf ? 2u : sizeof(float));
        const uint64_t out_bytes = (uint64_t)out_dim * n_rows * sizeof(float);
        const uint64_t weight_bytes = (uint64_t)out_dim * in_dim * sizeof(uint16_t);
        if (ds4_gpu_tensor_bytes(x) < x_bytes || ds4_gpu_tensor_bytes(out) < out_bytes ||
            weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            return 0;
        }
        id<MTLComputePipelineState> part = ds4_gpu_get_pipeline(
            sbf ? (weight_bf16 ? "kernel_hc_project_rows_part_bf16_sbf16" : "kernel_hc_project_rows_part_f16_sbf16")
                : (weight_bf16 ? "kernel_hc_project_rows_part_bf16" : "kernel_hc_project_rows_part_f16"));
        id<MTLComputePipelineState> finish = ds4_gpu_get_pipeline("kernel_hc_project_rows_finish");
        uint64_t weight_inner = 0;
        id<MTLBuffer> weightbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset,
                                                           weight_bytes, &weight_inner);
        if (!part || !finish || !weightbuf ||
            !ds4_gpu_ensure_scratch_buffer(&g_hc_project_part, &g_hc_project_part_bytes,
                                           (NSUInteger)((uint64_t)slices * out_bytes), "HC projection slices") ||
            !ds4_gpu_ensure_scratch_buffer(&g_hc_project_sq, &g_hc_project_sq_bytes,
                                           (NSUInteger)((uint64_t)slices * n_rows * sizeof(float)),
                                           "HC projection squares")) {
            return 0;
        }
        struct { uint32_t in_dim, n_rows, k_slice; float eps; } args = {
            in_dim, n_rows, in_dim / slices, eps,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:part];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:weightbuf offset:(NSUInteger)weight_inner atIndex:2];
        [enc setBuffer:g_hc_project_part offset:0 atIndex:3];
        [enc setBuffer:g_hc_project_sq offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:(32u * 64u + 64u * 24u) * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(blocks, slices, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:finish];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:g_hc_project_part offset:0 atIndex:1];
        [enc setBuffer:g_hc_project_sq offset:0 atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_rows * 24u + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC RMS projection rows")) return 0;
    }
    static int said;
    if (!said) {
        said = 1;
        fprintf(stderr, "ds4: HC pre projection with the norm folded in (%s fn, %u rows in %u K slices)\n",
                weight_bf16 ? "BF16" : "F16", n_rows, slices);
    }
    return 1;
}

int ds4_gpu_hc_split_sinkhorn_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *mix,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_hc == 0 || n_hc > 16) return 0;
    const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
    const uint64_t mix_bytes = mix_hc * sizeof(float);
    const uint64_t scale_bytes = 3ull * sizeof(float);

    @autoreleasepool {
        id<MTLBuffer> mixbuf = ds4_gpu_tensor_buffer(mix);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t mix_tensor_bytes = ds4_gpu_tensor_bytes(mix);
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out);
        if (!mixbuf || !outbuf ||
            mix_tensor_bytes < mix_bytes ||
            out_tensor_bytes < mix_bytes) {
            fprintf(stderr, "ds4: Metal HC split received undersized activation buffers\n");
            return 0;
        }
        if (scale_offset > model_size || scale_bytes > model_size - scale_offset ||
            base_offset > model_size || mix_bytes > model_size - base_offset) {
            fprintf(stderr, "ds4: Metal HC split parameter range is outside the mapped model\n");
            return 0;
        }

        uint64_t scale_inner = 0;
        uint64_t base_inner = 0;
        id<MTLBuffer> scalebuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset, scale_bytes, &scale_inner);
        id<MTLBuffer> basebuf = ds4_gpu_wrap_model_range(model_map, model_size, base_offset, mix_bytes, &base_inner);
        if (!scalebuf || !basebuf) return 0;

        uint64_t n_rows64 = mix_tensor_bytes / mix_bytes;
        const uint64_t out_rows64 = out_tensor_bytes / mix_bytes;
        if (out_rows64 < n_rows64) n_rows64 = out_rows64;
        if (n_rows64 == 0 || n_rows64 > UINT32_MAX) {
            fprintf(stderr, "ds4: Metal HC split row count is outside supported range\n");
            return 0;
        }

        ds4_gpu_hc_split_args args = {
            .n_hc = (int32_t)n_hc,
            .sinkhorn_iters = (int32_t)sinkhorn_iters,
            .n_rows = (int64_t)n_rows64,
            .mix_hc = (int64_t)mix_hc,
            .nb01 = mix_bytes,
            .nb1 = mix_bytes,
            .eps = eps,
        };
        const NSUInteger nth = MIN((NSUInteger)256, MAX((NSUInteger)1, (NSUInteger)n_rows64));
        const NSUInteger n_tg = ((NSUInteger)n_rows64 + nth - 1u) / nth;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_hc_split_sinkhorn_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:mixbuf offset:ds4_gpu_tensor_offset(mix) atIndex:1];
        [enc setBuffer:scalebuf offset:(NSUInteger)scale_inner atIndex:2];
        [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:3];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC split/sinkhorn")) return 0;
    }

    return 1;
}

int ds4_gpu_hc_split_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !split || !mix || !residual_hc || !model_map ||
        n_embd == 0 || n_hc == 0) {
        return 0;
    }
    if (n_hc != 4) {
        fprintf(stderr, "ds4: Metal fused HC split/sum is specialized for HC=4\n");
        return 0;
    }

    const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
    const uint64_t mix_bytes = mix_hc * sizeof(float);
    const uint64_t out_row_bytes = (uint64_t)n_embd * sizeof(float);
    const uint64_t xs = ds4_gpu_tensor_is_stream_bf16(residual_hc) ? 2u : sizeof(float);
    const uint64_t residual_row_bytes = (uint64_t)n_hc * n_embd * xs;
    const uint64_t scale_bytes = 3ull * sizeof(float);

    @autoreleasepool {
        id<MTLBuffer> mixbuf = ds4_gpu_tensor_buffer(mix);
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out);
        if (out_row_bytes == 0 || out_tensor_bytes < out_row_bytes ||
            out_tensor_bytes % out_row_bytes != 0) {
            fprintf(stderr, "ds4: Metal fused HC split/sum output size is not a whole token row\n");
            return 0;
        }

        const uint64_t n_rows64 = out_tensor_bytes / out_row_bytes;
        if (n_rows64 == 0 || n_rows64 > UINT32_MAX ||
            n_rows64 > UINT64_MAX / mix_bytes ||
            n_rows64 > UINT64_MAX / residual_row_bytes) {
            fprintf(stderr, "ds4: Metal fused HC split/sum row count is outside supported range\n");
            return 0;
        }

        const uint64_t mix_total_bytes = n_rows64 * mix_bytes;
        const uint64_t residual_total_bytes = n_rows64 * residual_row_bytes;
        if (!mixbuf || !splitbuf || !xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(mix) < mix_total_bytes ||
            ds4_gpu_tensor_bytes(split) < mix_total_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < residual_total_bytes) {
            fprintf(stderr, "ds4: Metal fused HC split/sum received undersized activation buffers\n");
            return 0;
        }

        if (scale_offset > model_size || scale_bytes > model_size - scale_offset ||
            base_offset > model_size || mix_bytes > model_size - base_offset) {
            fprintf(stderr, "ds4: Metal fused HC split/sum parameter range is outside the mapped model\n");
            return 0;
        }

        uint64_t scale_inner = 0;
        uint64_t base_inner = 0;
        id<MTLBuffer> scalebuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset, scale_bytes, &scale_inner);
        id<MTLBuffer> basebuf = ds4_gpu_wrap_model_range(model_map, model_size, base_offset, mix_bytes, &base_inner);
        if (!scalebuf || !basebuf) return 0;

        ds4_gpu_hc_split_weighted_sum_args args = {
            .n_embd = (int64_t)n_embd,
            .n_hc = (int32_t)n_hc,
            .sinkhorn_iters = (int32_t)sinkhorn_iters,
            .n_rows = (int64_t)n_rows64,
            .mix_hc = (int64_t)mix_hc,
            .nb_mix1 = mix_bytes,
            .nb_split1 = mix_bytes,
            .nb_x0 = xs,
            .nb_x1 = (uint64_t)n_embd * xs,
            .nb_x2 = residual_row_bytes,
            .nb0 = sizeof(float),
            .nb1 = out_row_bytes,
            .eps = eps,
        };

        id<MTLComputePipelineState> sws = xs == 2u ? ds4_gpu_get_pipeline("kernel_core_hc_split_weighted_sum_sbf16")
                                                   : g_hc_split_weighted_sum_pipeline;
        if (!sws) return 0;
        NSUInteger nth = sws.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > (NSUInteger)n_embd) nth = (NSUInteger)n_embd;
        if (nth == 0) nth = 1u;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:sws];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:mixbuf offset:ds4_gpu_tensor_offset(mix) atIndex:1];
        [enc setBuffer:scalebuf offset:(NSUInteger)scale_inner atIndex:2];
        [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:3];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:4];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) atIndex:5];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:6];
        [enc setThreadgroupMemoryLength:(NSUInteger)n_hc * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows64, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC split/sum fused")) return 0;
    }

    return 1;
}

int ds4_gpu_hc_split_weighted_sum_norm_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint64_t                norm_weight_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps,
    float                   norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !norm_out || !split || !mix || !residual_hc || !model_map ||
        n_hc != 4 || (n_embd & 3u) != 0) {
        return 0;
    }

    const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
    const uint64_t mix_bytes = mix_hc * sizeof(float);
    const uint64_t out_row_bytes = (uint64_t)n_embd * sizeof(float);
    const uint64_t xs = ds4_gpu_tensor_is_stream_bf16(residual_hc) ? 2u : sizeof(float);
    const uint64_t residual_row_bytes = (uint64_t)n_hc * n_embd * xs;
    const uint64_t scale_bytes = 3ull * sizeof(float);

    @autoreleasepool {
        id<MTLBuffer> mixbuf = ds4_gpu_tensor_buffer(mix);
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> normbuf = ds4_gpu_tensor_buffer(norm_out);
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out);
        if (out_row_bytes == 0 || out_tensor_bytes < out_row_bytes ||
            out_tensor_bytes % out_row_bytes != 0) {
            fprintf(stderr, "ds4: Metal fused HC split/sum/norm output size is not a whole token row\n");
            return 0;
        }

        const uint64_t n_rows64 = out_tensor_bytes / out_row_bytes;
        if (n_rows64 == 0 || n_rows64 > UINT32_MAX ||
            n_rows64 > UINT64_MAX / mix_bytes ||
            n_rows64 > UINT64_MAX / residual_row_bytes) {
            fprintf(stderr, "ds4: Metal fused HC split/sum/norm row count is outside supported range\n");
            return 0;
        }

        const uint64_t mix_total_bytes = n_rows64 * mix_bytes;
        const uint64_t residual_total_bytes = n_rows64 * residual_row_bytes;
        const uint64_t out_total_bytes = n_rows64 * out_row_bytes;
        if (!mixbuf || !splitbuf || !xbuf || !outbuf || !normbuf ||
            ds4_gpu_tensor_bytes(mix) < mix_total_bytes ||
            ds4_gpu_tensor_bytes(split) < mix_total_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < residual_total_bytes ||
            ds4_gpu_tensor_bytes(norm_out) < out_total_bytes) {
            fprintf(stderr, "ds4: Metal fused HC split/sum/norm received undersized activation buffers\n");
            return 0;
        }

        if (scale_offset > model_size || scale_bytes > model_size - scale_offset ||
            base_offset > model_size || mix_bytes > model_size - base_offset ||
            norm_weight_offset > model_size || out_row_bytes > model_size - norm_weight_offset) {
            fprintf(stderr, "ds4: Metal fused HC split/sum/norm parameter range is outside the mapped model\n");
            return 0;
        }

        uint64_t scale_inner = 0;
        uint64_t base_inner = 0;
        uint64_t norm_inner = 0;
        id<MTLBuffer> scalebuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset, scale_bytes, &scale_inner);
        id<MTLBuffer> basebuf = ds4_gpu_wrap_model_range(model_map, model_size, base_offset, mix_bytes, &base_inner);
        id<MTLBuffer> normwbuf = ds4_gpu_wrap_model_range(model_map, model_size, norm_weight_offset, out_row_bytes, &norm_inner);
        if (!scalebuf || !basebuf || !normwbuf) return 0;

        id<MTLComputePipelineState> pipeline = xs == 2u ?
            ds4_gpu_get_pipeline("kernel_core_hc_split_weighted_sum_norm4_sbf16") :
            ds4_gpu_hot_pipeline(g_hc_split_weighted_sum_norm_pipeline,
                                   "kernel_core_hc_split_weighted_sum_norm4");
        if (!pipeline) return 0;

        ds4_gpu_hc_split_weighted_sum_norm_args args = {
            .n_embd = (int64_t)n_embd,
            .n_hc = (int32_t)n_hc,
            .sinkhorn_iters = (int32_t)sinkhorn_iters,
            .n_rows = (int64_t)n_rows64,
            .mix_hc = (int64_t)mix_hc,
            .nb_mix1 = mix_bytes,
            .nb_split1 = mix_bytes,
            .nb_x0 = xs,
            .nb_x1 = (uint64_t)n_embd * xs,
            .nb_x2 = residual_row_bytes,
            .nb0 = sizeof(float),
            .nb1 = out_row_bytes,
            .nb_norm1 = out_row_bytes,
            .eps = eps,
            .norm_eps = norm_eps,
        };

        NSUInteger nth = ds4_gpu_rms_norm_threads(n_embd);
        if (nth > pipeline.maxTotalThreadsPerThreadgroup) {
            fprintf(stderr, "ds4: Metal fused HC split/sum/norm requires %lu threads but pipeline supports %lu\n",
                    (unsigned long)nth,
                    (unsigned long)pipeline.maxTotalThreadsPerThreadgroup);
            return 0;
        }

        const NSUInteger shared_bytes = ((NSUInteger)n_embd + 4u + 32u) * sizeof(float);
        const NSUInteger max_shared = [g_device maxThreadgroupMemoryLength];
        if (max_shared != 0 && shared_bytes > max_shared) {
            fprintf(stderr, "ds4: Metal fused HC split/sum/norm requires %lu bytes of threadgroup memory but device supports %lu\n",
                    (unsigned long)shared_bytes,
                    (unsigned long)max_shared);
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:mixbuf offset:ds4_gpu_tensor_offset(mix) atIndex:1];
        [enc setBuffer:scalebuf offset:(NSUInteger)scale_inner atIndex:2];
        [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:3];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:4];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) atIndex:5];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:6];
        [enc setBuffer:normwbuf offset:(NSUInteger)norm_inner atIndex:7];
        [enc setBuffer:normbuf offset:ds4_gpu_tensor_offset(norm_out) atIndex:8];
        [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows64, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC split/sum/norm fused")) return 0;
    }

    return 1;
}

int ds4_gpu_hc_expand_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_embd == 0 || n_hc == 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> blockbuf = ds4_gpu_tensor_buffer(block_out);
        id<MTLBuffer> resbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> postbuf = ds4_gpu_tensor_buffer(post);
        id<MTLBuffer> combbuf = ds4_gpu_tensor_buffer(comb);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out_hc);
        const uint64_t hc_row_bytes = (uint64_t)n_hc * n_embd * sizeof(float);
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out_hc);
        if (hc_row_bytes == 0 || out_tensor_bytes < hc_row_bytes || out_tensor_bytes % hc_row_bytes != 0) {
            fprintf(stderr, "ds4: Metal HC expand output size is not a whole HC token row\n");
            return 0;
        }

        const uint64_t n_tokens64 = out_tensor_bytes / hc_row_bytes;
        if (n_tokens64 == 0 || n_tokens64 > UINT32_MAX) {
            fprintf(stderr, "ds4: Metal HC expand token count is outside supported range\n");
            return 0;
        }

        const uint64_t block_values = (uint64_t)n_embd;
        const uint64_t hc_values = (uint64_t)n_hc * n_embd;
        const uint64_t comb_values = (uint64_t)n_hc * n_hc;
        if (hc_values == 0 ||
            hc_values > UINT64_MAX / sizeof(float) ||
            comb_values > UINT64_MAX / sizeof(float) ||
            n_tokens64 > UINT64_MAX / (block_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / (hc_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / (comb_values * sizeof(float))) {
            fprintf(stderr, "ds4: Metal HC expand activation size overflow\n");
            return 0;
        }

        const uint64_t block_bytes = n_tokens64 * block_values * sizeof(float);
        const uint64_t hc_bytes = n_tokens64 * hc_values * sizeof(float);
        const uint64_t post_bytes = n_tokens64 * (uint64_t)n_hc * sizeof(float);
        const uint64_t comb_bytes = n_tokens64 * comb_values * sizeof(float);
        if (!blockbuf || !resbuf || !postbuf || !combbuf || !outbuf ||
            ds4_gpu_tensor_bytes(block_out) < block_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < hc_bytes ||
            ds4_gpu_tensor_bytes(post) < post_bytes ||
            ds4_gpu_tensor_bytes(comb) < comb_bytes) {
            fprintf(stderr, "ds4: Metal HC expand received undersized activation buffers\n");
            return 0;
        }

        ds4_gpu_hc_expand_args args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = (int64_t)n_tokens64,
            .nb_block0 = sizeof(float),
            .nb_block1 = (uint64_t)n_embd * sizeof(float),
            .nb_add0 = sizeof(float),
            .nb_add1 = (uint64_t)n_embd * sizeof(float),
            .nb_res0 = sizeof(float),
            .nb_res1 = (uint64_t)n_embd * sizeof(float),
            .nb_res2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .nb_post0 = sizeof(float),
            .nb_post1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = (uint64_t)n_hc * n_hc * sizeof(float),
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)n_embd * sizeof(float),
            .nb2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .has_add = 0,
        };
        id<MTLComputePipelineState> expand_pipeline = g_hc_expand_pipeline;
        uint64_t n_elem = (uint64_t)n_embd * n_hc * n_tokens64;
        if (n_hc == 4) {
            expand_pipeline = ds4_gpu_hot_pipeline(g_core_hc_expand4_pipeline,
                                                      "kernel_core_hc_expand4");
            n_elem = (uint64_t)n_embd * n_tokens64;
        }
        if (!expand_pipeline) return 0;
        const bool vec4 = n_hc == 4u && n_tokens64 >= 16u && (n_embd & 3u) == 0u &&
            ((ds4_gpu_tensor_offset(block_out) | ds4_gpu_tensor_offset(residual_hc) |
              ds4_gpu_tensor_offset(out_hc)) & 15u) == 0u;
        if (vec4) args.has_add |= 2;
        const NSUInteger nth = vec4 ? 256u : MIN((NSUInteger)256, MAX((NSUInteger)1, (NSUInteger)n_elem));
        const MTLSize grid = vec4
            ? MTLSizeMake(((NSUInteger)(n_embd >> 2) + 255u) / 256u, (NSUInteger)n_tokens64, 1)
            : MTLSizeMake(((NSUInteger)n_elem + nth - 1u) / nth, 1, 1);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:expand_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:blockbuf offset:ds4_gpu_tensor_offset(block_out) atIndex:1];
        [enc setBuffer:resbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:2];
        [enc setBuffer:postbuf offset:ds4_gpu_tensor_offset(post) atIndex:3];
        [enc setBuffer:combbuf offset:ds4_gpu_tensor_offset(comb) atIndex:4];
        [enc setBuffer:blockbuf offset:ds4_gpu_tensor_offset(block_out) atIndex:5];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out_hc) atIndex:6];
        [enc dispatchThreadgroups:grid
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC expand")) return 0;
    }

    return 1;
}

int ds4_gpu_hc_expand_add_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_embd == 0 || n_hc != 4) return 0;

    @autoreleasepool {
        id<MTLBuffer> blockbuf = ds4_gpu_tensor_buffer(block_out);
        id<MTLBuffer> addbuf = ds4_gpu_tensor_buffer(block_add);
        id<MTLBuffer> resbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> postbuf = ds4_gpu_tensor_buffer(post);
        id<MTLBuffer> combbuf = ds4_gpu_tensor_buffer(comb);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out_hc);
        const uint64_t hc_row_bytes = (uint64_t)n_hc * n_embd * sizeof(float);
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out_hc);
        if (hc_row_bytes == 0 || out_tensor_bytes < hc_row_bytes || out_tensor_bytes % hc_row_bytes != 0) {
            fprintf(stderr, "ds4: Metal HC expand output size is not a whole HC token row\n");
            return 0;
        }

        const uint64_t n_tokens64 = out_tensor_bytes / hc_row_bytes;
        if (n_tokens64 == 0 || n_tokens64 > UINT32_MAX) {
            fprintf(stderr, "ds4: Metal HC expand token count is outside supported range\n");
            return 0;
        }

        const uint64_t block_values = (uint64_t)n_embd;
        const uint64_t hc_values = (uint64_t)n_hc * n_embd;
        const uint64_t comb_values = (uint64_t)n_hc * n_hc;
        if (hc_values == 0 ||
            hc_values > UINT64_MAX / sizeof(float) ||
            comb_values > UINT64_MAX / sizeof(float) ||
            n_tokens64 > UINT64_MAX / (block_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / (hc_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / (comb_values * sizeof(float))) {
            fprintf(stderr, "ds4: Metal HC expand activation size overflow\n");
            return 0;
        }

        const uint64_t block_bytes = n_tokens64 * block_values * sizeof(float);
        const uint64_t hc_bytes = n_tokens64 * hc_values * sizeof(float);
        const uint64_t post_bytes = n_tokens64 * (uint64_t)n_hc * sizeof(float);
        const uint64_t comb_bytes = n_tokens64 * comb_values * sizeof(float);
        if (!blockbuf || !addbuf || !resbuf || !postbuf || !combbuf || !outbuf ||
            ds4_gpu_tensor_bytes(block_out) < block_bytes ||
            ds4_gpu_tensor_bytes(block_add) < block_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < hc_bytes ||
            ds4_gpu_tensor_bytes(post) < post_bytes ||
            ds4_gpu_tensor_bytes(comb) < comb_bytes) {
            fprintf(stderr, "ds4: Metal HC expand received undersized activation buffers\n");
            return 0;
        }

        ds4_gpu_hc_expand_args args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = (int64_t)n_tokens64,
            .nb_block0 = sizeof(float),
            .nb_block1 = (uint64_t)n_embd * sizeof(float),
            .nb_add0 = sizeof(float),
            .nb_add1 = (uint64_t)n_embd * sizeof(float),
            .nb_res0 = sizeof(float),
            .nb_res1 = (uint64_t)n_embd * sizeof(float),
            .nb_res2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .nb_post0 = sizeof(float),
            .nb_post1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = (uint64_t)n_hc * n_hc * sizeof(float),
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)n_embd * sizeof(float),
            .nb2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .has_add = 1,
        };
        id<MTLComputePipelineState> expand_pipeline = g_hc_expand_pipeline;
        uint64_t n_elem = (uint64_t)n_embd * n_hc * n_tokens64;
        if (n_hc == 4) {
            expand_pipeline = ds4_gpu_hot_pipeline(g_core_hc_expand4_pipeline,
                                                      "kernel_core_hc_expand4");
            n_elem = (uint64_t)n_embd * n_tokens64;
        }
        if (!expand_pipeline) return 0;
        const bool vec4 = n_hc == 4u && n_tokens64 >= 16u && (n_embd & 3u) == 0u &&
            ((ds4_gpu_tensor_offset(block_out) | ds4_gpu_tensor_offset(block_add) |
              ds4_gpu_tensor_offset(residual_hc) | ds4_gpu_tensor_offset(out_hc)) & 15u) == 0u;
        if (vec4) args.has_add |= 2;
        const NSUInteger nth = vec4 ? 256u : MIN((NSUInteger)256, MAX((NSUInteger)1, (NSUInteger)n_elem));
        const MTLSize grid = vec4
            ? MTLSizeMake(((NSUInteger)(n_embd >> 2) + 255u) / 256u, (NSUInteger)n_tokens64, 1)
            : MTLSizeMake(((NSUInteger)n_elem + nth - 1u) / nth, 1, 1);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:expand_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:blockbuf offset:ds4_gpu_tensor_offset(block_out) atIndex:1];
        [enc setBuffer:resbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:2];
        [enc setBuffer:postbuf offset:ds4_gpu_tensor_offset(post) atIndex:3];
        [enc setBuffer:combbuf offset:ds4_gpu_tensor_offset(comb) atIndex:4];
        [enc setBuffer:addbuf offset:ds4_gpu_tensor_offset(block_add) atIndex:5];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out_hc) atIndex:6];
        [enc dispatchThreadgroups:grid
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC expand add")) return 0;
    }

    return 1;
}

int ds4_gpu_hc_expand_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) {
        fprintf(stderr, "ds4: Metal HC expand split could not initialize the backend\n");
        return 0;
    }
    if (!out_hc || !block_out || !residual_hc || !split || n_embd == 0 || n_hc == 0) {
        fprintf(stderr, "ds4: Metal HC expand split received invalid arguments\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> blockbuf = ds4_gpu_tensor_buffer(block_out);
        id<MTLBuffer> resbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out_hc);
        const uint64_t ss = ds4_gpu_tensor_is_stream_bf16(out_hc) ? 2u : sizeof(float);
        if ((ss == 2u) != (ds4_gpu_tensor_is_stream_bf16(residual_hc) != 0)) {
            fprintf(stderr, "ds4: Metal HC expand split: the stream in is %s and the stream out %s\n",
                    ss == 2u ? "float" : "bfloat", ss == 2u ? "bfloat" : "float");
            return 0;
        }
        if (ss == 2u && n_hc != 4) {
            fprintf(stderr, "ds4: Metal HC expand split: a bfloat stream needs 4 copies, not %u\n", n_hc);
            return 0;
        }
        const uint64_t hc_row_bytes = (uint64_t)n_hc * n_embd * ss;
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out_hc);
        if (hc_row_bytes == 0 || out_tensor_bytes < hc_row_bytes || out_tensor_bytes % hc_row_bytes != 0) {
            fprintf(stderr, "ds4: Metal HC expand split output size is not a whole HC token row\n");
            return 0;
        }

        const uint64_t n_tokens64 = out_tensor_bytes / hc_row_bytes;
        if (n_tokens64 == 0 || n_tokens64 > UINT32_MAX) {
            fprintf(stderr, "ds4: Metal HC expand split token count is outside supported range\n");
            return 0;
        }

        const uint64_t block_values = (uint64_t)n_embd;
        const uint64_t hc_values = (uint64_t)n_hc * n_embd;
        const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
        if (hc_values == 0 ||
            hc_values > UINT64_MAX / sizeof(float) ||
            mix_hc > UINT64_MAX / sizeof(float) ||
            n_tokens64 > UINT64_MAX / (block_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / (hc_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / (mix_hc * sizeof(float))) {
            fprintf(stderr, "ds4: Metal HC expand split activation size overflow\n");
            return 0;
        }

        const uint64_t block_bytes = n_tokens64 * block_values * sizeof(float);
        const uint64_t hc_bytes = n_tokens64 * hc_values * ss;
        const uint64_t split_bytes = n_tokens64 * mix_hc * sizeof(float);
        if (!blockbuf || !resbuf || !splitbuf || !outbuf ||
            ds4_gpu_tensor_bytes(block_out) < block_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < hc_bytes ||
            ds4_gpu_tensor_bytes(split) < split_bytes) {
            fprintf(stderr, "ds4: Metal HC expand split received undersized activation buffers\n");
            return 0;
        }

        ds4_gpu_hc_expand_args args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = (int64_t)n_tokens64,
            .nb_block0 = sizeof(float),
            .nb_block1 = (uint64_t)n_embd * sizeof(float),
            .nb_add0 = sizeof(float),
            .nb_add1 = (uint64_t)n_embd * sizeof(float),
            .nb_res0 = ss,
            .nb_res1 = (uint64_t)n_embd * ss,
            .nb_res2 = (uint64_t)n_hc * n_embd * ss,
            .nb_post0 = sizeof(float),
            .nb_post1 = mix_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = mix_hc * sizeof(float),
            .nb0 = ss,
            .nb1 = (uint64_t)n_embd * ss,
            .nb2 = (uint64_t)n_hc * n_embd * ss,
            .has_add = 0,
        };
        id<MTLComputePipelineState> expand_pipeline = g_hc_expand_pipeline;
        uint64_t n_elem = (uint64_t)n_embd * n_hc * n_tokens64;
        if (n_hc == 4) {
            expand_pipeline = ss == 2u ? ds4_gpu_get_pipeline("kernel_core_hc_expand4_sbf16")
                                       : ds4_gpu_hot_pipeline(g_core_hc_expand4_pipeline,
                                                              "kernel_core_hc_expand4");
            n_elem = (uint64_t)n_embd * n_tokens64;
        }
        if (!expand_pipeline) {
            fprintf(stderr, "ds4: Metal HC expand split pipeline is unavailable\n");
            return 0;
        }
        const uint64_t ralign = ss == 2u ? 7u : 15u;
        const bool vec4 = n_hc == 4u && n_tokens64 >= 16u && (n_embd & 3u) == 0u &&
            (ds4_gpu_tensor_offset(block_out) & 15u) == 0u &&
            ((ds4_gpu_tensor_offset(residual_hc) | ds4_gpu_tensor_offset(out_hc)) & ralign) == 0u;
        if (vec4) args.has_add |= 2;
        const NSUInteger nth = vec4 ? 256u : MIN((NSUInteger)256, MAX((NSUInteger)1, (NSUInteger)n_elem));
        const MTLSize grid = vec4
            ? MTLSizeMake(((NSUInteger)(n_embd >> 2) + 255u) / 256u, (NSUInteger)n_tokens64, 1)
            : MTLSizeMake(((NSUInteger)n_elem + nth - 1u) / nth, 1, 1);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) {
            fprintf(stderr, "ds4: Metal HC expand split could not obtain a command buffer\n");
            return 0;
        }

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (n_hc == 4 && ss != 2u)
            expand_pipeline = ds4_gpu_store_bf16_pipeline(expand_pipeline, "kernel_core_hc_expand4_rbf16");
        [enc setComputePipelineState:expand_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:blockbuf offset:ds4_gpu_tensor_offset(block_out) atIndex:1];
        [enc setBuffer:resbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:2];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) + (NSUInteger)n_hc * sizeof(float) atIndex:3];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) + (NSUInteger)(2u * n_hc) * sizeof(float) atIndex:4];
        [enc setBuffer:blockbuf offset:ds4_gpu_tensor_offset(block_out) atIndex:5];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out_hc) atIndex:6];
        [enc dispatchThreadgroups:grid
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC expand split")) return 0;
    }

    return 1;
}

int ds4_gpu_hc_expand_add_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || !block_out || !block_add || !residual_hc || !split || n_embd == 0 || n_hc == 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> blockbuf = ds4_gpu_tensor_buffer(block_out);
        id<MTLBuffer> addbuf = ds4_gpu_tensor_buffer(block_add);
        id<MTLBuffer> resbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out_hc);
        if (ds4_gpu_tensor_is_stream_bf16(out_hc) || ds4_gpu_tensor_is_stream_bf16(residual_hc)) {
            fprintf(stderr, "ds4: Metal HC expand add split takes float streams only\n");
            return 0;
        }
        const uint64_t hc_row_bytes = (uint64_t)n_hc * n_embd * sizeof(float);
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out_hc);
        if (hc_row_bytes == 0 || out_tensor_bytes < hc_row_bytes || out_tensor_bytes % hc_row_bytes != 0) {
            fprintf(stderr, "ds4: Metal HC expand add split output size is not a whole HC token row\n");
            return 0;
        }

        const uint64_t n_tokens64 = out_tensor_bytes / hc_row_bytes;
        if (n_tokens64 == 0 || n_tokens64 > UINT32_MAX) {
            fprintf(stderr, "ds4: Metal HC expand add split token count is outside supported range\n");
            return 0;
        }

        const uint64_t block_values = (uint64_t)n_embd;
        const uint64_t hc_values = (uint64_t)n_hc * n_embd;
        const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
        if (hc_values == 0 ||
            hc_values > UINT64_MAX / sizeof(float) ||
            mix_hc > UINT64_MAX / sizeof(float) ||
            n_tokens64 > UINT64_MAX / (block_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / (hc_values * sizeof(float)) ||
            n_tokens64 > UINT64_MAX / (mix_hc * sizeof(float))) {
            fprintf(stderr, "ds4: Metal HC expand add split activation size overflow\n");
            return 0;
        }

        const uint64_t block_bytes = n_tokens64 * block_values * sizeof(float);
        const uint64_t hc_bytes = n_tokens64 * hc_values * sizeof(float);
        const uint64_t split_bytes = n_tokens64 * mix_hc * sizeof(float);
        if (!blockbuf || !addbuf || !resbuf || !splitbuf || !outbuf ||
            ds4_gpu_tensor_bytes(block_out) < block_bytes ||
            ds4_gpu_tensor_bytes(block_add) < block_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < hc_bytes ||
            ds4_gpu_tensor_bytes(split) < split_bytes) {
            fprintf(stderr, "ds4: Metal HC expand add split received undersized activation buffers\n");
            return 0;
        }

        ds4_gpu_hc_expand_args args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = (int64_t)n_tokens64,
            .nb_block0 = sizeof(float),
            .nb_block1 = (uint64_t)n_embd * sizeof(float),
            .nb_add0 = sizeof(float),
            .nb_add1 = (uint64_t)n_embd * sizeof(float),
            .nb_res0 = sizeof(float),
            .nb_res1 = (uint64_t)n_embd * sizeof(float),
            .nb_res2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .nb_post0 = sizeof(float),
            .nb_post1 = mix_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = mix_hc * sizeof(float),
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)n_embd * sizeof(float),
            .nb2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .has_add = 1,
        };
        id<MTLComputePipelineState> expand_pipeline = g_hc_expand_pipeline;
        uint64_t n_elem = (uint64_t)n_embd * n_hc * n_tokens64;
        if (n_hc == 4) {
            expand_pipeline = ds4_gpu_hot_pipeline(g_core_hc_expand4_pipeline,
                                                      "kernel_core_hc_expand4");
            n_elem = (uint64_t)n_embd * n_tokens64;
        }
        if (!expand_pipeline) return 0;
        const bool vec4 = n_hc == 4u && n_tokens64 >= 16u && (n_embd & 3u) == 0u &&
            ((ds4_gpu_tensor_offset(block_out) | ds4_gpu_tensor_offset(block_add) |
              ds4_gpu_tensor_offset(residual_hc) | ds4_gpu_tensor_offset(out_hc)) & 15u) == 0u;
        if (vec4) args.has_add |= 2;
        const NSUInteger nth = vec4 ? 256u : MIN((NSUInteger)256, MAX((NSUInteger)1, (NSUInteger)n_elem));
        const MTLSize grid = vec4
            ? MTLSizeMake(((NSUInteger)(n_embd >> 2) + 255u) / 256u, (NSUInteger)n_tokens64, 1)
            : MTLSizeMake(((NSUInteger)n_elem + nth - 1u) / nth, 1, 1);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (n_hc == 4) expand_pipeline = ds4_gpu_store_bf16_pipeline(expand_pipeline, "kernel_core_hc_expand4_rbf16");
        [enc setComputePipelineState:expand_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:blockbuf offset:ds4_gpu_tensor_offset(block_out) atIndex:1];
        [enc setBuffer:resbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:2];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) + (NSUInteger)n_hc * sizeof(float) atIndex:3];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) + (NSUInteger)(2u * n_hc) * sizeof(float) atIndex:4];
        [enc setBuffer:addbuf offset:ds4_gpu_tensor_offset(block_add) atIndex:5];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out_hc) atIndex:6];
        [enc dispatchThreadgroups:grid
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC expand add split")) return 0;
    }

    return 1;
}

static int ds4_gpu_shared_down_hc_expand_q8_0_impl(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_rows,
        int                     rbf16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (rbf16) residual_hc = split = routed_out;
    if (!out_hc || !shared_out || !model_map || !shared_mid || !routed_out ||
        !residual_hc || !split || n_embd == 0 || n_hc == 0 ||
        n_hc != 4 || out_dim != n_embd || (in_dim & 31u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_rows == 0 || (n_rows > 1u && rbf16)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(shared_mid);
        id<MTLBuffer> sharedbuf = ds4_gpu_tensor_buffer(shared_out);
        id<MTLBuffer> routedbuf = ds4_gpu_tensor_buffer(routed_out);
        id<MTLBuffer> resbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out_hc);

        const uint64_t row_bytes = (in_dim / 32u) * 34u;
        const uint64_t weight_bytes = out_dim * row_bytes;
        const uint64_t shared_mid_bytes = (uint64_t)n_rows * in_dim * sizeof(float);
        const uint64_t embd_bytes = (uint64_t)n_rows * out_dim * sizeof(float);
        const uint64_t hc_bytes = rbf16 ? embd_bytes : (uint64_t)n_rows * n_hc * n_embd * sizeof(float);
        const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
        const uint64_t split_bytes = rbf16 ? embd_bytes : (uint64_t)n_rows * mix_hc * sizeof(float);

        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal shared-down HC fusion weight range is outside the mapped model\n");
            return 0;
        }
        if (!midbuf || !sharedbuf || !routedbuf || !resbuf || !splitbuf || !outbuf ||
            ds4_gpu_tensor_bytes(shared_mid) < shared_mid_bytes ||
            ds4_gpu_tensor_bytes(shared_out) < embd_bytes ||
            ds4_gpu_tensor_bytes(routed_out) < embd_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < hc_bytes ||
            ds4_gpu_tensor_bytes(split) < split_bytes ||
            ds4_gpu_tensor_bytes(out_hc) < hc_bytes) {
            fprintf(stderr, "ds4: Metal shared-down HC fusion received undersized buffers\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                        weight_offset, weight_bytes,
                                                        &inner_offset);
        if (!wbuf) return 0;

        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_args.nr0 = mv_dispatch.nr0;

        ds4_gpu_hc_expand_args hc_args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = 1,
            .nb_block0 = sizeof(float),
            .nb_block1 = (uint64_t)n_embd * sizeof(float),
            .nb_add0 = sizeof(float),
            .nb_add1 = (uint64_t)n_embd * sizeof(float),
            .nb_res0 = sizeof(float),
            .nb_res1 = (uint64_t)n_embd * sizeof(float),
            .nb_res2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .nb_post0 = sizeof(float),
            .nb_post1 = mix_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = mix_hc * sizeof(float),
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)n_embd * sizeof(float),
            .nb2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .has_add = 1,
        };

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline(n_rows > 1u ? "kernel_core_shared_down_hc_expand4_q8_0_rows" :
                                        rbf16 ? "kernel_core_shared_down_add_q8_0_rbf16"
                                              : "kernel_core_shared_down_hc_expand4_q8_0",
                                        mv_dispatch.nsg);
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBytes:&hc_args length:sizeof(hc_args) atIndex:1];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:2];
        [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(shared_mid) atIndex:3];
        [enc setBuffer:sharedbuf offset:ds4_gpu_tensor_offset(shared_out) atIndex:4];
        [enc setBuffer:routedbuf offset:ds4_gpu_tensor_offset(routed_out) atIndex:5];
        [enc setBuffer:resbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:6];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) + (rbf16 ? 0u : (NSUInteger)n_hc * sizeof(float)) atIndex:7];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) + (rbf16 ? 0u : (NSUInteger)(2u * n_hc) * sizeof(float)) atIndex:8];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out_hc) atIndex:9];
        [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        const NSUInteger groups = ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                  (NSUInteger)mv_dispatch.nr0;
        [enc dispatchThreadgroups:n_rows > 1u ? MTLSizeMake((NSUInteger)n_rows, groups, 1) : MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "shared-down HC expand fused")) return 0;
    }

    return 1;
}

int ds4_gpu_shared_down_hc_expand_q8_0_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc) {
    return ds4_gpu_shared_down_hc_expand_q8_0_impl(out_hc, shared_out, model_map, model_size,
        weight_offset, in_dim, out_dim, shared_mid, routed_out, residual_hc, split, n_embd, n_hc, 1, 0);
}

int ds4_gpu_shared_down_hc_expand_decode_rows_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              n_rows) {
    return ds4_gpu_shared_down_hc_expand_q8_0_impl(out_hc, shared_out, model_map, model_size,
        weight_offset, in_dim, out_dim, shared_mid, routed_out, residual_hc, split, n_embd, n_hc, n_rows, 0);
}

int ds4_gpu_shared_down_add_q8_0_rbf16_tensor(
        ds4_gpu_tensor       *block_out,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out) {
    return ds4_gpu_shared_down_hc_expand_q8_0_impl(block_out, shared_out, model_map, model_size,
        weight_offset, in_dim, out_dim, shared_mid, routed_out, NULL, NULL, (uint32_t)out_dim, 4u, 1, 1);
}

static id<MTLComputePipelineState> g_core_hc_expand_producer_pre_norm_pipeline;

static NSMutableDictionary<NSString *, id<MTLBuffer>> *g_core_hc_barrier_cache;

static NSMutableDictionary<NSString *, NSNumber *> *g_core_hc_barrier_gen;

typedef struct {
    float post_scale;
    float eps;
} ds4_gpu_output_hc_weights4_args;

typedef struct {
    int32_t n;
    int32_t out_dim;
    float   eps;
} ds4_gpu_hc_norm_mix_args;

int ds4_gpu_hc_rms_norm_mix_f16_available(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    static int cached = -1;
    if (cached < 0) {
        cached = ds4_gpu_get_pipeline("kernel_core_hc_rms_norm_mix_f16") != nil;
    }
    return cached;
}

int ds4_gpu_hc_rms_norm_mix_f16_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n,
        uint32_t              out_dim,
        float                 eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || n != 16384u || out_dim != 24u) return 0;

    @autoreleasepool {
        const uint64_t row_bytes = (uint64_t)n * sizeof(uint16_t);
        const uint64_t weight_bytes = row_bytes * out_dim;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal fused HC norm/mix weight range is outside the mapped model\n");
            return 0;
        }

        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)n * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < (uint64_t)out_dim * sizeof(float)) {
            fprintf(stderr, "ds4: Metal fused HC norm/mix received undersized activation buffers\n");
            return 0;
        }

        uint64_t weight_inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                      weight_offset, weight_bytes,
                                                      &weight_inner);
        if (!wbuf) return 0;

        const bool use_cluster2 =
            ds4_gpu_device_is_m5_apple_silicon() &&
            getenv("DS4_METAL_DISABLE_M5_HC_NORM_MIX_CLUSTER2") == NULL;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            use_cluster2 ? "kernel_core_hc_rms_norm_mix_f16_cluster2" :
                           "kernel_core_hc_rms_norm_mix_f16");
        if (!pipeline ||
            (use_cluster2 && pipeline.maxTotalThreadsPerThreadgroup < 512u)) {
            return 0;
        }
        const NSUInteger shared_floats =
            use_cluster2 ? 32u + 32u * 2u * 2u : 32u + 32u * 2u;

        ds4_gpu_hc_norm_mix_args args = {
            .n = (int32_t)n,
            .out_dim = (int32_t)out_dim,
            .eps = eps,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:wbuf offset:(NSUInteger)weight_inner atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:shared_floats * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:
             MTLSizeMake(use_cluster2 ? (out_dim + 3u) / 4u :
                                        (out_dim + 1u) / 2u,
                         1, 1)
             threadsPerThreadgroup:
             MTLSizeMake(32, use_cluster2 ? 16 : 8, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "fused HC norm/mix")) return 0;
    }

    return 1;
}

static id<MTLBuffer> ds4_gpu_hc_seam_completion(id<MTLBuffer> mixbuf, NSUInteger mix_offset);

typedef struct {
    id<MTLBuffer> residual, mix_weight, mix, scale, base, split, completion;
    NSUInteger residual_off, mix_weight_off, mix_off, scale_off, base_off, split_off;
    ds4_gpu_hc_norm_mix_args mix_args;
    ds4_gpu_hc_split_weighted_sum_norm_args split_args;
} ds4_gpu_seam_mix_bound;

static bool ds4_gpu_seam_mix_prepare(const ds4_gpu_seam_mix *s, const void *model_map, uint64_t model_size,
                                     ds4_gpu_seam_mix_bound *b) {
    if (!s || !s->mix || !s->split || !s->residual_hc || !model_map || s->n_hc != 4u) return false;
    const uint32_t n = s->n_embd * s->n_hc;
    const uint32_t mix_dim = 2u * s->n_hc + s->n_hc * s->n_hc;
    if (n < 4096u || (n % 32u) != 0 || (s->n_embd % 4u) != 0) return false;
    const uint64_t mix_weight_bytes = (uint64_t)n * mix_dim * sizeof(uint16_t);
    const uint64_t mix_bytes = (uint64_t)mix_dim * sizeof(float);
    const uint64_t scale_bytes = 3u * sizeof(float);
    if (s->mix_weight_offset > model_size || mix_weight_bytes > model_size - s->mix_weight_offset ||
        s->scale_offset > model_size || scale_bytes > model_size - s->scale_offset ||
        s->base_offset > model_size || mix_bytes > model_size - s->base_offset) {
        fprintf(stderr, "ds4: Metal seam mix in another dispatch: a range is outside the mapped model\n");
        return false;
    }
    b->residual = ds4_gpu_tensor_buffer(s->residual_hc);
    b->mix = ds4_gpu_tensor_buffer(s->mix);
    b->split = ds4_gpu_tensor_buffer(s->split);
    if (!b->residual || !b->mix || !b->split ||
        ds4_gpu_tensor_bytes(s->residual_hc) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(s->mix) < mix_bytes || ds4_gpu_tensor_bytes(s->split) < mix_bytes) {
        fprintf(stderr, "ds4: Metal seam mix in another dispatch received undersized buffers\n");
        return false;
    }
    uint64_t mw_inner = 0, scale_inner = 0, base_inner = 0;
    b->mix_weight = ds4_gpu_wrap_model_range(model_map, model_size, s->mix_weight_offset, mix_weight_bytes, &mw_inner);
    b->scale = ds4_gpu_wrap_model_range(model_map, model_size, s->scale_offset, scale_bytes, &scale_inner);
    b->base = ds4_gpu_wrap_model_range(model_map, model_size, s->base_offset, mix_bytes, &base_inner);
    if (!b->mix_weight || !b->scale || !b->base || !g_core_completion_cache) return false;
    b->residual_off = ds4_gpu_tensor_offset(s->residual_hc);
    b->mix_off = ds4_gpu_tensor_offset(s->mix);
    b->split_off = ds4_gpu_tensor_offset(s->split);
    b->mix_weight_off = (NSUInteger)mw_inner;
    b->scale_off = (NSUInteger)scale_inner;
    b->base_off = (NSUInteger)base_inner;
    b->completion = ds4_gpu_hc_seam_completion(b->mix, b->mix_off);
    if (!b->completion) return false;
    [g_transient_buffers addObject:b->completion];
    b->mix_args = (ds4_gpu_hc_norm_mix_args) {
        .n = (int32_t)n,
        .out_dim = (int32_t)mix_dim,
        .eps = s->eps,
    };
    b->split_args = (ds4_gpu_hc_split_weighted_sum_norm_args) {
        .n_embd = (int64_t)s->n_embd,
        .n_hc = (int32_t)s->n_hc,
        .sinkhorn_iters = (int32_t)s->sinkhorn_iters,
        .n_rows = 1,
        .mix_hc = (int64_t)mix_dim,
        .nb_mix1 = mix_bytes,
        .nb_split1 = mix_bytes,
        .nb_x0 = sizeof(float),
        .nb_x1 = (uint64_t)s->n_embd * sizeof(float),
        .nb_x2 = (uint64_t)n * sizeof(float),
        .nb0 = sizeof(float),
        .nb1 = (uint64_t)s->n_embd * sizeof(float),
        .nb_norm1 = (uint64_t)s->n_embd * sizeof(float),
        .eps = s->hc_eps,
        .norm_eps = s->eps,
    };
    return true;
}

#define DS4_GPU_SEAM_MIX_SHARED ((NSUInteger)(32u + 4u * 32u) * sizeof(float))

static void ds4_gpu_seam_mix_set(id<MTLComputeCommandEncoder> enc, const ds4_gpu_seam_mix_bound *b,
                                 NSUInteger first) {
    [enc setBytes:&b->mix_args length:sizeof(b->mix_args) atIndex:first];
    [enc setBytes:&b->split_args length:sizeof(b->split_args) atIndex:first + 1u];
    [enc setBuffer:b->residual offset:b->residual_off atIndex:first + 2u];
    [enc setBuffer:b->mix_weight offset:b->mix_weight_off atIndex:first + 3u];
    [enc setBuffer:b->mix offset:b->mix_off atIndex:first + 4u];
    [enc setBuffer:b->scale offset:b->scale_off atIndex:first + 5u];
    [enc setBuffer:b->base offset:b->base_off atIndex:first + 6u];
    [enc setBuffer:b->split offset:b->split_off atIndex:first + 7u];
    [enc setBuffer:b->completion offset:0 atIndex:first + 8u];
}

static id<MTLBuffer> ds4_gpu_hc_seam_completion(id<MTLBuffer> mixbuf, NSUInteger mix_offset) {
    if (g_core_hc_producer_last_mix_buffer == mixbuf &&
        g_core_hc_producer_last_mix_offset == mix_offset) {
        return g_core_hc_producer_last_completion;
    }
    NSString *completion_key = [NSString stringWithFormat:@"%p:%llu",
        (void *)mixbuf, (unsigned long long)mix_offset];
    id<MTLBuffer> completion = [g_core_completion_cache
        objectForKey:completion_key];
    if (!completion) {
        completion = [g_device newBufferWithLength:sizeof(uint32_t)
            options:MTLResourceStorageModeShared];
        if (!completion) return nil;
        *((uint32_t *)[completion contents]) = 0u;
        [g_core_completion_cache
            setObject:completion forKey:completion_key];
    }
    g_core_hc_producer_last_mix_buffer = mixbuf;
    g_core_hc_producer_last_mix_offset = mix_offset;
    g_core_hc_producer_last_completion = completion;
    return completion;
}

static int ds4_gpu_hc_rms_norm_mix_split_norm_f16_impl(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *pre_prev,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n,
        uint32_t              mix_dim,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps,
        int                   part,
        uint32_t              rows,
        uint32_t              pre_stride,
        bool                  w32) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (w32 && (!pre_prev || part != 0)) return 0;
    if (!mix || !out || !norm_out || !split || !residual_hc || !model_map ||
        mix_dim != 24u || n_hc != 4u || n != n_embd * n_hc || (part != 0 && !pre_prev) || rows == 0u ||
        (rows > 1u && (part != 0 || !pre_prev || pre_stride < n_hc || rows > 64u))) {
        return 0;
    }
    if (pre_prev ? (n < 4096u || (n % 32u) != 0 || (n_embd % 4u) != 0 ||
                    ds4_gpu_tensor_bytes(pre_prev) < (uint64_t)n_hc * sizeof(float))
                 : (n != 16384u || n_embd != 4096u)) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t mix_weight_bytes =
            (uint64_t)n * (uint64_t)mix_dim * (w32 ? sizeof(float) : sizeof(uint16_t));
        const uint64_t mix_bytes = (uint64_t)mix_dim * sizeof(float);
        const uint64_t residual_bytes = (uint64_t)n * sizeof(float);
        const uint64_t out_bytes = (uint64_t)n_embd * sizeof(float);
        const uint64_t scale_bytes = 3u * sizeof(float);
        if (mix_weight_offset > model_size ||
            mix_weight_bytes > model_size - mix_weight_offset ||
            scale_offset > model_size || scale_bytes > model_size - scale_offset ||
            base_offset > model_size || mix_bytes > model_size - base_offset ||
            norm_weight_offset > model_size ||
            out_bytes > model_size - norm_weight_offset) {
            fprintf(stderr,
                    "ds4: Metal compound HC producer parameter range is outside the mapped model\n");
            return 0;
        }

        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> mixbuf = ds4_gpu_tensor_buffer(mix);
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> normbuf = ds4_gpu_tensor_buffer(norm_out);
        if (!xbuf || !mixbuf || !splitbuf || !outbuf || !normbuf ||
            ds4_gpu_tensor_bytes(residual_hc) < (uint64_t)rows * residual_bytes ||
            ds4_gpu_tensor_bytes(mix) < (uint64_t)rows * mix_bytes ||
            ds4_gpu_tensor_bytes(split) < (uint64_t)rows * mix_bytes ||
            ds4_gpu_tensor_bytes(out) < (uint64_t)rows * out_bytes ||
            ds4_gpu_tensor_bytes(norm_out) < (uint64_t)rows * out_bytes ||
            (rows > 1u && ds4_gpu_tensor_bytes(pre_prev) <
                 ((uint64_t)(rows - 1u) * pre_stride + n_hc) * sizeof(float))) {
            fprintf(stderr,
                    "ds4: Metal compound HC producer received undersized activation buffers\n");
            return 0;
        }

        uint64_t mix_weight_inner = 0;
        uint64_t scale_inner = 0;
        uint64_t base_inner = 0;
        uint64_t norm_inner = 0;
        id<MTLBuffer> mix_weight = ds4_gpu_wrap_model_range(
            model_map, model_size, mix_weight_offset, mix_weight_bytes,
            &mix_weight_inner);
        id<MTLBuffer> scalebuf = ds4_gpu_wrap_model_range(
            model_map, model_size, scale_offset, scale_bytes, &scale_inner);
        id<MTLBuffer> basebuf = ds4_gpu_wrap_model_range(
            model_map, model_size, base_offset, mix_bytes, &base_inner);
        id<MTLBuffer> norm_weight = ds4_gpu_wrap_model_range(
            model_map, model_size, norm_weight_offset, out_bytes, &norm_inner);
        if (!mix_weight || !scalebuf || !basebuf || !norm_weight) return 0;

        if (!g_core_hc_producer_pre_norm_pipeline) {
            g_core_hc_producer_pre_norm_pipeline = ds4_gpu_get_pipeline(
                "kernel_core_hc_rms_norm_mix_f16_cluster2_pre_norm");
        }
        id<MTLComputePipelineState> producer = !pre_prev ? g_core_hc_producer_pre_norm_pipeline :
            w32 ? ds4_gpu_get_pipeline(rows > 1u ? "kernel_core_hc_rms_norm_mix_f32_cluster2_prev_pre_rbf16_rows" :
                                       "kernel_core_hc_rms_norm_mix_f32_cluster2_prev_pre_rbf16") :
            ds4_gpu_get_pipeline(rows > 1u ? "kernel_core_hc_rms_norm_mix_f16_cluster2_prev_pre_rbf16_rows" :
                                 part == 1 ? "kernel_core_hc_prev_pre_collapse_rbf16" :
                                 part == 2 ? "kernel_core_hc_rms_norm_mix_f16_cluster2_prev_split" :
                                             "kernel_core_hc_rms_norm_mix_f16_cluster2_prev_pre_rbf16");
        if (!producer || producer.maxTotalThreadsPerThreadgroup < 512u) {
            return 0;
        }
        if (!g_core_completion_cache) return 0;
        const NSUInteger mix_offset = ds4_gpu_tensor_offset(mix);
        id<MTLBuffer> completion = nil;
        if (rows > 1u) {
            NSString *completion_key = [NSString stringWithFormat:@"%p:%llu:rows",
                (void *)mixbuf, (unsigned long long)mix_offset];
            completion = [g_core_completion_cache objectForKey:completion_key];
            if (!completion) {
                completion = [g_device newBufferWithLength:64u * sizeof(uint32_t)
                    options:MTLResourceStorageModeShared];
                if (!completion) return 0;
                memset([completion contents], 0, 64u * sizeof(uint32_t));
                [g_core_completion_cache setObject:completion forKey:completion_key];
            }
        } else {
            completion = ds4_gpu_hc_seam_completion(mixbuf, mix_offset);
            if (!completion) return 0;
        }
        [g_transient_buffers addObject:completion];

        ds4_gpu_hc_norm_mix_args mix_args = {
            .n = (int32_t)n,
            .out_dim = (int32_t)mix_dim,
            .eps = eps,
        };
        ds4_gpu_hc_split_weighted_sum_norm_args split_args = {
            .n_embd = (int64_t)n_embd,
            .n_hc = (int32_t)n_hc,
            .sinkhorn_iters = (int32_t)sinkhorn_iters,
            .n_rows = 1,
            .mix_hc = (int64_t)mix_dim,
            .nb_mix1 = mix_bytes,
            .nb_split1 = mix_bytes,
            .nb_x0 = sizeof(float),
            .nb_x1 = (uint64_t)n_embd * sizeof(float),
            .nb_x2 = residual_bytes,
            .nb0 = sizeof(float),
            .nb1 = out_bytes,
            .nb_norm1 = out_bytes,
            .eps = hc_eps,
            .norm_eps = norm_eps,
        };

        const NSUInteger shared_floats = 32u + 4u * 32u + 4u + 32u;
        const NSUInteger shared_bytes = shared_floats * sizeof(float);
        const NSUInteger max_shared = [g_device maxThreadgroupMemoryLength];
        if (max_shared != 0 && shared_bytes > max_shared) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);

        [enc setComputePipelineState:producer];
        [enc setBytes:&mix_args length:sizeof(mix_args) atIndex:0];
        [enc setBytes:&split_args length:sizeof(split_args) atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:2];
        [enc setBuffer:mix_weight offset:(NSUInteger)mix_weight_inner atIndex:3];
        [enc setBuffer:mixbuf offset:ds4_gpu_tensor_offset(mix) atIndex:4];
        [enc setBuffer:scalebuf offset:(NSUInteger)scale_inner atIndex:5];
        [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:6];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) atIndex:7];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:8];
        [enc setBuffer:norm_weight offset:(NSUInteger)norm_inner atIndex:9];
        [enc setBuffer:normbuf offset:ds4_gpu_tensor_offset(norm_out) atIndex:10];
        [enc setBuffer:completion offset:0 atIndex:11];
        if (pre_prev) {
            [enc setBuffer:ds4_gpu_tensor_buffer(pre_prev) offset:ds4_gpu_tensor_offset(pre_prev) atIndex:12];
        }
        if (rows > 1u) [enc setBytes:&pre_stride length:sizeof(pre_stride) atIndex:13];
        [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(part == 1 ? 1 : 6, rows, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];

        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "compound HC producer/pre-norm")) {
            return -1;
        }
    }
    return 1;
}

int ds4_gpu_hc_rms_norm_mix_split_norm_f16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n,
        uint32_t              mix_dim,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps) {
    return ds4_gpu_hc_rms_norm_mix_split_norm_f16_impl(mix, out, norm_out, split, residual_hc, NULL,
        model_map, model_size, mix_weight_offset, scale_offset, base_offset, norm_weight_offset,
        n, mix_dim, n_embd, n_hc, sinkhorn_iters, eps, hc_eps, norm_eps, 0, 1u, 0u, false);
}

int ds4_gpu_hc_seam_prev_pre_rbf16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *pre_prev,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps) {
    if (!pre_prev) return 0;
    return ds4_gpu_hc_rms_norm_mix_split_norm_f16_impl(mix, out, norm_out, split, residual_hc, pre_prev,
        model_map, model_size, mix_weight_offset, scale_offset, base_offset, norm_weight_offset,
        n_embd * n_hc, 2u * n_hc + n_hc * n_hc, n_embd, n_hc, sinkhorn_iters, eps, hc_eps, norm_eps, 0, 1u, 0u, false);
}

int ds4_gpu_hc_seam_prev_pre_rbf16_rows_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *pre_prev,
        uint32_t              pre_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps,
        uint32_t              rows) {
    if (!pre_prev) return 0;
    return ds4_gpu_hc_rms_norm_mix_split_norm_f16_impl(mix, out, norm_out, split, residual_hc, pre_prev,
        model_map, model_size, mix_weight_offset, scale_offset, base_offset, norm_weight_offset,
        n_embd * n_hc, 2u * n_hc + n_hc * n_hc, n_embd, n_hc, sinkhorn_iters, eps, hc_eps, norm_eps, 0, rows,
        pre_stride, false);
}

int ds4_gpu_hc_seam_prev_pre_rbf16_w32_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *pre_prev,
        uint32_t              pre_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps,
        uint32_t              rows) {
    if (!pre_prev) return 0;
    return ds4_gpu_hc_rms_norm_mix_split_norm_f16_impl(mix, out, norm_out, split, residual_hc, pre_prev,
        model_map, model_size, mix_weight_offset, scale_offset, base_offset, norm_weight_offset,
        n_embd * n_hc, 2u * n_hc + n_hc * n_hc, n_embd, n_hc, sinkhorn_iters, eps, hc_eps, norm_eps, 0, rows,
        rows > 1u ? pre_stride : 0u, true);
}

int ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *pre_prev,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps,
        int                   part) {
    if (!pre_prev || (part != 1 && part != 2)) return 0;
    return ds4_gpu_hc_rms_norm_mix_split_norm_f16_impl(mix, out, norm_out, split, residual_hc, pre_prev,
        model_map, model_size, mix_weight_offset, scale_offset, base_offset, norm_weight_offset,
        n_embd * n_hc, 2u * n_hc + n_hc * n_hc, n_embd, n_hc, sinkhorn_iters, eps, hc_eps, norm_eps, part, 1u, 0u, false);
}

static int ds4_gpu_hc_expand_seam_impl(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_prev,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        const ds4_gpu_tensor *pre_prev,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n,
        uint32_t              mix_dim,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!mix || !out || !norm_out || !split || !residual_hc || !model_map ||
        !block_out || !residual_prev || !post || !comb || mix_dim != 24u || n_hc != 4u ||
        n != n_embd * n_hc || n < 4096u || (n % 32u) != 0 || (n_embd % 4u) != 0 ||
        (pre_prev && ds4_gpu_tensor_bytes(pre_prev) < (uint64_t)n_hc * sizeof(float))) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t mix_weight_bytes =
            (uint64_t)n * (uint64_t)mix_dim * sizeof(uint16_t);
        const uint64_t mix_bytes = (uint64_t)mix_dim * sizeof(float);
        const uint64_t residual_bytes = (uint64_t)n * sizeof(float);
        const uint64_t out_bytes = (uint64_t)n_embd * sizeof(float);
        const uint64_t scale_bytes = 3u * sizeof(float);
        if (mix_weight_offset > model_size ||
            mix_weight_bytes > model_size - mix_weight_offset ||
            scale_offset > model_size || scale_bytes > model_size - scale_offset ||
            base_offset > model_size || mix_bytes > model_size - base_offset ||
            norm_weight_offset > model_size ||
            out_bytes > model_size - norm_weight_offset) {
            fprintf(stderr,
                    "ds4: Metal compound HC producer parameter range is outside the mapped model\n");
            return 0;
        }

        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> mixbuf = ds4_gpu_tensor_buffer(mix);
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> normbuf = ds4_gpu_tensor_buffer(norm_out);
        if (!xbuf || !mixbuf || !splitbuf || !outbuf || !normbuf ||
            ds4_gpu_tensor_bytes(residual_hc) < residual_bytes ||
            ds4_gpu_tensor_bytes(mix) < mix_bytes ||
            ds4_gpu_tensor_bytes(split) < mix_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(norm_out) < out_bytes) {
            fprintf(stderr,
                    "ds4: Metal compound HC producer received undersized activation buffers\n");
            return 0;
        }

        uint64_t mix_weight_inner = 0;
        uint64_t scale_inner = 0;
        uint64_t base_inner = 0;
        uint64_t norm_inner = 0;
        id<MTLBuffer> mix_weight = ds4_gpu_wrap_model_range(
            model_map, model_size, mix_weight_offset, mix_weight_bytes,
            &mix_weight_inner);
        id<MTLBuffer> scalebuf = ds4_gpu_wrap_model_range(
            model_map, model_size, scale_offset, scale_bytes, &scale_inner);
        id<MTLBuffer> basebuf = ds4_gpu_wrap_model_range(
            model_map, model_size, base_offset, mix_bytes, &base_inner);
        id<MTLBuffer> norm_weight = ds4_gpu_wrap_model_range(
            model_map, model_size, norm_weight_offset, out_bytes, &norm_inner);
        if (!mix_weight || !scalebuf || !basebuf || !norm_weight) return 0;

        if (!g_core_hc_expand_producer_pre_norm_pipeline) {
            g_core_hc_expand_producer_pre_norm_pipeline = ds4_gpu_get_pipeline(
                "kernel_core_hc_expand4_rms_norm_mix_f16_cluster2_pre_norm");
        }
        id<MTLComputePipelineState> producer = pre_prev ?
            ds4_gpu_get_pipeline("kernel_core_hc_expand4_rms_norm_mix_f16_cluster2_prev_pre_rbf16") :
            g_core_hc_expand_producer_pre_norm_pipeline;
        id<MTLBuffer> blockbuf = ds4_gpu_tensor_buffer(block_out);
        id<MTLBuffer> addbuf = block_add ? ds4_gpu_tensor_buffer(block_add) : blockbuf;
        id<MTLBuffer> prevbuf = ds4_gpu_tensor_buffer(residual_prev);
        id<MTLBuffer> postbuf = ds4_gpu_tensor_buffer(post);
        id<MTLBuffer> combbuf = ds4_gpu_tensor_buffer(comb);
        if (!blockbuf || !addbuf || !prevbuf || !postbuf || !combbuf ||
            ds4_gpu_tensor_bytes(block_out) < out_bytes ||
            (block_add && ds4_gpu_tensor_bytes(block_add) < out_bytes) ||
            ds4_gpu_tensor_bytes(residual_prev) < residual_bytes ||
            ds4_gpu_tensor_bytes(post) < (uint64_t)n_hc * sizeof(float) ||
            ds4_gpu_tensor_bytes(comb) < (uint64_t)n_hc * n_hc * sizeof(float)) {
            fprintf(stderr,
                    "ds4: Metal fused HC expand/producer received undersized expand buffers\n");
            return 0;
        }
        if (!producer || producer.maxTotalThreadsPerThreadgroup < 512u) {
            return 0;
        }
        if (!g_core_completion_cache) return 0;
        const NSUInteger mix_offset = ds4_gpu_tensor_offset(mix);
        id<MTLBuffer> completion = nil;
        if (g_core_hc_producer_last_mix_buffer == mixbuf &&
            g_core_hc_producer_last_mix_offset == mix_offset) {
            completion = g_core_hc_producer_last_completion;
        } else {
            NSString *completion_key = [NSString stringWithFormat:@"%p:%llu",
                (void *)mixbuf, (unsigned long long)mix_offset];
            completion = [g_core_completion_cache
                objectForKey:completion_key];
            if (!completion) {
                completion = [g_device newBufferWithLength:sizeof(uint32_t)
                    options:MTLResourceStorageModeShared];
                if (!completion) return 0;
                *((uint32_t *)[completion contents]) = 0u;
                [g_core_completion_cache
                    setObject:completion forKey:completion_key];
            }
            g_core_hc_producer_last_mix_buffer = mixbuf;
            g_core_hc_producer_last_mix_offset = mix_offset;
            g_core_hc_producer_last_completion = completion;
        }
        [g_transient_buffers addObject:completion];
        NSString *barrier_key = [NSString stringWithFormat:@"%p:%llu",
            (void *)mixbuf, (unsigned long long)mix_offset];
        if (!g_core_hc_barrier_cache) {
            g_core_hc_barrier_cache = [NSMutableDictionary dictionary];
            g_core_hc_barrier_gen = [NSMutableDictionary dictionary];
        }
        id<MTLBuffer> barrier = [g_core_hc_barrier_cache objectForKey:barrier_key];
        if (!barrier) {
            barrier = [g_device newBufferWithLength:sizeof(uint32_t)
                                            options:MTLResourceStorageModeShared];
            if (!barrier) return 0;
            *((uint32_t *)[barrier contents]) = 0u;
            [g_core_hc_barrier_cache setObject:barrier forKey:barrier_key];
        }
        const uint32_t gen =
            (uint32_t)[[g_core_hc_barrier_gen objectForKey:barrier_key] unsignedIntValue] + 1u;
        [g_core_hc_barrier_gen setObject:@(gen) forKey:barrier_key];
        const uint32_t barrier_target = 6u * gen;
        [g_transient_buffers addObject:barrier];
        ds4_gpu_hc_expand_args ex = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = 1,
            .nb_block0 = sizeof(float),
            .nb_block1 = (uint64_t)n_embd * sizeof(float),
            .nb_add0 = sizeof(float),
            .nb_add1 = (uint64_t)n_embd * sizeof(float),
            .nb_res0 = sizeof(float),
            .nb_res1 = (uint64_t)n_embd * sizeof(float),
            .nb_res2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .nb_post0 = sizeof(float),
            .nb_post1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = (uint64_t)n_hc * n_hc * sizeof(float),
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)n_embd * sizeof(float),
            .nb2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .has_add = block_add != NULL,
        };
        ds4_gpu_hc_norm_mix_args mix_args = {
            .n = (int32_t)n,
            .out_dim = (int32_t)mix_dim,
            .eps = eps,
        };
        ds4_gpu_hc_split_weighted_sum_norm_args split_args = {
            .n_embd = (int64_t)n_embd,
            .n_hc = (int32_t)n_hc,
            .sinkhorn_iters = (int32_t)sinkhorn_iters,
            .n_rows = 1,
            .mix_hc = (int64_t)mix_dim,
            .nb_mix1 = mix_bytes,
            .nb_split1 = mix_bytes,
            .nb_x0 = sizeof(float),
            .nb_x1 = (uint64_t)n_embd * sizeof(float),
            .nb_x2 = residual_bytes,
            .nb0 = sizeof(float),
            .nb1 = out_bytes,
            .nb_norm1 = out_bytes,
            .eps = hc_eps,
            .norm_eps = norm_eps,
        };

        const NSUInteger shared_floats = 32u + 4u * 32u + 4u + 32u;
        const NSUInteger shared_bytes = shared_floats * sizeof(float);
        const NSUInteger max_shared = [g_device maxThreadgroupMemoryLength];
        if (max_shared != 0 && shared_bytes > max_shared) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);

        [enc setComputePipelineState:producer];
        [enc setBytes:&mix_args length:sizeof(mix_args) atIndex:0];
        [enc setBytes:&split_args length:sizeof(split_args) atIndex:1];
        [enc setBytes:&ex length:sizeof(ex) atIndex:2];
        [enc setBytes:&barrier_target length:sizeof(barrier_target) atIndex:3];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:4];
        [enc setBuffer:mix_weight offset:(NSUInteger)mix_weight_inner atIndex:5];
        [enc setBuffer:mixbuf offset:ds4_gpu_tensor_offset(mix) atIndex:6];
        [enc setBuffer:scalebuf offset:(NSUInteger)scale_inner atIndex:7];
        [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:8];
        [enc setBuffer:splitbuf offset:ds4_gpu_tensor_offset(split) atIndex:9];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:10];
        [enc setBuffer:norm_weight offset:(NSUInteger)norm_inner atIndex:11];
        [enc setBuffer:normbuf offset:ds4_gpu_tensor_offset(norm_out) atIndex:12];
        [enc setBuffer:completion offset:0 atIndex:13];
        [enc setBuffer:barrier offset:0 atIndex:14];
        [enc setBuffer:blockbuf offset:ds4_gpu_tensor_offset(block_out) atIndex:15];
        [enc setBuffer:addbuf offset:ds4_gpu_tensor_offset(block_add ? block_add : block_out) atIndex:16];
        [enc setBuffer:prevbuf offset:ds4_gpu_tensor_offset(residual_prev) atIndex:17];
        [enc setBuffer:postbuf offset:ds4_gpu_tensor_offset(post) atIndex:18];
        [enc setBuffer:combbuf offset:ds4_gpu_tensor_offset(comb) atIndex:19];
        if (pre_prev)
            [enc setBuffer:ds4_gpu_tensor_buffer(pre_prev) offset:ds4_gpu_tensor_offset(pre_prev) atIndex:20];
        [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(6, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "fused HC expand/producer/pre-norm")) {
            return -1;
        }
    }
    return 1;
}

int ds4_gpu_hc_expand_add_rms_norm_mix_split_norm_f16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_prev,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n,
        uint32_t              mix_dim,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps) {
    if (!block_add || n != 16384u || n_embd != 4096u) return 0;
    return ds4_gpu_hc_expand_seam_impl(mix, out, norm_out, split, residual_hc, block_out, block_add,
        residual_prev, post, comb, NULL, model_map, model_size, mix_weight_offset, scale_offset,
        base_offset, norm_weight_offset, n, mix_dim, n_embd, n_hc, sinkhorn_iters, eps, hc_eps, norm_eps);
}

int ds4_gpu_hc_expand_seam_prev_pre_rbf16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        ds4_gpu_tensor       *residual_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_prev,
        const ds4_gpu_tensor *split_prev,
        const ds4_gpu_tensor *pre_prev,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps) {
    if (!split_prev || !pre_prev || n_hc != 4u ||
        ds4_gpu_tensor_bytes(split_prev) < (uint64_t)(2u * n_hc + n_hc * n_hc) * sizeof(float)) return 0;
    ds4_gpu_tensor *post = ds4_gpu_tensor_view((ds4_gpu_tensor *)split_prev, (uint64_t)n_hc * sizeof(float),
                                               (uint64_t)n_hc * sizeof(float));
    ds4_gpu_tensor *comb = ds4_gpu_tensor_view((ds4_gpu_tensor *)split_prev, (uint64_t)2u * n_hc * sizeof(float),
                                               (uint64_t)n_hc * n_hc * sizeof(float));
    const int rc = post && comb ? ds4_gpu_hc_expand_seam_impl(mix, out, norm_out, split, residual_hc, block_out,
        block_add, residual_prev, post, comb, pre_prev, model_map, model_size, mix_weight_offset, scale_offset,
        base_offset, norm_weight_offset, n_embd * n_hc, 2u * n_hc + n_hc * n_hc, n_embd, n_hc, sinkhorn_iters,
        eps, hc_eps, norm_eps) : 0;
    ds4_gpu_tensor_free(post);
    ds4_gpu_tensor_free(comb);
    static bool said;
    if (rc && !said) {
        said = true;
        fprintf(stderr, "ds4: V4.1's expand and the seam after it run as one dispatch\n");
    }
    return rc;
}

int ds4_gpu_output_hc_weights_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *pre,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !pre || !model_map || n_hc == 0) return 0;

    @autoreleasepool {
        if ((n_hc % 4u) != 0) {
            fprintf(stderr, "ds4: Metal output HC weights requires a multiple-of-4 HC width\n");
            return 0;
        }

        id<MTLBuffer> prebuf = ds4_gpu_tensor_buffer(pre);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t row_bytes = (uint64_t)n_hc * sizeof(float);
        const uint64_t out_tensor_bytes = ds4_gpu_tensor_bytes(out);
        if (row_bytes == 0 || out_tensor_bytes < row_bytes || out_tensor_bytes % row_bytes != 0) {
            fprintf(stderr, "ds4: Metal output HC weights size is not a whole token row\n");
            return 0;
        }

        const uint64_t n_tokens64 = out_tensor_bytes / row_bytes;
        if (n_tokens64 == 0 || n_tokens64 > UINT32_MAX ||
            n_tokens64 > UINT64_MAX / row_bytes) {
            fprintf(stderr, "ds4: Metal output HC weights token count is outside supported range\n");
            return 0;
        }

        const uint64_t bytes = n_tokens64 * row_bytes;
        if (!prebuf || !outbuf ||
            ds4_gpu_tensor_bytes(pre) < bytes ||
            ds4_gpu_tensor_bytes(out) < bytes) {
            fprintf(stderr, "ds4: Metal output HC weights received undersized buffers\n");
            return 0;
        }

        uint64_t scale_inner = 0;
        uint64_t base_inner = 0;
        id<MTLBuffer> scalebuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                            scale_offset, sizeof(float),
                                                            &scale_inner);
        id<MTLBuffer> basebuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                           base_offset, row_bytes,
                                                           &base_inner);
        if (!scalebuf || !basebuf) return 0;

        const bool require_weights4 =
            getenv("DS4_METAL_REQUIRE_OUTPUT_HC_WEIGHTS4") != NULL;
        const bool weights4_shape = n_hc == 4u && n_tokens64 == 1u;
        const bool use_weights4 =
            weights4_shape && !g_quality_mode &&
            g_output_hc_weights4_pipeline != nil &&
            (ds4_gpu_device_name_contains("M3") ||
             (g_test_flags & DS4_GPU_TEST_OUTPUT_HC_WEIGHTS4) != 0u) &&
            g_output_hc_weights4_pipeline.maxTotalThreadsPerThreadgroup >= 2u;
        if (require_weights4 && weights4_shape && !use_weights4) {
            fprintf(stderr,
                    "ds4: required Metal output HC weights4 kernel was not selected\n");
            return 0;
        }

        if (use_weights4) {
            ds4_gpu_output_hc_weights4_args args = {
                .post_scale = 1.0f,
                .eps = eps,
            };
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:g_output_hc_weights4_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:prebuf offset:ds4_gpu_tensor_offset(pre) atIndex:1];
            [enc setBuffer:scalebuf offset:(NSUInteger)scale_inner atIndex:2];
            [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:3];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(2, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(
                    cb, owned, "output HC weights4")) {
                return 0;
            }
            return 1;
        }

        const uint32_t n_tokens = (uint32_t)n_tokens64;
        ds4_gpu_bin_args mul_args = ds4_gpu_make_bin_rows_args(n_hc, n_tokens, 1);
        ds4_gpu_bin_args add_args = ds4_gpu_make_bin_rows_args(n_hc, n_tokens, n_hc);
        ds4_gpu_unary_args sigmoid_args = ds4_gpu_make_unary_rows_args(n_hc, n_tokens, 1, 0.0f, 0.0f);
        ds4_gpu_unary_args scale_args = ds4_gpu_make_unary_rows_args(n_hc, n_tokens, 1, 1.0f, eps);

        NSUInteger mul_nth_max = g_bin_mul_scalar_pipeline.maxTotalThreadsPerThreadgroup;
        if (mul_nth_max > 256u) mul_nth_max = 256u;
        NSUInteger mul_nth = 1u;
        while (2u * mul_nth < (NSUInteger)mul_args.ne0 && mul_nth < mul_nth_max) {
            mul_nth *= 2u;
        }

        NSUInteger add_nth_max = g_add_pipeline.maxTotalThreadsPerThreadgroup;
        if (add_nth_max > 256u) add_nth_max = 256u;
        NSUInteger add_nth = 1u;
        while (2u * add_nth < (NSUInteger)add_args.ne0 && add_nth < add_nth_max) {
            add_nth *= 2u;
        }

        NSUInteger unary_nth_max = g_unary_sigmoid_pipeline.maxTotalThreadsPerThreadgroup;
        if (unary_nth_max > 256u) unary_nth_max = 256u;
        NSUInteger unary_nth = (NSUInteger)sigmoid_args.ne00;
        if (unary_nth > unary_nth_max) unary_nth = unary_nth_max;
        if (unary_nth == 0) unary_nth = 1u;
        const NSUInteger unary_nk0 = ((NSUInteger)sigmoid_args.ne00 + unary_nth - 1u) / unary_nth;
        const NSUInteger out_offset = ds4_gpu_tensor_offset(out);

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);

        [enc setComputePipelineState:g_bin_mul_scalar_pipeline];
        [enc setBytes:&mul_args length:sizeof(mul_args) atIndex:0];
        [enc setBuffer:prebuf offset:ds4_gpu_tensor_offset(pre) atIndex:1];
        [enc setBuffer:scalebuf offset:(NSUInteger)scale_inner atIndex:2];
        [enc setBuffer:outbuf offset:out_offset atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)mul_args.ne01,
                                              (NSUInteger)mul_args.ne02,
                                              (NSUInteger)mul_args.ne03)
             threadsPerThreadgroup:MTLSizeMake(mul_nth, 1, 1)];

        [enc setComputePipelineState:g_add_pipeline];
        [enc setBytes:&add_args length:sizeof(add_args) atIndex:0];
        [enc setBuffer:outbuf offset:out_offset atIndex:1];
        [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:2];
        [enc setBuffer:outbuf offset:out_offset atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)add_args.ne01,
                                              (NSUInteger)add_args.ne02,
                                              (NSUInteger)add_args.ne03)
             threadsPerThreadgroup:MTLSizeMake(add_nth, 1, 1)];

        [enc setComputePipelineState:g_unary_sigmoid_pipeline];
        [enc setBytes:&sigmoid_args length:sizeof(sigmoid_args) atIndex:0];
        [enc setBuffer:outbuf offset:out_offset atIndex:1];
        [enc setBuffer:outbuf offset:out_offset atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(unary_nk0 * (NSUInteger)sigmoid_args.ne01,
                                              (NSUInteger)sigmoid_args.ne02,
                                              (NSUInteger)sigmoid_args.ne03)
             threadsPerThreadgroup:MTLSizeMake(unary_nth, 1, 1)];

        [enc setComputePipelineState:g_unary_scale_pipeline];
        [enc setBytes:&scale_args length:sizeof(scale_args) atIndex:0];
        [enc setBuffer:outbuf offset:out_offset atIndex:1];
        [enc setBuffer:outbuf offset:out_offset atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(unary_nk0 * (NSUInteger)scale_args.ne01,
                                              (NSUInteger)scale_args.ne02,
                                              (NSUInteger)scale_args.ne03)
             threadsPerThreadgroup:MTLSizeMake(unary_nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "output HC weights")) return 0;
    }

    return 1;
}

int ds4_gpu_shared_down_hc_expand_rows_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || !shared_out || !model_map || !shared_mid || !routed_out ||
        !residual_hc || !split || n_hc != 4 || out_dim != n_embd ||
        (in_dim & 31u) != 0 || in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        n_rows < 2 || n_rows > 8) {
        return 0;
    }
    @autoreleasepool {
        const uint64_t row_bytes = (in_dim / 32u) * 34u;
        const uint64_t weight_bytes = out_dim * row_bytes;
        const uint64_t embd_bytes = (uint64_t)n_embd * sizeof(float);
        const uint64_t hc_bytes = (uint64_t)n_hc * n_embd * sizeof(float);
        const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset ||
            ds4_gpu_tensor_bytes(shared_mid) < (uint64_t)n_rows * in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(shared_out) < (uint64_t)n_rows * embd_bytes ||
            ds4_gpu_tensor_bytes(routed_out) < (uint64_t)n_rows * embd_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < (uint64_t)n_rows * hc_bytes ||
            ds4_gpu_tensor_bytes(split) < (uint64_t)n_rows * mix_hc * sizeof(float) ||
            ds4_gpu_tensor_bytes(out_hc) < (uint64_t)n_rows * hc_bytes) {
            return 0;
        }
        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                      weight_offset, weight_bytes, &inner_offset);
        if (!wbuf) return 0;
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_args.nr0 = mv_dispatch.nr0;
        ds4_gpu_hc_expand_args hc_args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = 1,
            .nb_block0 = sizeof(float),
            .nb_block1 = embd_bytes,
            .nb_add0 = sizeof(float),
            .nb_add1 = embd_bytes,
            .nb_res0 = sizeof(float),
            .nb_res1 = embd_bytes,
            .nb_res2 = hc_bytes,
            .nb_post0 = sizeof(float),
            .nb_post1 = mix_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = mix_hc * sizeof(float),
            .nb0 = sizeof(float),
            .nb1 = embd_bytes,
            .nb2 = hc_bytes,
            .has_add = 1,
        };
        char fn[64];
        snprintf(fn, sizeof(fn), "kernel_core_shared_down_hc_expand4_q8_0_tok%u", n_rows);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, mv_dispatch.nsg);
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBytes:&hc_args length:sizeof(hc_args) atIndex:1];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(shared_mid) offset:ds4_gpu_tensor_offset(shared_mid) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(shared_out) offset:ds4_gpu_tensor_offset(shared_out) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(routed_out) offset:ds4_gpu_tensor_offset(routed_out) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(residual_hc) offset:ds4_gpu_tensor_offset(residual_hc) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(split)
                offset:ds4_gpu_tensor_offset(split) + (NSUInteger)n_hc * sizeof(float) atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(split)
                offset:ds4_gpu_tensor_offset(split) + (NSUInteger)(2u * n_hc) * sizeof(float) atIndex:8];
        [enc setBuffer:ds4_gpu_tensor_buffer(out_hc) offset:ds4_gpu_tensor_offset(out_hc) atIndex:9];
        [enc setThreadgroupMemoryLength:mv_dispatch.smem * (NSUInteger)n_rows atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                              (NSUInteger)mv_dispatch.nr0, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "shared-down HC rows")) return 0;
    }
    return 1;
}

static int ds4_gpu_matmul_q8_0_hc_expand_impl(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_rows,
        int                     rbf16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || !block_out || !model_map || !x || !residual_hc || !split ||
        n_embd == 0 || n_hc == 0 || n_hc != 4 || out_dim != n_embd ||
        (in_dim & 31u) != 0 || in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        n_rows == 0 || (n_rows > 1u && rbf16)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> blockbuf = ds4_gpu_tensor_buffer(block_out);
        id<MTLBuffer> resbuf = ds4_gpu_tensor_buffer(residual_hc);
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out_hc);

        const uint64_t row_bytes = (in_dim / 32u) * 34u;
        const uint64_t weight_bytes = out_dim * row_bytes;
        const uint64_t x_bytes = (uint64_t)n_rows * in_dim * sizeof(float);
        const uint64_t embd_bytes = (uint64_t)n_rows * out_dim * sizeof(float);
        const uint64_t hc_bytes = (uint64_t)n_rows * n_hc * n_embd * sizeof(float);
        const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
        const uint64_t split_bytes = (uint64_t)n_rows * mix_hc * sizeof(float);

        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal Q8 HC fusion weight range is outside the mapped model\n");
            return 0;
        }
        if (!xbuf || !blockbuf || !resbuf || !splitbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(block_out) < embd_bytes ||
            ds4_gpu_tensor_bytes(residual_hc) < hc_bytes ||
            ds4_gpu_tensor_bytes(split) < split_bytes ||
            ds4_gpu_tensor_bytes(out_hc) < hc_bytes) {
            fprintf(stderr, "ds4: Metal Q8 HC fusion received undersized buffers\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                        weight_offset, weight_bytes,
                                                        &inner_offset);
        if (!wbuf) return 0;

        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_args.nr0 = mv_dispatch.nr0;

        ds4_gpu_hc_expand_args hc_args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = 1,
            .nb_block0 = sizeof(float),
            .nb_block1 = (uint64_t)n_embd * sizeof(float),
            .nb_add0 = sizeof(float),
            .nb_add1 = (uint64_t)n_embd * sizeof(float),
            .nb_res0 = sizeof(float),
            .nb_res1 = (uint64_t)n_embd * sizeof(float),
            .nb_res2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .nb_post0 = sizeof(float),
            .nb_post1 = mix_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = mix_hc * sizeof(float),
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)n_embd * sizeof(float),
            .nb2 = (uint64_t)n_hc * n_embd * sizeof(float),
            .has_add = 0,
        };

        const NSUInteger split_offset = ds4_gpu_tensor_offset(split);
        const bool vec_hc =
            (split_offset & 15u) == 0u &&
            getenv("DS4_METAL_DISABLE_M5_Q8_HC_VEC") == NULL &&
            ds4_gpu_device_is_m5_apple_silicon();
        const bool rows = n_rows > 1u;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline(
                vec_hc ? (rows ? "kernel_core_q8_hc_expand4_q8_0_vec_hc_rows" :
                          rbf16 ? "kernel_core_q8_hc_expand4_q8_0_vec_hc_rbf16"
                                : "kernel_core_q8_hc_expand4_q8_0_vec_hc") :
                         (rows ? "kernel_core_q8_hc_expand4_q8_0_rows" :
                          rbf16 ? "kernel_core_q8_hc_expand4_q8_0_rbf16"
                                : "kernel_core_q8_hc_expand4_q8_0"),
                mv_dispatch.nsg);
        if (!pipeline && vec_hc) {
            pipeline = ds4_gpu_get_mul_mv_pipeline(
                rows ? "kernel_core_q8_hc_expand4_q8_0_rows" :
                rbf16 ? "kernel_core_q8_hc_expand4_q8_0_rbf16" : "kernel_core_q8_hc_expand4_q8_0",
                mv_dispatch.nsg);
        }
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBytes:&hc_args length:sizeof(hc_args) atIndex:1];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:blockbuf offset:ds4_gpu_tensor_offset(block_out) atIndex:4];
        [enc setBuffer:resbuf offset:ds4_gpu_tensor_offset(residual_hc) atIndex:5];
        [enc setBuffer:splitbuf offset:split_offset + (NSUInteger)n_hc * sizeof(float) atIndex:6];
        [enc setBuffer:splitbuf offset:split_offset + (NSUInteger)(2u * n_hc) * sizeof(float) atIndex:7];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out_hc) atIndex:8];
        [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        const NSUInteger groups = ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                  (NSUInteger)mv_dispatch.nr0;
        [enc dispatchThreadgroups:rows ? MTLSizeMake((NSUInteger)n_rows, groups, 1) : MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8 HC expand fused")) return 0;
    }

    return 1;
}

int ds4_gpu_matmul_q8_0_hc_expand_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc) {
    return ds4_gpu_matmul_q8_0_hc_expand_impl(out_hc, block_out, model_map, model_size, weight_offset,
        in_dim, out_dim, x, residual_hc, split, n_embd, n_hc, 1, 0);
}

int ds4_gpu_matmul_q8_0_hc_expand_rbf16_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc) {
    return ds4_gpu_matmul_q8_0_hc_expand_impl(out_hc, block_out, model_map, model_size, weight_offset,
        in_dim, out_dim, x, residual_hc, split, n_embd, n_hc, 1, 1);
}

int ds4_gpu_matmul_q8_0_hc_expand_decode_rows_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              n_rows) {
    return ds4_gpu_matmul_q8_0_hc_expand_impl(out_hc, block_out, model_map, model_size, weight_offset,
        in_dim, out_dim, x, residual_hc, split, n_embd, n_hc, n_rows, 0);
}

static int ds4_gpu_matmul_q8_0_hc_expand_rows_impl(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_rows,
        int                     rbf16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || !block_out || !model_map || !x || !residual_hc || !split ||
        n_rows < 2 || n_rows > 16 || n_hc != 4 || out_dim != n_embd ||
        (in_dim & 31u) != 0 || in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        !ds4_gpu_device_is_m5_apple_silicon() ||
        getenv("DS4_METAL_DISABLE_M5_Q8_HC_VEC") != NULL) {
        return 0;
    }
    @autoreleasepool {
        const uint64_t row_bytes = (in_dim / 32u) * 34u;
        const uint64_t weight_bytes = out_dim * row_bytes;
        const uint64_t hc_bytes = (uint64_t)n_hc * n_embd * sizeof(float);
        const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
        const NSUInteger split_offset = ds4_gpu_tensor_offset(split);
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset ||
            (split_offset & 15u) != 0u ||
            ds4_gpu_tensor_bytes(x) < n_rows * in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(block_out) < n_rows * out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(residual_hc) < n_rows * hc_bytes ||
            ds4_gpu_tensor_bytes(split) < n_rows * mix_hc * sizeof(float) ||
            ds4_gpu_tensor_bytes(out_hc) < n_rows * hc_bytes) {
            return 0;
        }
        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                        weight_offset, weight_bytes,
                                                        &inner_offset);
        if (!wbuf) return 0;
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_args.nr0 = mv_dispatch.nr0;
        ds4_gpu_hc_expand_args hc_args = {
            .n_embd = n_embd,
            .n_hc = n_hc,
            .n_tokens = n_rows,
            .nb_block0 = sizeof(float),
            .nb_block1 = (uint64_t)n_embd * sizeof(float),
            .nb_add0 = sizeof(float),
            .nb_add1 = (uint64_t)n_embd * sizeof(float),
            .nb_res0 = sizeof(float),
            .nb_res1 = (uint64_t)n_embd * sizeof(float),
            .nb_res2 = hc_bytes,
            .nb_post0 = sizeof(float),
            .nb_post1 = mix_hc * sizeof(float),
            .nb_comb0 = sizeof(float),
            .nb_comb1 = (uint64_t)n_hc * sizeof(float),
            .nb_comb2 = mix_hc * sizeof(float),
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)n_embd * sizeof(float),
            .nb2 = hc_bytes,
            .has_add = 0,
        };
        const NSUInteger rows_tg = g_rows_r8 ? 8u : (NSUInteger)mv_dispatch.nr0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLBuffer> splitbuf = ds4_gpu_tensor_buffer(split);
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        for (uint32_t done = 0u; done < n_rows; ) {
            const uint32_t rem = n_rows - done;
            const uint32_t chunk = rem <= 8u ? rem : (rem + 1u) / 2u;
            char fn[64];
            snprintf(fn, sizeof(fn), "kernel_core_q8_hc_expand4_q8_0_vec_hc_tok%u%s%s", chunk,
                     g_rows_r8 ? "_r8" : "", rbf16 ? "_rbf16" : "");
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, mv_dispatch.nsg);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            hc_args.n_tokens = chunk;
            const NSUInteger x_off = ds4_gpu_tensor_offset(x) +
                (NSUInteger)((uint64_t)done * in_dim * sizeof(float));
            const NSUInteger blk_off = ds4_gpu_tensor_offset(block_out) +
                (NSUInteger)((uint64_t)done * out_dim * sizeof(float));
            const NSUInteger res_off = ds4_gpu_tensor_offset(residual_hc) +
                (NSUInteger)((uint64_t)done * hc_bytes);
            const NSUInteger sp_off = split_offset +
                (NSUInteger)((uint64_t)done * mix_hc * sizeof(float));
            const NSUInteger out_off = ds4_gpu_tensor_offset(out_hc) +
                (NSUInteger)((uint64_t)done * hc_bytes);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBytes:&hc_args length:sizeof(hc_args) atIndex:1];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:x_off atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(block_out) offset:blk_off atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(residual_hc) offset:res_off atIndex:5];
            [enc setBuffer:splitbuf offset:sp_off + (NSUInteger)n_hc * sizeof(float) atIndex:6];
            [enc setBuffer:splitbuf offset:sp_off + (NSUInteger)(2u * n_hc) * sizeof(float) atIndex:7];
            [enc setBuffer:ds4_gpu_tensor_buffer(out_hc) offset:out_off atIndex:8];
            [enc setThreadgroupMemoryLength:32u * rows_tg * sizeof(float) * (NSUInteger)chunk atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + rows_tg - 1u) / rows_tg, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8 HC expand rows")) return 0;
    }
    return 1;
}

int ds4_gpu_matmul_q8_0_hc_expand_rows_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_rows) {
    return ds4_gpu_matmul_q8_0_hc_expand_rows_impl(out_hc, block_out, model_map, model_size, weight_offset,
        in_dim, out_dim, x, residual_hc, split, n_embd, n_hc, n_rows, 0);
}

int ds4_gpu_matmul_q8_0_hc_expand_rows_rbf16_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_rows) {
    return ds4_gpu_matmul_q8_0_hc_expand_rows_impl(out_hc, block_out, model_map, model_size, weight_offset,
        in_dim, out_dim, x, residual_hc, split, n_embd, n_hc, n_rows, 1);
}

typedef struct {
    uint32_t in_dim;
    uint32_t out_dim;
    float    eps;
} core_hc_norm_mix_bf16_args;

int ds4_gpu_hc_norm_mix_bf16_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *x,
        float                 eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (getenv("DS4_METAL_DISABLE_GLM53_HC_NORM_MIX") != NULL) return 0;
    uint64_t weights = 0;
    if (in_dim == 0 || out_dim == 0 || (in_dim % 1024u) != 0u ||
        (weight_offset % 16u) != 0u || !x || !out ||
        !core_gpu_mul_u64(in_dim, out_dim, &weights) ||
        !core_gpu_tensor_has(x, in_dim, sizeof(float)) ||
        !core_gpu_tensor_has(out, out_dim, sizeof(float)) ||
        (ds4_gpu_tensor_offset(x) % 16u) != 0u) {
        return 0;
    }
    @autoreleasepool {
        const uint64_t weight_bytes = weights * sizeof(uint16_t);
        uint64_t inner = 0;
        id<MTLBuffer> weightbuf = core_gpu_weight_buffer(
            model_map, model_size, weight_offset, weight_bytes,
            &inner, "BF16 HC mix matrix");
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_core_hc_norm_mix_bf16");
        if (!weightbuf || !pipeline) return 0;
        const uint32_t nsg = 8u;
        core_hc_norm_mix_bf16_args args = {
            .in_dim = in_dim,
            .out_dim = out_dim,
            .eps = eps,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x)
                offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:weightbuf offset:(NSUInteger)inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)
                offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:(32u + nsg) * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(out_dim, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1u, 1u)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned,
                                              "GLM-5.3 HC norm+mix");
    }
}

typedef struct {
    uint32_t n_embd;
    uint32_t has_expand;
    uint32_t sinkhorn_iters;
    float eps;
    float hc_eps;
    float norm_eps;
    uint32_t split_in_stride;
    uint32_t split_out_stride;
} core_hc_expand_pre_bf16_args;

typedef struct {
    core_hc_expand_pre_bf16_args base;
    uint32_t row0;
    uint32_t ntgs;
} core_hc_expand_pre_bf16_rows_args;

static id<MTLComputePipelineState> ds4_gpu_hc_pre_p1_pipeline(uint32_t r) {
    static const char *const k_names[9] = {
        NULL,
        "kernel_core_hc_expand_pre_bf16_rows_p1_r1",
        "kernel_core_hc_expand_pre_bf16_rows_p1_r2",
        "kernel_core_hc_expand_pre_bf16_rows_p1_r3",
        "kernel_core_hc_expand_pre_bf16_rows_p1_r4",
        "kernel_core_hc_expand_pre_bf16_rows_p1_r5",
        "kernel_core_hc_expand_pre_bf16_rows_p1_r6",
        "kernel_core_hc_expand_pre_bf16_rows_p1_r7",
        "kernel_core_hc_expand_pre_bf16_rows_p1_r8",
    };
    if (r < 1u || r > 8u) return nil;
    return ds4_gpu_get_pipeline(k_names[r]);
}

static id<MTLBuffer> g_core_hc_pre_partials;
static id<MTLBuffer> g_core_hc_pre_completion;

int ds4_gpu_hc_expand_pre_bf16_tensor(
        ds4_gpu_tensor       *x,
        ds4_gpu_tensor       *collapsed,
        ds4_gpu_tensor       *normed,
        ds4_gpu_tensor       *split,
        ds4_gpu_tensor       *mix,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_prev,
        const ds4_gpu_tensor *split_in,
        uint32_t              rows,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t n = n_hc * n_embd, groups = n / 1024u;
    if (!split_in) split_in = split;
    if (n_hc != 4u || n_embd == 0 || (n_embd % 1024u) != 0u || n_embd > 8192u || n / 1024u > 32u ||
        rows == 0 || rows > 16u ||
        !x || !collapsed || !normed || !split || !mix ||
        (block_out != NULL) != (residual_prev != NULL) ||
        !core_gpu_tensor_has(x, (uint64_t)rows * n, sizeof(float)) ||
        !core_gpu_tensor_has(collapsed, (uint64_t)rows * n_embd, sizeof(float)) ||
        !core_gpu_tensor_has(normed, (uint64_t)rows * n_embd, sizeof(float)) ||
        !core_gpu_tensor_has(split, (uint64_t)rows * 24u, sizeof(float)) ||
        !core_gpu_tensor_has(split_in, (uint64_t)rows * 24u, sizeof(float)) ||
        !core_gpu_tensor_has(mix, (uint64_t)rows * 24u, sizeof(float)) ||
        (block_out && (!core_gpu_tensor_has(block_out, (uint64_t)rows * n_embd, sizeof(float)) ||
                       !core_gpu_tensor_has(residual_prev, (uint64_t)rows * n, sizeof(float)))) ||
        (ds4_gpu_tensor_offset(x) % 16u) != 0u ||
        (ds4_gpu_tensor_offset(split) % 16u) != 0u ||
        (ds4_gpu_tensor_offset(collapsed) % 16u) != 0u ||
        (ds4_gpu_tensor_offset(normed) % 16u) != 0u ||
        (scale_offset % 4u) != 0u || (base_offset % 16u) != 0u ||
        (norm_weight_offset % 16u) != 0u) {
        return 0;
    }
    @autoreleasepool {
        uint64_t w_inner = 0, sc_inner = 0, base_inner = 0, nw_inner = 0;
        id<MTLBuffer> wbuf = core_gpu_weight_buffer(model_map, model_size, mix_weight_offset,
                                                     (uint64_t)n * 24u * sizeof(uint16_t),
                                                     &w_inner, "BF16 HC mix matrix");
        id<MTLBuffer> scbuf = core_gpu_weight_buffer(model_map, model_size, scale_offset,
                                                      3u * sizeof(float), &sc_inner, "HC scale");
        id<MTLBuffer> basebuf = core_gpu_weight_buffer(model_map, model_size, base_offset,
                                                        24u * sizeof(float), &base_inner, "HC base");
        id<MTLBuffer> nwbuf = core_gpu_weight_buffer(model_map, model_size, norm_weight_offset,
                                                      (uint64_t)n_embd * sizeof(float), &nw_inner,
                                                      "HC norm weight");
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_core_hc_expand_pre_bf16");
        if (!wbuf || !scbuf || !basebuf || !nwbuf || !pipeline) return 0;
        const NSUInteger nth = 1024u;
        if (pipeline.maxTotalThreadsPerThreadgroup < nth) return 0;
        if (!g_core_hc_pre_partials) {
            g_core_hc_pre_partials = [g_device newBufferWithLength:16u * 32u * 32u * sizeof(float)
                                                        options:MTLResourceStorageModeShared];
            g_core_hc_pre_completion = [g_device newBufferWithLength:16u * sizeof(uint32_t)
                                                          options:MTLResourceStorageModeShared];
            if (!g_core_hc_pre_partials || !g_core_hc_pre_completion) return 0;
            memset([g_core_hc_pre_completion contents], 0, 16u * sizeof(uint32_t));
        }
        core_hc_expand_pre_bf16_args args = {
            .n_embd = n_embd,
            .has_expand = block_out != NULL,
            .sinkhorn_iters = sinkhorn_iters,
            .eps = eps,
            .hc_eps = hc_eps,
            .norm_eps = norm_eps,
            .split_in_stride = 24u,
            .split_out_stride = 24u,
        };
        id<MTLComputePipelineState> p2 = nil;
        uint32_t max_chunk = 0u;
        if (rows >= 3u && getenv("DS4_METAL_DISABLE_HC_PRE_ROWS_SHARED") == NULL) {
            p2 = ds4_gpu_get_pipeline("kernel_core_hc_expand_pre_bf16_rows_p2");
            if (p2 && p2.maxTotalThreadsPerThreadgroup >= nth) {
                uint32_t try_chunk = rows < 8u ? rows : 8u;
                while (try_chunk >= 2u) {
                    id<MTLComputePipelineState> p_hi = ds4_gpu_hc_pre_p1_pipeline(try_chunk);
                    uint32_t rem = rows % try_chunk;
                    id<MTLComputePipelineState> p_rem = rem ? ds4_gpu_hc_pre_p1_pipeline(rem) : p_hi;
                    if (p_hi && p_hi.maxTotalThreadsPerThreadgroup >= nth &&
                        p_rem && p_rem.maxTotalThreadsPerThreadgroup >= nth) {
                        max_chunk = try_chunk;
                        break;
                    }
                    try_chunk = (try_chunk > 4u) ? 4u : (try_chunk > 2u ? 2u : 0u);
                }
            }
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (max_chunk >= 2u && p2) {
            for (uint32_t row0 = 0; row0 < rows; ) {
                const uint32_t rc = (rows - row0 > max_chunk) ? max_chunk : (rows - row0);
                id<MTLComputePipelineState> p1 = ds4_gpu_hc_pre_p1_pipeline(rc);
                core_hc_expand_pre_bf16_rows_args rargs = {
                    .base = args,
                    .row0 = row0,
                    .ntgs = groups,
                };
                [enc setComputePipelineState:p1];
                [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
                [enc setBuffer:wbuf offset:(NSUInteger)w_inner atIndex:1];
                [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
                [enc setBuffer:(block_out ? ds4_gpu_tensor_buffer(block_out) : ds4_gpu_tensor_buffer(x))
                        offset:(block_out ? ds4_gpu_tensor_offset(block_out) : ds4_gpu_tensor_offset(x)) atIndex:3];
                [enc setBuffer:(residual_prev ? ds4_gpu_tensor_buffer(residual_prev) : ds4_gpu_tensor_buffer(x))
                        offset:(residual_prev ? ds4_gpu_tensor_offset(residual_prev) : ds4_gpu_tensor_offset(x)) atIndex:4];
                [enc setBuffer:ds4_gpu_tensor_buffer(split_in) offset:ds4_gpu_tensor_offset(split_in) atIndex:5];
                [enc setBuffer:g_core_hc_pre_partials offset:0 atIndex:6];
                [enc setThreadgroupMemoryLength:(NSUInteger)rc * (256u + 32u + 32u) * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(nth, 1u, 1u)];
                row0 += rc;
            }
            if (enc.dispatchType == MTLDispatchTypeConcurrent) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            core_hc_expand_pre_bf16_rows_args rargs = {
                .base = args,
                .row0 = 0u,
                .ntgs = groups,
            };
            [enc setComputePipelineState:p2];
            [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
            [enc setBuffer:scbuf offset:(NSUInteger)sc_inner atIndex:1];
            [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:2];
            [enc setBuffer:nwbuf offset:(NSUInteger)nw_inner atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:5];
            [enc setBuffer:ds4_gpu_tensor_buffer(mix) offset:ds4_gpu_tensor_offset(mix) atIndex:6];
            [enc setBuffer:ds4_gpu_tensor_buffer(collapsed) offset:ds4_gpu_tensor_offset(collapsed) atIndex:7];
            [enc setBuffer:ds4_gpu_tensor_buffer(normed) offset:ds4_gpu_tensor_offset(normed) atIndex:8];
            [enc setBuffer:g_core_hc_pre_partials offset:0 atIndex:9];
            [enc setThreadgroupMemoryLength:(32u + 32u + 4u + MAX(32u * 32u, (NSUInteger)n_embd)) * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(nth, 1u, 1u)];
        } else {
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)w_inner atIndex:1];
            [enc setBuffer:scbuf offset:(NSUInteger)sc_inner atIndex:2];
            [enc setBuffer:basebuf offset:(NSUInteger)base_inner atIndex:3];
            [enc setBuffer:nwbuf offset:(NSUInteger)nw_inner atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:5];
            [enc setBuffer:(block_out ? ds4_gpu_tensor_buffer(block_out) : ds4_gpu_tensor_buffer(x))
                    offset:(block_out ? ds4_gpu_tensor_offset(block_out) : ds4_gpu_tensor_offset(x)) atIndex:6];
            [enc setBuffer:(residual_prev ? ds4_gpu_tensor_buffer(residual_prev) : ds4_gpu_tensor_buffer(x))
                    offset:(residual_prev ? ds4_gpu_tensor_offset(residual_prev) : ds4_gpu_tensor_offset(x)) atIndex:7];
            [enc setBuffer:ds4_gpu_tensor_buffer(split_in) offset:ds4_gpu_tensor_offset(split_in) atIndex:8];
            [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:9];
            [enc setBuffer:ds4_gpu_tensor_buffer(mix) offset:ds4_gpu_tensor_offset(mix) atIndex:10];
            [enc setBuffer:ds4_gpu_tensor_buffer(collapsed) offset:ds4_gpu_tensor_offset(collapsed) atIndex:11];
            [enc setBuffer:ds4_gpu_tensor_buffer(normed) offset:ds4_gpu_tensor_offset(normed) atIndex:12];
            [enc setBuffer:g_core_hc_pre_partials offset:0 atIndex:13];
            [enc setBuffer:g_core_hc_pre_completion offset:0 atIndex:14];
            [enc setThreadgroupMemoryLength:(1024u + 32u + 32u + 32u + 24u + 4u + 4u + MAX(32u * 32u, (NSUInteger)n_embd)) * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(groups, rows, 1u)
                threadsPerThreadgroup:MTLSizeMake(nth, 1u, 1u)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "GLM-5.3 HC expand+pre");
    }
}

typedef struct {
    uint32_t rows;
    uint32_t grid_h;
    uint32_t grid_w;
    float eps;
} glm53_vision_qkv_args;

typedef struct {
    uint32_t dst_row;
    uint32_t image_row;
    uint32_t rows;
    uint32_t total_rows;
    uint32_t width;
    uint32_t hc;
} glm53_vision_scatter_args;
