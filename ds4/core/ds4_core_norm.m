static ds4_gpu_rms_norm_args ds4_gpu_make_rms_norm_3d_args(
        uint32_t n0,
        uint32_t n1,
        uint32_t n2,
        float    eps) {
    const uint64_t row_bytes = (uint64_t)n0 * sizeof(float);
    const uint64_t plane_bytes = row_bytes * n1;
    return (ds4_gpu_rms_norm_args) {
        .ne00 = (int32_t)n0,
        .ne00_t = (int32_t)(n0 / 4u),
        .nb1 = row_bytes,
        .nb2 = plane_bytes,
        .nb3 = plane_bytes * n2,
        .eps = eps,
        .nef1 = { (int32_t)n1, 1, 1 },
        .nef2 = { (int32_t)n2, 1, 1 },
        .nef3 = { 1, 1, 1 },
        .nbf1 = { row_bytes, row_bytes, row_bytes },
        .nbf2 = { plane_bytes, row_bytes, row_bytes },
        .nbf3 = { plane_bytes * n2, row_bytes, row_bytes },
    };
}

int ds4_gpu_kv_norm_task_flush(void) {
    if (!g_kv_task.pending) return 1;
    g_kv_task.pending = 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline("kernel_core_qkv_rms_norm_kv_rope_fp8_store_f32");
    if (!pipeline) return 0;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&g_kv_task.nargs length:sizeof(g_kv_task.nargs) atIndex:0];
    [enc setBytes:&g_kv_task.rope length:sizeof(g_kv_task.rope) atIndex:1];
    [enc setBytes:&g_kv_task.store length:sizeof(g_kv_task.store) atIndex:2];
    [enc setBuffer:g_kv_task.q offset:g_kv_task.q_off atIndex:3];
    [enc setBuffer:g_kv_task.q_w offset:g_kv_task.q_w_off atIndex:4];
    [enc setBuffer:g_kv_task.q_out offset:g_kv_task.q_out_off atIndex:5];
    [enc setBuffer:g_kv_task.kv offset:g_kv_task.kv_off atIndex:6];
    [enc setBuffer:g_kv_task.kv_w offset:g_kv_task.kv_w_off atIndex:7];
    [enc setBuffer:g_kv_task.kv_out offset:g_kv_task.kv_out_off atIndex:8];
    [enc setBuffer:g_kv_task.raw offset:g_kv_task.raw_off atIndex:9];
    [enc setThreadgroupMemoryLength:(32u + 64u) * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 2, 1)
         threadsPerThreadgroup:MTLSizeMake(g_kv_task.norm_threads, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, "deferred kv norm task");
}

int ds4_gpu_kv_norm_task_begin_concurrent(void) {
    if (!g_kv_task.pending || !g_batch_cb || g_batch_encoder_concurrent) return 0;
    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline("kernel_core_qkv_rms_norm_kv_rope_fp8_store_f32");
    if (!pipeline) return 0;
    g_kv_task.pending = 0;
    ds4_gpu_close_batch_encoder();
    g_batch_encoder_concurrent = YES;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
    if (!enc || enc.dispatchType != MTLDispatchTypeConcurrent) {
        ds4_gpu_close_batch_encoder();
        g_batch_encoder_concurrent = NO;
        g_kv_task.pending = 1;
        return 0;
    }
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&g_kv_task.nargs length:sizeof(g_kv_task.nargs) atIndex:0];
    [enc setBytes:&g_kv_task.rope length:sizeof(g_kv_task.rope) atIndex:1];
    [enc setBytes:&g_kv_task.store length:sizeof(g_kv_task.store) atIndex:2];
    [enc setBuffer:g_kv_task.q offset:g_kv_task.q_off atIndex:3];
    [enc setBuffer:g_kv_task.q_w offset:g_kv_task.q_w_off atIndex:4];
    [enc setBuffer:g_kv_task.q_out offset:g_kv_task.q_out_off atIndex:5];
    [enc setBuffer:g_kv_task.kv offset:g_kv_task.kv_off atIndex:6];
    [enc setBuffer:g_kv_task.kv_w offset:g_kv_task.kv_w_off atIndex:7];
    [enc setBuffer:g_kv_task.kv_out offset:g_kv_task.kv_out_off atIndex:8];
    [enc setBuffer:g_kv_task.raw offset:g_kv_task.raw_off atIndex:9];
    [enc setThreadgroupMemoryLength:(32u + 64u) * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 2, 1)
         threadsPerThreadgroup:MTLSizeMake(g_kv_task.norm_threads, 1, 1)];
    ds4_gpu_end_compute_encoder(g_batch_cb, enc);
    return 1;
}

int ds4_gpu_rms_norm_plain_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t                n,
        float                   eps) {
    return ds4_gpu_rms_norm_plain_rows_tensor(out, x, n, 1, eps);
}
int ds4_gpu_rms_norm_plain_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t                n,
        uint32_t                rows,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n == 0 || rows == 0 || (n & 3u) != 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t bytes = (uint64_t)n * rows * sizeof(float);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < bytes ||
            ds4_gpu_tensor_bytes(out) < bytes) {
            fprintf(stderr, "ds4: Metal plain RMS norm received undersized activation buffers\n");
            return 0;
        }

        ds4_gpu_rms_norm_args args = ds4_gpu_make_rms_norm_args(n, rows, eps);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_rms_norm_plain_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:4];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(n), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "plain RMS norm")) return 0;
    }

    return 1;
}
int ds4_gpu_rms_norm_weight_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        float                   eps) {
    return ds4_gpu_rms_norm_weight_rows_tensor(out, x, model_map, model_size, weight_offset, n, 1, eps);
}
int ds4_gpu_rms_norm_weight_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n == 0 || rows == 0 || (n & 3u) != 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t row_bytes = (uint64_t)n * sizeof(float);
        const uint64_t bytes = row_bytes * rows;
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < bytes ||
            ds4_gpu_tensor_bytes(out) < bytes) {
            fprintf(stderr, "ds4: Metal weighted RMS norm received undersized activation buffers\n");
            return 0;
        }
        if (weight_offset > model_size || row_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal weighted RMS norm range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map,
                                                       model_size,
                                                       weight_offset,
                                                       row_bytes,
                                                       &inner_offset);
        if (!wbuf) return 0;

        ds4_gpu_rms_norm_args args = ds4_gpu_make_rms_norm_args(n, rows, eps);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:ds4_gpu_store_bf16_pipeline(g_rms_norm_pipeline,
                                                                  "kernel_rms_norm_mul_f32_4_rbf16")];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:4];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(n), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "weighted RMS norm")) return 0;
    }

    return 1;
}
int ds4_gpu_rms_norm_weight_rows_half_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *out_h,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n == 0 || rows == 0 || (n & 3u) != 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> hbuf = ds4_gpu_tensor_buffer(out_h);
        const uint64_t row_bytes = (uint64_t)n * sizeof(float);
        const uint64_t bytes = row_bytes * rows;
        if (!xbuf || !outbuf || !hbuf ||
            ds4_gpu_tensor_bytes(x) < bytes ||
            ds4_gpu_tensor_bytes(out) < bytes ||
            ds4_gpu_tensor_bytes(out_h) < bytes / 2u) {
            fprintf(stderr, "ds4: Metal weighted RMS norm (half) received undersized activation buffers\n");
            return 0;
        }
        if (weight_offset > model_size || row_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal weighted RMS norm range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map,
                                                       model_size,
                                                       weight_offset,
                                                       row_bytes,
                                                       &inner_offset);
        id<MTLComputePipelineState> plain = ds4_gpu_get_pipeline("kernel_rms_norm_mul_f32_4_h");
        if (!wbuf || !plain) return 0;

        ds4_gpu_rms_norm_args args = ds4_gpu_make_rms_norm_args(n, rows, eps);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:ds4_gpu_store_bf16_pipeline(plain, "kernel_rms_norm_mul_f32_4_rbf16_h")];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setBuffer:hbuf offset:ds4_gpu_tensor_offset(out_h) atIndex:4];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(n), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "weighted RMS norm (half)")) return 0;
    }

    return 1;
}
int ds4_gpu_add_rms_norm_weight_tensor(
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *sum_out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!norm_out || !sum_out || !a || !b || n == 0 || (n & 3u) != 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> abuf = ds4_gpu_tensor_buffer(a);
        id<MTLBuffer> bbuf = ds4_gpu_tensor_buffer(b);
        id<MTLBuffer> sumbuf = ds4_gpu_tensor_buffer(sum_out);
        id<MTLBuffer> normbuf = ds4_gpu_tensor_buffer(norm_out);
        const uint64_t row_bytes = (uint64_t)n * sizeof(float);
        if (!abuf || !bbuf || !sumbuf || !normbuf ||
            ds4_gpu_tensor_bytes(a) < row_bytes ||
            ds4_gpu_tensor_bytes(b) < row_bytes ||
            ds4_gpu_tensor_bytes(sum_out) < row_bytes ||
            ds4_gpu_tensor_bytes(norm_out) < row_bytes) {
            fprintf(stderr, "ds4: Metal add+RMS norm received undersized activation buffers\n");
            return 0;
        }
        if (weight_offset > model_size || row_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal add+RMS norm range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map,
                                                       model_size,
                                                       weight_offset,
                                                       row_bytes,
                                                       &inner_offset);
        if (!wbuf) return 0;

        ds4_gpu_rms_norm_args args = ds4_gpu_make_rms_norm_args(n, 1, eps);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_add_rms_norm_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:abuf offset:ds4_gpu_tensor_offset(a) atIndex:1];
        [enc setBuffer:bbuf offset:ds4_gpu_tensor_offset(b) atIndex:2];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:3];
        [enc setBuffer:sumbuf offset:ds4_gpu_tensor_offset(sum_out) atIndex:4];
        [enc setBuffer:normbuf offset:ds4_gpu_tensor_offset(norm_out) atIndex:5];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(n), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "add+RMS norm")) return 0;
    }

    return 1;
}
static int ds4_gpu_core_qkv_rms_norm_rows_impl(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                q_weight_offset,
        uint32_t                q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t                kv_weight_offset,
        uint32_t                kv_n,
        uint32_t                rows,
        float                   eps,
        int                     rbf16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q_out || !q || !kv_out || !kv || q_n == 0 || kv_n == 0 || rows == 0 ||
        (q_n & 3u) != 0 || (kv_n & 3u) != 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> qoutbuf = ds4_gpu_tensor_buffer(q_out);
        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv);
        id<MTLBuffer> kvoutbuf = ds4_gpu_tensor_buffer(kv_out);

        const uint64_t q_row_bytes = (uint64_t)q_n * sizeof(float);
        const uint64_t kv_row_bytes = (uint64_t)kv_n * sizeof(float);
        if (!qbuf || !qoutbuf || !kvbuf || !kvoutbuf ||
            ds4_gpu_tensor_bytes(q) < q_row_bytes * rows ||
            ds4_gpu_tensor_bytes(q_out) < q_row_bytes * rows ||
            ds4_gpu_tensor_bytes(kv) < kv_row_bytes * rows ||
            ds4_gpu_tensor_bytes(kv_out) < kv_row_bytes * rows) {
            fprintf(stderr, "ds4: Metal fused q/kv RMS norm received undersized activation buffers\n");
            return 0;
        }
        if (q_weight_offset > model_size || q_row_bytes > model_size - q_weight_offset ||
            kv_weight_offset > model_size || kv_row_bytes > model_size - kv_weight_offset) {
            fprintf(stderr, "ds4: Metal fused q/kv RMS norm weight range is outside the mapped model\n");
            return 0;
        }

        uint64_t q_inner_offset = 0;
        uint64_t kv_inner_offset = 0;
        id<MTLBuffer> q_wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                          q_weight_offset, q_row_bytes,
                                                          &q_inner_offset);
        if (!q_wbuf) return 0;
        id<MTLBuffer> kv_wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                           kv_weight_offset, kv_row_bytes,
                                                           &kv_inner_offset);
        if (!kv_wbuf) return 0;

        ds4_gpu_qkv_rms_norm_args args = {
            .q_n = (int32_t)q_n,
            .q_n4 = (int32_t)(q_n / 4u),
            .kv_n = (int32_t)kv_n,
            .kv_n4 = (int32_t)(kv_n / 4u),
            .q_row_stride = q_row_bytes,
            .kv_row_stride = kv_row_bytes,
            .eps = eps,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputePipelineState> pipeline = rbf16 ?
            ds4_gpu_get_pipeline("kernel_core_qkv_rms_norm_f32_4_rbf16") : g_core_qkv_rms_norm_pipeline;
        if (!pipeline) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:q_wbuf offset:(NSUInteger)q_inner_offset atIndex:2];
        [enc setBuffer:qoutbuf offset:ds4_gpu_tensor_offset(q_out) atIndex:3];
        [enc setBuffer:kvbuf offset:ds4_gpu_tensor_offset(kv) atIndex:4];
        [enc setBuffer:kv_wbuf offset:(NSUInteger)kv_inner_offset atIndex:5];
        [enc setBuffer:kvoutbuf offset:ds4_gpu_tensor_offset(kv_out) atIndex:6];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 2, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(q_n), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "fused q/kv RMS norm")) return 0;
    }

    return 1;
}

int ds4_gpu_core_qkv_rms_norm_rows_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_weight_offset,
        uint32_t              q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t              kv_weight_offset,
        uint32_t              kv_n,
        uint32_t              rows,
        float                 eps) {
    return ds4_gpu_core_qkv_rms_norm_rows_impl(q_out, q, model_map, model_size, q_weight_offset, q_n,
                                               kv_out, kv, kv_weight_offset, kv_n, rows, eps, 0);
}

int ds4_gpu_core_qkv_rms_norm_rbf16_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_weight_offset,
        uint32_t              q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t              kv_weight_offset,
        uint32_t              kv_n,
        float                 eps) {
    return ds4_gpu_core_qkv_rms_norm_rows_impl(q_out, q, model_map, model_size, q_weight_offset, q_n,
                                               kv_out, kv, kv_weight_offset, kv_n, 1, eps, 1);
}
int ds4_gpu_core_qkv_rms_norm_rows_rbf16_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_weight_offset,
        uint32_t              q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t              kv_weight_offset,
        uint32_t              kv_n,
        uint32_t              rows,
        float                 eps) {
    return ds4_gpu_core_qkv_rms_norm_rows_impl(q_out, q, model_map, model_size, q_weight_offset, q_n,
                                               kv_out, kv, kv_weight_offset, kv_n, rows, eps, 1);
}
int ds4_gpu_head_rms_norm_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        float             eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tok == 0 || n_head == 0 || head_dim == 0 || (head_dim & 3u) != 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const uint64_t bytes = (uint64_t)n_tok * n_head * head_dim * sizeof(float);
        if (!xbuf || ds4_gpu_tensor_bytes(x) < bytes) {
            fprintf(stderr, "ds4: Metal head RMS norm received undersized activation buffer\n");
            return 0;
        }

        ds4_gpu_rms_norm_args args = ds4_gpu_make_rms_norm_3d_args(head_dim, n_head, n_tok, eps);

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_rms_norm_plain_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:4];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_head, n_tok, 1)
             threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_pipeline_threads(head_dim, g_rms_norm_plain_pipeline), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "head RMS norm")) return 0;
    }

    return 1;
}

static bool core_norm_vector(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes,
                             id<MTLBuffer> __strong *buf, uint64_t *inner) {
    if (!model_map || offset > model_size || bytes > model_size - offset) return false;
    *buf = ds4_gpu_wrap_model_range(model_map, model_size, offset, bytes, inner);
    return *buf != nil;
}

int ds4_gpu_core_rms_norm_residual_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *stream, const ds4_gpu_tensor *branch,
        const void *model_map, uint64_t model_size,
        uint64_t scale_offset, uint64_t alpha_offset, uint64_t beta_offset,
        uint32_t n, uint32_t rows, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t bytes = (uint64_t)rows * n * sizeof(float);
    const uint64_t vec_bytes = (uint64_t)n * sizeof(float);
    if (n == 0 || rows == 0 || !(eps > 0.0f) ||
        !out || !ds4_gpu_tensor_buffer(out) || ds4_gpu_tensor_bytes(out) < bytes ||
        !stream || !ds4_gpu_tensor_buffer(stream) || ds4_gpu_tensor_bytes(stream) < bytes ||
        !branch || !ds4_gpu_tensor_buffer(branch) || ds4_gpu_tensor_bytes(branch) < bytes) return 0;
    @autoreleasepool {
        id<MTLBuffer> scale = nil, alpha = nil, beta = nil;
        uint64_t scale_in = 0, alpha_in = 0, beta_in = 0;
        const bool has_scale = scale_offset != UINT64_MAX;
        if ((has_scale && !core_norm_vector(model_map, model_size, scale_offset, vec_bytes, &scale, &scale_in)) ||
            !core_norm_vector(model_map, model_size, alpha_offset, vec_bytes, &alpha, &alpha_in) ||
            !core_norm_vector(model_map, model_size, beta_offset, vec_bytes, &beta, &beta_in)) return 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_rms_norm_residual");
        if (!pipeline) return 0;
        const struct { uint32_t n, rows, has_scale; float eps; } args = { n, rows, has_scale ? 1u : 0u, eps };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(stream) offset:ds4_gpu_tensor_offset(stream) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(branch) offset:ds4_gpu_tensor_offset(branch) atIndex:3];
        [enc setBuffer:has_scale ? scale : alpha offset:has_scale ? scale_in : alpha_in atIndex:4];
        [enc setBuffer:alpha offset:alpha_in atIndex:5];
        [enc setBuffer:beta offset:beta_in atIndex:6];
        [enc setThreadgroupMemoryLength:8u * sizeof(float) atIndex:0];
        id<MTLComputePipelineState> pi = nil, pa = nil;
        if (rows <= 8u && !getenv("DS4_CORE_NORM_RESIDUAL_ONE_PASS")) {
            pi = ds4_gpu_get_pipeline("kernel_core_rms_norm_residual_inv");
            pa = ds4_gpu_get_pipeline("kernel_core_rms_norm_residual_apply");
            if (pi && pa && !g_core_norm_residual_inv)
                g_core_norm_residual_inv = ds4_gpu_tensor_alloc(8u * sizeof(float));
        }
        ds4_gpu_tensor *inv = g_core_norm_residual_inv;
        if (pi && pa && inv) {
            [enc setComputePipelineState:pi];
            [enc setBuffer:ds4_gpu_tensor_buffer(inv) offset:ds4_gpu_tensor_offset(inv) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(branch) offset:ds4_gpu_tensor_offset(branch) atIndex:2];
            [enc setBuffer:has_scale ? scale : alpha offset:has_scale ? scale_in : alpha_in atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:pa];
            [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(stream) offset:ds4_gpu_tensor_offset(stream) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(branch) offset:ds4_gpu_tensor_offset(branch) atIndex:3];
            [enc setBuffer:has_scale ? scale : alpha offset:has_scale ? scale_in : alpha_in atIndex:4];
            [enc setBuffer:alpha offset:alpha_in atIndex:5];
            [enc setBuffer:beta offset:beta_in atIndex:6];
            [enc setBuffer:ds4_gpu_tensor_buffer(inv) offset:ds4_gpu_tensor_offset(inv) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(n, rows, 1) threadsPerThreadgroup:MTLSizeMake(MIN(n, 256u), 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "core norm-preserving residual");
    }
}

int ds4_gpu_core_rms_norm_residual_norm_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *norm_out, const ds4_gpu_tensor *stream, const ds4_gpu_tensor *branch,
        const void *model_map, uint64_t model_size,
        uint64_t scale_offset, uint64_t alpha_offset, uint64_t beta_offset, uint64_t norm_offset,
        uint32_t n, uint32_t rows, float eps, float norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const NSUInteger nth = ds4_gpu_rms_norm_threads(n);
    const bool shape = rows >= 1u && rows <= 8u && (n & 3u) == 0 && nth >= 256u;
    id<MTLComputePipelineState> pipeline =
        shape && !ds4_gpu_store_bf16_wanted() &&
        !getenv("DS4_CORE_NORM_RESIDUAL_ONE_PASS") && !getenv("DS4_METAL_DISABLE_RESIDUAL_NORM_FUSED")
            ? ds4_gpu_get_pipeline("kernel_core_rms_norm_residual_norm") : nil;
    if (pipeline && nth > pipeline.maxTotalThreadsPerThreadgroup) pipeline = nil;
    if (!pipeline && shape && (g_test_flags & DS4_GPU_TEST_REQUIRE_RESIDUAL_NORM_FUSED) != 0u) {
        fprintf(stderr, "ds4: the fused residual and RMS norm was required and did not run\n");
        return 0;
    }
    if (!pipeline)
        return ds4_gpu_core_rms_norm_residual_tensor(out, stream, branch, model_map, model_size, scale_offset,
                                                     alpha_offset, beta_offset, n, rows, eps) &&
               ds4_gpu_rms_norm_weight_rows_tensor(norm_out, out, model_map, model_size, norm_offset, n, rows, norm_eps);
    const uint64_t bytes = (uint64_t)rows * n * sizeof(float);
    const uint64_t vec_bytes = (uint64_t)n * sizeof(float);
    if (rows == 0 || !(eps > 0.0f) ||
        !out || !ds4_gpu_tensor_buffer(out) || ds4_gpu_tensor_bytes(out) < bytes ||
        !norm_out || !ds4_gpu_tensor_buffer(norm_out) || ds4_gpu_tensor_bytes(norm_out) < bytes ||
        !stream || !ds4_gpu_tensor_buffer(stream) || ds4_gpu_tensor_bytes(stream) < bytes ||
        !branch || !ds4_gpu_tensor_buffer(branch) || ds4_gpu_tensor_bytes(branch) < bytes) return 0;
    @autoreleasepool {
        id<MTLBuffer> scale = nil, alpha = nil, beta = nil, norm_w = nil;
        uint64_t scale_in = 0, alpha_in = 0, beta_in = 0, norm_in = 0;
        const bool has_scale = scale_offset != UINT64_MAX;
        if ((has_scale && !core_norm_vector(model_map, model_size, scale_offset, vec_bytes, &scale, &scale_in)) ||
            !core_norm_vector(model_map, model_size, alpha_offset, vec_bytes, &alpha, &alpha_in) ||
            !core_norm_vector(model_map, model_size, beta_offset, vec_bytes, &beta, &beta_in) ||
            !core_norm_vector(model_map, model_size, norm_offset, vec_bytes, &norm_w, &norm_in)) return 0;
        const struct { uint32_t n, has_scale; float eps; int32_t ne00, ne00_t; float norm_eps; } args = {
            n, has_scale ? 1u : 0u, eps, (int32_t)n, (int32_t)(n / 4u), norm_eps };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(stream) offset:ds4_gpu_tensor_offset(stream) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(branch) offset:ds4_gpu_tensor_offset(branch) atIndex:3];
        [enc setBuffer:has_scale ? scale : alpha offset:has_scale ? scale_in : alpha_in atIndex:4];
        [enc setBuffer:alpha offset:alpha_in atIndex:5];
        [enc setBuffer:beta offset:beta_in atIndex:6];
        [enc setBuffer:norm_w offset:norm_in atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(norm_out) offset:ds4_gpu_tensor_offset(norm_out) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        static bool said;
        if (!said) {
            said = true;
            fprintf(stderr, "ds4: residual and the next RMS norm in one dispatch (%u wide, %u rows)\n", n, rows);
        }
        return ds4_gpu_finish_command_buffer(cb, owned, "core norm-preserving residual and RMS norm");
    }
}

int ds4_gpu_core_rms_norm_gate_rows_tensor(
        ds4_gpu_tensor *x, const ds4_gpu_tensor *gate, uint32_t rows, uint32_t n, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t bytes = (uint64_t)rows * n * sizeof(float);
    if (rows == 0 || n == 0 || n > 128u || !(eps > 0.0f) ||
        !x || !ds4_gpu_tensor_buffer(x) || ds4_gpu_tensor_bytes(x) < bytes ||
        !gate || !ds4_gpu_tensor_buffer(gate) || ds4_gpu_tensor_bytes(gate) < bytes) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_rms_norm_gate_rows");
        if (!pipeline) return 0;
        const struct { uint32_t rows, n; float eps; } args = { rows, n, eps };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate) offset:ds4_gpu_tensor_offset(gate) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "core row norm with gate");
    }
}

int ds4_gpu_core_qkv_rms_norm_kv_rope_fp8_store_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_weight_offset,
        uint32_t              q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t              kv_weight_offset,
        uint32_t              kv_n,
        ds4_gpu_tensor       *raw_cache,
        uint64_t              raw_cap,
        uint32_t              raw_row,
        uint32_t              n_rot,
        uint32_t              pos0,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        float                 eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q_out || !q || !kv_out || !kv || !raw_cache ||
        q_n == 0 || kv_n == 0 || (q_n & 3u) != 0 || (kv_n & 3u) != 0 ||
        n_rot > kv_n || (n_rot & 1u) != 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> qoutbuf = ds4_gpu_tensor_buffer(q_out);
        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv);
        id<MTLBuffer> kvoutbuf = ds4_gpu_tensor_buffer(kv_out);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_cache);

        const uint64_t q_row_bytes = (uint64_t)q_n * sizeof(float);
        const uint64_t kv_row_bytes = (uint64_t)kv_n * sizeof(float);
        const uint64_t raw_bytes = raw_cap * kv_row_bytes;
        if (!qbuf || !qoutbuf || !kvbuf || !kvoutbuf || !rawbuf ||
            ds4_gpu_tensor_bytes(q) < q_row_bytes ||
            ds4_gpu_tensor_bytes(q_out) < q_row_bytes ||
            ds4_gpu_tensor_bytes(kv) < kv_row_bytes ||
            ds4_gpu_tensor_bytes(kv_out) < kv_row_bytes ||
            ds4_gpu_tensor_bytes(raw_cache) < raw_bytes ||
            (uint64_t)raw_row >= raw_cap) {
            fprintf(stderr, "ds4: Metal fused q/kv norm RoPE store received undersized buffers\n");
            return 0;
        }
        if (q_weight_offset > model_size || q_row_bytes > model_size - q_weight_offset ||
            kv_weight_offset > model_size || kv_row_bytes > model_size - kv_weight_offset) {
            fprintf(stderr, "ds4: Metal fused q/kv norm RoPE store weight range is outside the mapped model\n");
            return 0;
        }

        uint64_t q_inner_offset = 0;
        uint64_t kv_inner_offset = 0;
        id<MTLBuffer> q_wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                          q_weight_offset, q_row_bytes,
                                                          &q_inner_offset);
        if (!q_wbuf) return 0;
        id<MTLBuffer> kv_wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                           kv_weight_offset, kv_row_bytes,
                                                           &kv_inner_offset);
        if (!kv_wbuf) return 0;

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_core_qkv_rms_norm_kv_rope_fp8_store_f32");
        if (!pipeline) return 0;

        ds4_gpu_qkv_rms_norm_args args = {
            .q_n = (int32_t)q_n,
            .q_n4 = (int32_t)(q_n / 4u),
            .kv_n = (int32_t)kv_n,
            .kv_n4 = (int32_t)(kv_n / 4u),
            .q_row_stride = q_row_bytes,
            .kv_row_stride = kv_row_bytes,
            .eps = eps,
        };
        ds4_gpu_rope_affine_pair_args rope = {
            .row_bytes = kv_row_bytes,
            .token_bytes = kv_row_bytes,
            .head_dim = (int32_t)kv_n,
            .n_dims = (int32_t)n_rot,
            .n_ctx_orig = (int32_t)n_ctx_orig,
            .inverse = 0,
            .pos0 = pos0,
            .pos_step = 1,
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
        };
        ds4_gpu_core_kv_fp8_store_args store = {
            .head_dim = (int32_t)kv_n,
            .n_rot = (int32_t)n_rot,
            .raw_row = (int32_t)raw_row,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBytes:&rope length:sizeof(rope) atIndex:1];
        [enc setBytes:&store length:sizeof(store) atIndex:2];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:3];
        [enc setBuffer:q_wbuf offset:(NSUInteger)q_inner_offset atIndex:4];
        [enc setBuffer:qoutbuf offset:ds4_gpu_tensor_offset(q_out) atIndex:5];
        [enc setBuffer:kvbuf offset:ds4_gpu_tensor_offset(kv) atIndex:6];
        [enc setBuffer:kv_wbuf offset:(NSUInteger)kv_inner_offset atIndex:7];
        [enc setBuffer:kvoutbuf offset:ds4_gpu_tensor_offset(kv_out) atIndex:8];
        [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(raw_cache) atIndex:9];
        [enc setThreadgroupMemoryLength:(32u + 64u) * sizeof(float) atIndex:0];
        const NSUInteger norm_threads = ds4_gpu_rms_norm_threads(q_n);
        const bool defer_kv = g_qkv_norm_defer_kv && !g_kv_task.pending;
        g_qkv_norm_defer_kv = 0;
        if (defer_kv) {
            args.tasks = 1u;
            [enc setBytes:&args length:sizeof(args) atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, defer_kv ? 1 : 2, 1)
             threadsPerThreadgroup:MTLSizeMake(norm_threads, 1, 1)];
        if (defer_kv) {
            g_kv_task.pending = 1;
            g_kv_task.kv = kvbuf; g_kv_task.kv_off = ds4_gpu_tensor_offset(kv);
            g_kv_task.kv_out = kvoutbuf; g_kv_task.kv_out_off = ds4_gpu_tensor_offset(kv_out);
            g_kv_task.kv_w = kv_wbuf; g_kv_task.kv_w_off = (NSUInteger)kv_inner_offset;
            g_kv_task.q = qbuf; g_kv_task.q_off = ds4_gpu_tensor_offset(q);
            g_kv_task.q_out = qoutbuf; g_kv_task.q_out_off = ds4_gpu_tensor_offset(q_out);
            g_kv_task.q_w = q_wbuf; g_kv_task.q_w_off = (NSUInteger)q_inner_offset;
            g_kv_task.raw = rawbuf; g_kv_task.raw_off = ds4_gpu_tensor_offset(raw_cache);
            g_kv_task.nargs = args;
            g_kv_task.nargs.tasks = 2u;
            g_kv_task.rope = rope;
            g_kv_task.store = store;
            g_kv_task.norm_threads = norm_threads;
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "fused q/kv norm RoPE store")) return 0;
    }

    return 1;
}
