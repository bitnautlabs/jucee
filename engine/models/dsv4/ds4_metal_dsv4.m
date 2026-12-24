static float ds4_gpu_negative_infinity(void) {
    union { uint32_t u; float f; } v = { 0xff800000u };
    return v.f;
}

typedef struct {
    ds4_gpu_rope_affine_pair_args rope;
    float    rms_eps;
    uint32_t pad0;
} ds4_gpu_comp_finalize_args;

typedef struct {
    int64_t ne00;
    int64_t ne01;
    int64_t ne02;
    int64_t ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t n_rot;
} ds4_gpu_dsv4_fp8_kv_quantize_args;

typedef struct {
    uint32_t width;
} ds4_gpu_dsv4_ratio4_shift_args;

typedef struct {
    uint32_t head_dim;
    uint32_t n_comp;
    uint32_t replay;
    uint32_t n_threads;
} ds4_gpu_dsv4_compressor_pack_ratio4_args;

typedef struct {
    int64_t  n_rows;
    uint32_t head_dim;
    uint32_t n_comp;
    uint32_t replay;
    uint32_t pad;
} ds4_gpu_dsv4_softmax_pool_ratio4_direct_args;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    int64_t  ne0;
    int64_t  ne1;
    uint64_t nb0;
    uint64_t nb1;
} ds4_gpu_dsv4_softmax_pool_args;

typedef struct {
    uint32_t width;
    uint32_t ratio;
    uint32_t pos0;
    uint32_t n_tokens;
} ds4_gpu_dsv4_compressor_score_ape_args;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    int64_t  ne10;
    int64_t  ne11;
    uint64_t nb10;
    uint64_t nb11;
    int64_t  ne0;
    int64_t  ne1;
    uint64_t nb0;
    uint64_t nb1;
    float    scale;
} ds4_gpu_dsv4_indexer_weighted_sum_args;

typedef struct {
    uint32_t n_comp;
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t pos0;
    uint32_t ratio;
    uint64_t q_token_stride;
    uint64_t q_head_stride;
    uint64_t weights_token_stride;
    uint64_t index_row_stride;
    uint64_t score_token_stride;
    float    scale;
} ds4_gpu_dsv4_indexer_scores_fused_args;

int ds4_gpu_add_tensor_tp_flag(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t              n,
        uint32_t              layer,
        uint32_t              gate) {
    const uint32_t slot = layer * DS4_GPU_TP_GATES_PER_LAYER + gate;
    const bool fold =
        g_initialized && g_batch_cb && g_tp_thread_running &&
        !g_tp_session_batch_mode && g_tp_flag_gates && g_tp_poll_gates &&
        !g_ssd_streaming_mode && g_tp_check_words != NULL &&
        slot < DS4_TP_POLL_MAX_SLOTS && g_tp_vec_bytes == (uint64_t)n * 4u &&
        out && a && b && n != 0 && (n % 256u) == 0u &&
        ds4_gpu_tensor_buffer(out) == g_tp_slab_buffer &&
        ds4_gpu_tensor_offset(out) ==
            (uint64_t)(g_tp_slab_buffer_off + g_tp_out_off + (uint64_t)slot * g_tp_vec_bytes) &&
        getenv("DS4_TP_DISABLE_FLAG_FOLD") == NULL;
    if (!fold) return ds4_gpu_add_tensor(out, a, b, n);
    if (!ds4_gpu_tp_fold_ctl_ready()) return ds4_gpu_add_tensor(out, a, b, n);
    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline("kernel_dsv4_add2_f32_tp_flag_checked");
    if (!pipeline) return ds4_gpu_add_tensor(out, a, b, n);
    id<MTLBuffer> abuf = ds4_gpu_tensor_buffer(a);
    id<MTLBuffer> bbuf = ds4_gpu_tensor_buffer(b);
    if (!abuf || !bbuf) return ds4_gpu_add_tensor(out, a, b, n);
    const uint32_t value = (uint32_t)(g_tp_seq + 1u);
    const uint32_t ntg = n / 256u;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&n length:sizeof(n) atIndex:0];
    [enc setBuffer:abuf offset:ds4_gpu_tensor_offset(a) atIndex:1];
    [enc setBuffer:bbuf offset:ds4_gpu_tensor_offset(b) atIndex:2];
    [enc setBuffer:g_tp_slab_buffer offset:ds4_gpu_tensor_offset(out) atIndex:3];
    [enc setBuffer:g_tp_slab_buffer
            offset:(NSUInteger)(g_tp_slab_buffer_off + g_tp_gpu_flags_off + (uint64_t)slot * 4u)
           atIndex:4];
    [enc setBuffer:g_tp_check_buffer offset:(NSUInteger)slot * 4u atIndex:5];
    [enc setBytes:&value length:sizeof(value) atIndex:6];
    [enc setBuffer:g_tp_fold_ctl offset:(NSUInteger)slot * 8u atIndex:7];
    [enc setBytes:&ntg length:sizeof(ntg) atIndex:8];
    [enc setThreadgroupMemoryLength:8 * sizeof(uint32_t) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    g_tp_flag_prepublished_seq = g_tp_seq + 1u;
    return 1;
}

int ds4_gpu_indexer_score_one_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_head,
        uint32_t                head_dim,
        float                   scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || !q || !weights || !index_comp ||
        n_comp == 0 || n_head == 0 || head_dim == 0) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
        const uint64_t weight_bytes = (uint64_t)n_head * sizeof(float);
        const uint64_t comp_bytes = (uint64_t)n_comp * head_dim * sizeof(float);
        const uint64_t score_bytes = (uint64_t)n_comp * sizeof(float);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> wbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> compbuf = ds4_gpu_tensor_buffer(index_comp);
        id<MTLBuffer> scorebuf = ds4_gpu_tensor_buffer(scores);
        if (!qbuf || !wbuf || !compbuf || !scorebuf ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(weights) < weight_bytes ||
            ds4_gpu_tensor_bytes(index_comp) < comp_bytes ||
            ds4_gpu_tensor_bytes(scores) < score_bytes) {
            fprintf(stderr, "ds4: Metal graph indexer score received undersized buffers\n");
            return 0;
        }

        if (n_head == 64 && head_dim == 128) {
            id<MTLComputePipelineState> direct_pipeline =
                ds4_gpu_hot_pipeline(g_dsv4_indexer_score_one_direct_pipeline,
                                        "kernel_dsv4_indexer_score_one_direct");
            if (!direct_pipeline) return 0;

            ds4_gpu_dsv4_indexer_scores_fused_args args = {
                .n_comp = n_comp,
                .n_tokens = 1,
                .n_head = n_head,
                .head_dim = head_dim,
                .pos0 = 0,
                .ratio = 4,
                .q_token_stride = (uint64_t)n_head * head_dim * sizeof(float),
                .q_head_stride = (uint64_t)head_dim * sizeof(float),
                .weights_token_stride = (uint64_t)n_head * sizeof(float),
                .index_row_stride = (uint64_t)head_dim * sizeof(float),
                .score_token_stride = (uint64_t)n_comp * sizeof(float),
                .scale = scale,
            };

            static id<MTLComputePipelineState> rows_pipeline;
            int rows_mode = getenv("DS4_METAL_DISABLE_DSV4_INDEXER_ROWS") ? 0 :
                            getenv("DS4_METAL_INDEXER_ROWS_CHECK") ? 2 : 1;
            if (rows_mode && !rows_pipeline)
                rows_pipeline = ds4_gpu_get_pipeline("kernel_dsv4_indexer_score_one_rows");
            if (!rows_pipeline) rows_mode = 0;
            const uint32_t rows_per_tg = 8u * 4u;

            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (rows_mode == 1) {
                [enc setComputePipelineState:rows_pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
                [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(weights) atIndex:2];
                [enc setBuffer:compbuf offset:ds4_gpu_tensor_offset(index_comp) atIndex:3];
                [enc setBuffer:scorebuf offset:ds4_gpu_tensor_offset(scores) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_comp + rows_per_tg - 1u) / rows_per_tg, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            } else {
                [enc setComputePipelineState:direct_pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
                [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(weights) atIndex:2];
                [enc setBuffer:compbuf offset:ds4_gpu_tensor_offset(index_comp) atIndex:3];
                [enc setBuffer:scorebuf offset:ds4_gpu_tensor_offset(scores) atIndex:4];
                [enc setThreadgroupMemoryLength:(128u + 4u) * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(n_comp, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            if (rows_mode == 2) {
                static const char *names[] = {
                    "kernel_dsv4_indexer_score_one_rows",
                };
                enum { NV = 1 };
                id<MTLBuffer> ref = [g_device newBufferWithLength:(NSUInteger)score_bytes
                                                          options:MTLResourceStorageModeShared];
                NSMutableArray<id<MTLBuffer>> *got = [NSMutableArray array];
                [enc setBuffer:ref offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_comp, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                for (int v = 0; v < NV; v++) {
                    id<MTLComputePipelineState> pv = ds4_gpu_get_pipeline(names[v]);
                    id<MTLBuffer> b = [g_device newBufferWithLength:(NSUInteger)score_bytes
                                                            options:MTLResourceStorageModeShared];
                    [got addObject:b];
                    [enc setComputePipelineState:pv];
                    [enc setBuffer:b offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((n_comp + rows_per_tg - 1u) / rows_per_tg, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }
                const uint32_t n = n_comp;
                [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    (void)done;
                    static uint64_t checks, mismatches[NV];
                    checks++;
                    const uint32_t *a = (const uint32_t *)[ref contents];
                    for (int v = 0; v < NV; v++) {
                        const uint32_t *b = (const uint32_t *)[got[v] contents];
                        uint32_t diff = 0;
                        for (uint32_t i = 0; i < n; i++) diff += a[i] != b[i];
                        if (diff) mismatches[v]++;
                    }
                    if ((checks % 64u) == 0u) {
                        fprintf(stderr, "ds4: indexer rows check after %llu calls, calls that differed:",
                                (unsigned long long)checks);
                        for (int v = 0; v < NV; v++)
                            fprintf(stderr, " %s=%llu", names[v] + 27, (unsigned long long)mismatches[v]);
                        fprintf(stderr, "\n");
                    }
                }];
            }
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "indexer direct score")) return 0;
            return 1;
        }

        const uint64_t head_score_bytes = (uint64_t)n_comp * n_head * sizeof(float);
        if (!ds4_gpu_ensure_scratch_buffer(&g_indexer_head_scores_buffer,
                                             &g_indexer_head_scores_bytes,
                                             (NSUInteger)head_score_bytes,
                                             "ds4_indexer_head_scores")) {
            return 0;
        }

        ds4_gpu_q8_0_matvec_args dot_args =
            ds4_gpu_make_f32_mv_args(head_dim, n_comp, n_head);
        ds4_gpu_mv_dispatch dot_dispatch =
            ds4_gpu_make_plain_mv_dispatch(head_dim, 1);
        dot_args.nr0 = dot_dispatch.nr0;
        id<MTLComputePipelineState> dot_pipeline =
            ds4_gpu_get_mul_mv_pipeline(dot_dispatch.function_name, dot_dispatch.nsg);
        if (!dot_pipeline) return 0;
        ds4_gpu_dsv4_indexer_weighted_sum_args sum_args = {
            .ne00 = (int64_t)n_comp,
            .ne01 = 1,
            .ne02 = (int64_t)n_head,
            .nb00 = sizeof(float),
            .nb01 = (uint64_t)n_comp * sizeof(float),
            .nb02 = (uint64_t)n_comp * sizeof(float),
            .ne10 = (int64_t)n_head,
            .ne11 = 1,
            .nb10 = sizeof(float),
            .nb11 = (uint64_t)n_head * sizeof(float),
            .ne0 = (int64_t)n_comp,
            .ne1 = 1,
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)n_comp * sizeof(float),
            .scale = scale,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:dot_pipeline];
        [enc setBytes:&dot_args length:sizeof(dot_args) atIndex:0];
        [enc setBuffer:compbuf offset:ds4_gpu_tensor_offset(index_comp) atIndex:1];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:2];
        [enc setBuffer:g_indexer_head_scores_buffer offset:0 atIndex:3];
        if (dot_dispatch.smem) {
            [enc setThreadgroupMemoryLength:dot_dispatch.smem atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_comp + (NSUInteger)dot_dispatch.nr0 - 1u) / (NSUInteger)dot_dispatch.nr0,
                                              n_head,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dot_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_dsv4_indexer_weighted_sum_pipeline];
        [enc setBytes:&sum_args length:sizeof(sum_args) atIndex:0];
        [enc setBuffer:g_indexer_head_scores_buffer offset:0 atIndex:1];
        [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(weights) atIndex:2];
        [enc setBuffer:scorebuf offset:ds4_gpu_tensor_offset(scores) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_comp + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "indexer score")) return 0;
    }

    return 1;
}

static int ds4_gpu_indexer_scores_batch_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || !q || !weights || !index_comp ||
        n_comp == 0 || n_tokens == 0 || n_head == 0 || head_dim == 0 || ratio == 0) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t q_bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
        const uint64_t weight_bytes = (uint64_t)n_tokens * n_head * sizeof(float);
        const uint64_t comp_bytes = (uint64_t)n_comp * head_dim * sizeof(float);
        const uint64_t score_bytes = (uint64_t)n_comp * n_tokens * sizeof(float);
        id<MTLBuffer> qbuf = ds4_gpu_tensor_buffer(q);
        id<MTLBuffer> wbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> compbuf = ds4_gpu_tensor_buffer(index_comp);
        id<MTLBuffer> scorebuf = ds4_gpu_tensor_buffer(scores);
        if (!qbuf || !wbuf || !compbuf || !scorebuf ||
            ds4_gpu_tensor_bytes(q) < q_bytes ||
            ds4_gpu_tensor_bytes(weights) < weight_bytes ||
            ds4_gpu_tensor_bytes(index_comp) < comp_bytes ||
            ds4_gpu_tensor_bytes(scores) < score_bytes) {
            fprintf(stderr, "ds4: Metal graph indexer prefill scores received undersized buffers\n");
            return 0;
        }
        if (head_dim != 128) {
            fprintf(stderr, "ds4: Metal fused DS4 indexer scores expect 128-wide rows\n");
            return 0;
        }
        const bool use_nax = ds4_gpu_mpp_available() && n_tokens >= 16u;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            use_nax ? "kernel_dsv4_indexer_scores_nax" :
            (g_quality_mode ? "kernel_dsv4_indexer_scores_tiled_f32"
                            : "kernel_dsv4_indexer_scores_tiled"));
        if (!pipeline) return 0;

        ds4_gpu_dsv4_indexer_scores_fused_args args = {
            .n_comp = n_comp,
            .n_tokens = n_tokens,
            .n_head = n_head,
            .head_dim = head_dim,
            .pos0 = pos0,
            .ratio = ratio,
            .q_token_stride = (uint64_t)n_head * head_dim * sizeof(float),
            .q_head_stride = (uint64_t)head_dim * sizeof(float),
            .weights_token_stride = (uint64_t)n_head * sizeof(float),
            .index_row_stride = (uint64_t)head_dim * sizeof(float),
            .score_token_stride = (uint64_t)n_comp * sizeof(float),
            .scale = scale,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:qbuf offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(weights) atIndex:2];
        [enc setBuffer:compbuf offset:ds4_gpu_tensor_offset(index_comp) atIndex:3];
        [enc setBuffer:scorebuf offset:ds4_gpu_tensor_offset(scores) atIndex:4];
        if (use_nax) {
            const NSUInteger q_shared = 2u * 32u * 32u;
            const NSUInteger k_shared = 32u * 128u;
            const NSUInteger dot_shared = 32u * 32u;
            [enc setThreadgroupMemoryLength:(q_shared + k_shared) * sizeof(uint16_t) +
                                            dot_shared * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_comp + 31u) / 32u,
                                                  ((NSUInteger)n_tokens + 15u) / 16u,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (g_quality_mode) {
            const NSUInteger q_shared = 8u * 128u;
            const NSUInteger k_shared = 32u * 128u;
            const NSUInteger dot_shared = 8u * 32u;
            [enc setThreadgroupMemoryLength:(q_shared + k_shared + dot_shared) * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_comp + 31u) / 32u,
                                                  ((NSUInteger)n_tokens + 7u) / 8u,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            const NSUInteger q_shared = 8u * 128u;
            const NSUInteger k_shared = 32u * 128u;
            const NSUInteger dot_shared = 8u * 32u;
            [enc setThreadgroupMemoryLength:(q_shared + k_shared) * sizeof(uint16_t) +
                                            dot_shared * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_comp + 31u) / 32u,
                                                  ((NSUInteger)n_tokens + 7u) / 8u,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "indexer prefill scores")) return 0;
    }

    return 1;
}

int ds4_gpu_indexer_scores_prefill_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale) {
    return ds4_gpu_indexer_scores_batch_tensor(scores,
                                                 q,
                                                 weights,
                                                 index_comp,
                                                 n_comp,
                                                 n_tokens,
                                                 0,
                                                 n_head,
                                                 head_dim,
                                                 ratio,
                                                 scale);
}

int ds4_gpu_indexer_scores_decode_batch_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale) {
    return ds4_gpu_indexer_scores_batch_tensor(scores,
                                                 q,
                                                 weights,
                                                 index_comp,
                                                 n_comp,
                                                 n_tokens,
                                                 pos0,
                                                 n_head,
                                                 head_dim,
                                                 ratio,
                                                 scale);
}

int ds4_gpu_matmul_f16_pair_compressor_store_tensor(
        ds4_gpu_tensor       *out_kv,
        ds4_gpu_tensor       *out_score,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_kv_offset,
        uint64_t                weight_score_offset,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                in_dim,
        uint32_t                width,
        const ds4_gpu_tensor *x,
        uint32_t                ratio,
        uint32_t                pos) {
    if (!g_initialized && !ds4_gpu_init()) return -1;
    if ((g_quality_mode ||
         (!ds4_gpu_device_name_contains("M3") &&
          !ds4_gpu_device_name_contains("M5"))) ||
        getenv("DS4_METAL_DISABLE_COMPRESSOR_PAIR_PROJ") != NULL ||
        getenv("DS4_METAL_DISABLE_COMPRESSOR_STORE_ONE") != NULL) {
        return 0;
    }
    if (!out_kv || !out_score || !state_kv || !state_score || !model_map || !x ||
        in_dim == 0 || width == 0 || ratio == 0 ||
        (ape_type != 0u && ape_type != 1u)) {
        return -1;
    }
    if (in_dim != 4096u ||
        (width != 256u && width != 512u && width != 1024u) ||
        (ratio != 4u && ratio != 128u)) {
        return 0;
    }

    @autoreleasepool {
        const uint32_t state_rows = ratio == 4u ? 2u * ratio : ratio;
        const uint64_t row_bytes = in_dim * sizeof(uint16_t);
        const uint64_t weight_bytes = row_bytes * width;
        const uint64_t out_bytes = (uint64_t)width * sizeof(float);
        const uint64_t state_bytes =
            (uint64_t)state_rows * width * sizeof(float);
        const uint64_t ape_elem = ape_type == 1u ? sizeof(uint16_t) : sizeof(float);
        const uint64_t ape_bytes = (uint64_t)ratio * width * ape_elem;
        if (weight_kv_offset > model_size ||
            weight_bytes > model_size - weight_kv_offset ||
            weight_score_offset > model_size ||
            weight_bytes > model_size - weight_score_offset ||
            ape_offset > model_size || ape_bytes > model_size - ape_offset) {
            return -1;
        }

        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outkvbuf = ds4_gpu_tensor_buffer(out_kv);
        id<MTLBuffer> outscorebuf = ds4_gpu_tensor_buffer(out_score);
        id<MTLBuffer> statekvbuf = ds4_gpu_tensor_buffer(state_kv);
        id<MTLBuffer> statescbuf = ds4_gpu_tensor_buffer(state_score);
        if (!xbuf || !outkvbuf || !outscorebuf || !statekvbuf || !statescbuf ||
            ds4_gpu_tensor_bytes(x) < in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out_kv) < out_bytes ||
            ds4_gpu_tensor_bytes(out_score) < out_bytes ||
            ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
            ds4_gpu_tensor_bytes(state_score) < state_bytes) {
            return -1;
        }

        uint64_t weight_kv_inner = 0;
        uint64_t weight_score_inner = 0;
        uint64_t ape_inner = 0;
        id<MTLBuffer> weightkvbuf = ds4_gpu_wrap_model_range(
            model_map, model_size, weight_kv_offset, weight_bytes,
            &weight_kv_inner);
        id<MTLBuffer> weightscorebuf = ds4_gpu_wrap_model_range(
            model_map, model_size, weight_score_offset, weight_bytes,
            &weight_score_inner);
        id<MTLBuffer> apebuf = ds4_gpu_wrap_model_range(
            model_map, model_size, ape_offset, ape_bytes, &ape_inner);
        if (!weightkvbuf || !weightscorebuf || !apebuf) return -1;

        ds4_gpu_f16_matvec_args mv_args =
            ds4_gpu_make_f16_mv_args(in_dim, width);
        ds4_gpu_mv_dispatch mv_dispatch =
            ds4_gpu_make_plain_mv_dispatch(in_dim, 0);
        if (ds4_gpu_use_compressor_pair_nr4() &&
            (width == 512u || width == 1024u) && in_dim >= 4096u) {
            mv_dispatch.nr0 = 4;
            mv_dispatch.smem = 32u * 4u * sizeof(float);
        }
        mv_args.nr0 = mv_dispatch.nr0;
        ds4_gpu_compressor_store_one_args store_args = {
            .width = width,
            .ratio = ratio,
            .pos = pos,
            .ape_type = ape_type,
        };
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(
            "kernel_mul_mv_f16_f32_pair_compressor_store_4",
            mv_dispatch.nsg);
        if (!pipeline) return -1;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return -1;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBytes:&store_args length:sizeof(store_args) atIndex:1];
        [enc setBuffer:weightkvbuf offset:(NSUInteger)weight_kv_inner atIndex:2];
        [enc setBuffer:weightscorebuf offset:(NSUInteger)weight_score_inner atIndex:3];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:4];
        [enc setBuffer:outkvbuf offset:ds4_gpu_tensor_offset(out_kv) atIndex:5];
        [enc setBuffer:outscorebuf offset:ds4_gpu_tensor_offset(out_score) atIndex:6];
        [enc setBuffer:apebuf offset:(NSUInteger)ape_inner atIndex:7];
        [enc setBuffer:statekvbuf offset:ds4_gpu_tensor_offset(state_kv) atIndex:8];
        [enc setBuffer:statescbuf offset:ds4_gpu_tensor_offset(state_score) atIndex:9];
        if (mv_dispatch.smem) {
            [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(
                ((NSUInteger)width + (NSUInteger)mv_dispatch.nr0 - 1u) /
                    (NSUInteger)mv_dispatch.nr0,
                1,
                1)
             threadsPerThreadgroup:MTLSizeMake(
                32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "F16 paired matvec compressor state store")) {
            return -1;
        }
    }

    return 1;
}

int ds4_gpu_matmul_f16_quad_compressor_store_tensor(
        ds4_gpu_tensor       *out0_kv,
        ds4_gpu_tensor       *out0_score,
        ds4_gpu_tensor       *out1_kv,
        ds4_gpu_tensor       *out1_score,
        ds4_gpu_tensor       *state0_kv,
        ds4_gpu_tensor       *state0_score,
        ds4_gpu_tensor       *state1_kv,
        ds4_gpu_tensor       *state1_score,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_kv_offset,
        uint64_t              weight0_score_offset,
        uint64_t              weight1_kv_offset,
        uint64_t              weight1_score_offset,
        uint64_t              ape0_offset,
        uint32_t              ape0_type,
        uint64_t              ape1_offset,
        uint32_t              ape1_type,
        uint64_t              in_dim,
        uint32_t              width0,
        uint32_t              width1,
        const ds4_gpu_tensor *x,
        uint32_t              ratio,
        uint32_t              pos) {
    if (!g_initialized && !ds4_gpu_init()) return -1;
    if (!out0_kv || !out0_score || !out1_kv || !out1_score ||
        !state0_kv || !state0_score || !state1_kv || !state1_score ||
        !model_map || !x ||
        (ape0_type != 0u && ape0_type != 1u) ||
        (ape1_type != 0u && ape1_type != 1u)) {
        return -1;
    }
    if (in_dim != 4096u ||
        (width0 != 512u && width0 != 1024u) ||
        width1 != 256u || ratio != 4u) {
        return 0;
    }

    @autoreleasepool {
        const uint32_t state_rows = 2u * ratio;
        const uint64_t row_bytes = in_dim * sizeof(uint16_t);
        const uint64_t weight0_bytes = row_bytes * width0;
        const uint64_t weight1_bytes = row_bytes * width1;
        const uint64_t ape0_elem = ape0_type == 1u ? sizeof(uint16_t) : sizeof(float);
        const uint64_t ape1_elem = ape1_type == 1u ? sizeof(uint16_t) : sizeof(float);
        const uint64_t ape0_bytes = (uint64_t)ratio * width0 * ape0_elem;
        const uint64_t ape1_bytes = (uint64_t)ratio * width1 * ape1_elem;
        if (weight0_kv_offset > model_size || weight0_bytes > model_size - weight0_kv_offset ||
            weight0_score_offset > model_size || weight0_bytes > model_size - weight0_score_offset ||
            weight1_kv_offset > model_size || weight1_bytes > model_size - weight1_kv_offset ||
            weight1_score_offset > model_size || weight1_bytes > model_size - weight1_score_offset ||
            ape0_offset > model_size || ape0_bytes > model_size - ape0_offset ||
            ape1_offset > model_size || ape1_bytes > model_size - ape1_offset) {
            return -1;
        }

        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> out0kvbuf = ds4_gpu_tensor_buffer(out0_kv);
        id<MTLBuffer> out0scbuf = ds4_gpu_tensor_buffer(out0_score);
        id<MTLBuffer> out1kvbuf = ds4_gpu_tensor_buffer(out1_kv);
        id<MTLBuffer> out1scbuf = ds4_gpu_tensor_buffer(out1_score);
        id<MTLBuffer> state0kvbuf = ds4_gpu_tensor_buffer(state0_kv);
        id<MTLBuffer> state0scbuf = ds4_gpu_tensor_buffer(state0_score);
        id<MTLBuffer> state1kvbuf = ds4_gpu_tensor_buffer(state1_kv);
        id<MTLBuffer> state1scbuf = ds4_gpu_tensor_buffer(state1_score);
        if (!xbuf || !out0kvbuf || !out0scbuf || !out1kvbuf || !out1scbuf ||
            !state0kvbuf || !state0scbuf || !state1kvbuf || !state1scbuf ||
            ds4_gpu_tensor_bytes(x) < in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out0_kv) < (uint64_t)width0 * sizeof(float) ||
            ds4_gpu_tensor_bytes(out0_score) < (uint64_t)width0 * sizeof(float) ||
            ds4_gpu_tensor_bytes(out1_kv) < (uint64_t)width1 * sizeof(float) ||
            ds4_gpu_tensor_bytes(out1_score) < (uint64_t)width1 * sizeof(float) ||
            ds4_gpu_tensor_bytes(state0_kv) < (uint64_t)state_rows * width0 * sizeof(float) ||
            ds4_gpu_tensor_bytes(state0_score) < (uint64_t)state_rows * width0 * sizeof(float) ||
            ds4_gpu_tensor_bytes(state1_kv) < (uint64_t)state_rows * width1 * sizeof(float) ||
            ds4_gpu_tensor_bytes(state1_score) < (uint64_t)state_rows * width1 * sizeof(float)) {
            return -1;
        }

        uint64_t w0kv_inner = 0, w0sc_inner = 0, w1kv_inner = 0, w1sc_inner = 0;
        uint64_t ape0_inner = 0, ape1_inner = 0;
        id<MTLBuffer> w0kvbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight0_kv_offset, weight0_bytes, &w0kv_inner);
        id<MTLBuffer> w0scbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight0_score_offset, weight0_bytes, &w0sc_inner);
        id<MTLBuffer> w1kvbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight1_kv_offset, weight1_bytes, &w1kv_inner);
        id<MTLBuffer> w1scbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight1_score_offset, weight1_bytes, &w1sc_inner);
        id<MTLBuffer> ape0buf = ds4_gpu_wrap_model_range(model_map, model_size, ape0_offset, ape0_bytes, &ape0_inner);
        id<MTLBuffer> ape1buf = ds4_gpu_wrap_model_range(model_map, model_size, ape1_offset, ape1_bytes, &ape1_inner);
        if (!w0kvbuf || !w0scbuf || !w1kvbuf || !w1scbuf || !ape0buf || !ape1buf) return -1;

        ds4_gpu_f16_matvec_args mv_args = ds4_gpu_make_f16_mv_args(in_dim, width0);
        mv_args.nr0 = 2;
        ds4_gpu_compressor_store_one_args store0_args = {
            .width = width0,
            .ratio = ratio,
            .pos = pos,
            .ape_type = ape0_type,
        };
        ds4_gpu_compressor_store_one_args store1_args = {
            .width = width1,
            .ratio = ratio,
            .pos = pos,
            .ape_type = ape1_type,
        };
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(
            "kernel_mul_mv_f16_f32_quad_compressor_store_4", 8);
        if (!pipeline) return -1;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return -1;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBytes:&store0_args length:sizeof(store0_args) atIndex:1];
        [enc setBytes:&store1_args length:sizeof(store1_args) atIndex:2];
        [enc setBuffer:w0kvbuf offset:(NSUInteger)w0kv_inner atIndex:3];
        [enc setBuffer:w0scbuf offset:(NSUInteger)w0sc_inner atIndex:4];
        [enc setBuffer:w1kvbuf offset:(NSUInteger)w1kv_inner atIndex:5];
        [enc setBuffer:w1scbuf offset:(NSUInteger)w1sc_inner atIndex:6];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:7];
        [enc setBuffer:out0kvbuf offset:ds4_gpu_tensor_offset(out0_kv) atIndex:8];
        [enc setBuffer:out0scbuf offset:ds4_gpu_tensor_offset(out0_score) atIndex:9];
        [enc setBuffer:out1kvbuf offset:(NSUInteger)ds4_gpu_tensor_offset(out1_kv) atIndex:10];
        [enc setBuffer:out1scbuf offset:(NSUInteger)ds4_gpu_tensor_offset(out1_score) atIndex:11];
        [enc setBuffer:ape0buf offset:(NSUInteger)ape0_inner atIndex:12];
        [enc setBuffer:ape1buf offset:(NSUInteger)ape1_inner atIndex:13];
        [enc setBuffer:state0kvbuf offset:ds4_gpu_tensor_offset(state0_kv) atIndex:14];
        [enc setBuffer:state0scbuf offset:ds4_gpu_tensor_offset(state0_score) atIndex:15];
        [enc setBuffer:state1kvbuf offset:ds4_gpu_tensor_offset(state1_kv) atIndex:16];
        [enc setBuffer:state1scbuf offset:ds4_gpu_tensor_offset(state1_score) atIndex:17];
        [enc setThreadgroupMemoryLength:32u * 2u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(
                ((NSUInteger)width0 + (NSUInteger)width1 + 1u) / 2u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "F16 quad matvec compressor state store")) {
            return -1;
        }
    }

    return 1;
}

/* layer: own: V4's compressor: its compressed row's finalize */
int ds4_gpu_dsv4_comp_row_finalize_tensor(
        ds4_gpu_tensor       *attn_stage,
        ds4_gpu_tensor       *attn_cache,
        uint32_t              attn_comp_row,
        uint64_t              attn_norm_offset,
        ds4_gpu_tensor       *index_cache,
        uint32_t              index_comp_row,
        uint64_t              index_norm_offset,
        ds4_gpu_tensor       *attn_state_kv,
        ds4_gpu_tensor       *attn_state_score,
        ds4_gpu_tensor       *index_state_kv,
        ds4_gpu_tensor       *index_state_score,
        const void           *model_map,
        uint64_t              model_size,
        uint32_t              pos,
        uint32_t              n_rot,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        float                 rms_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!attn_stage || !attn_cache || !index_cache || !model_map) return 0;

    @autoreleasepool {
        const uint64_t attn_norm_bytes = 512u * sizeof(float);
        const uint64_t index_norm_bytes = 128u * sizeof(float);
        if (attn_norm_offset > model_size ||
            attn_norm_bytes > model_size - attn_norm_offset ||
            index_norm_offset > model_size ||
            index_norm_bytes > model_size - index_norm_offset) {
            return 0;
        }
        if (!attn_state_kv || !attn_state_score || !index_state_kv ||
            !index_state_score) return 0;
        if (ds4_gpu_tensor_bytes(attn_state_kv) < 8u * 1024u * sizeof(float) ||
            ds4_gpu_tensor_bytes(attn_state_score) < 8u * 1024u * sizeof(float) ||
            ds4_gpu_tensor_bytes(index_state_kv) < 8u * 256u * sizeof(float) ||
            ds4_gpu_tensor_bytes(index_state_score) < 8u * 256u * sizeof(float)) {
            return 0;
        }
        if (ds4_gpu_tensor_bytes(attn_stage) < 512u * sizeof(float) ||
            ds4_gpu_tensor_bytes(index_cache) <
                ((uint64_t)index_comp_row + 1u) * 128u * sizeof(float) ||
            ds4_gpu_tensor_bytes(attn_cache) <
                ((uint64_t)attn_comp_row + 1u) * 512u * sizeof(uint16_t)) {
            return 0;
        }

        uint64_t attn_norm_inner = 0, index_norm_inner = 0;
        id<MTLBuffer> anbuf = ds4_gpu_wrap_model_range(
            model_map, model_size, attn_norm_offset, attn_norm_bytes, &attn_norm_inner);
        id<MTLBuffer> inbuf = ds4_gpu_wrap_model_range(
            model_map, model_size, index_norm_offset, index_norm_bytes, &index_norm_inner);
        if (!anbuf || !inbuf) return 0;

        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_dsv4_comp_row_finalize_f32");
        if (!pipeline) return 0;

        ds4_gpu_comp_finalize_args fin_args = {
            .rope = {
                .row_bytes = 0,
                .token_bytes = 0,
                .head_dim = 0,
                .n_dims = (int32_t)n_rot,
                .n_ctx_orig = (int32_t)n_ctx_orig,
                .inverse = 0,
                .pos0 = pos,
                .pos_step = 0,
                .freq_base = freq_base,
                .freq_scale = freq_scale,
                .ext_factor = ext_factor,
                .attn_factor = attn_factor,
                .beta_fast = beta_fast,
                .beta_slow = beta_slow,
            },
            .rms_eps = rms_eps,
            .pad0 = 0,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&fin_args length:sizeof(fin_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(attn_stage)
                offset:ds4_gpu_tensor_offset(attn_stage) atIndex:1];
        [enc setBuffer:anbuf offset:(NSUInteger)attn_norm_inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(attn_cache)
                offset:ds4_gpu_tensor_offset(attn_cache) +
                        (NSUInteger)attn_comp_row * 512u * sizeof(uint16_t) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(index_cache)
                offset:ds4_gpu_tensor_offset(index_cache) +
                        (NSUInteger)index_comp_row * 128u * sizeof(float) atIndex:4];
        [enc setBuffer:inbuf offset:(NSUInteger)index_norm_inner atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(attn_state_kv)
                offset:ds4_gpu_tensor_offset(attn_state_kv) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(attn_state_score)
                offset:ds4_gpu_tensor_offset(attn_state_score) atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(index_state_kv)
                offset:ds4_gpu_tensor_offset(index_state_kv) atIndex:8];
        [enc setBuffer:ds4_gpu_tensor_buffer(index_state_score)
                offset:ds4_gpu_tensor_offset(index_state_score) atIndex:9];
        [enc setThreadgroupMemoryLength:256u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(2u + (4u * 1024u + 4u * 256u + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "compressor row finalize")) {
            return 0;
        }
    }

    return 1;
}

int ds4_gpu_dsv4_fp8_kv_quantize_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          head_dim,
        uint32_t          n_rot) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tok == 0 || head_dim == 0 || n_rot > head_dim) return 0;
    if (n_rot == head_dim) return 1;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const uint64_t bytes = (uint64_t)n_tok * head_dim * sizeof(float);
        if (!xbuf || ds4_gpu_tensor_bytes(x) < bytes) {
            fprintf(stderr, "ds4: Metal DSV4 FP8 KV quantize received undersized activation buffer\n");
            return 0;
        }

        ds4_gpu_dsv4_fp8_kv_quantize_args args = {
            .ne00 = head_dim,
            .ne01 = n_tok,
            .ne02 = 1,
            .ne03 = 1,
            .nb00 = sizeof(float),
            .nb01 = (uint64_t)head_dim * sizeof(float),
            .nb02 = (uint64_t)n_tok * head_dim * sizeof(float),
            .nb03 = (uint64_t)n_tok * head_dim * sizeof(float),
            .nb0 = sizeof(float),
            .nb1 = (uint64_t)head_dim * sizeof(float),
            .nb2 = (uint64_t)n_tok * head_dim * sizeof(float),
            .nb3 = (uint64_t)n_tok * head_dim * sizeof(float),
            .n_rot = (int32_t)n_rot,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        static int row_kernel = -1;
        if (row_kernel < 0) row_kernel = getenv("DS4_METAL_FP8_KV_ROW_KERNEL") != NULL;
        id<MTLComputePipelineState> blocks_pso =
            !row_kernel && (head_dim % 64u) == 0 && ((head_dim - n_rot) % 64u) == 0 ?
                ds4_gpu_get_pipeline("kernel_dsv4_fp8_kv_quantize_blocks_f32") : nil;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:blocks_pso ? blocks_pso : g_dsv4_fp8_kv_quantize_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setThreadgroupMemoryLength:64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(blocks_pso ? head_dim / 64u : n_tok, blocks_pso ? n_tok : 1u, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "DSV4 FP8 KV quantize")) return 0;
    }

    return 1;
}

int ds4_gpu_kv_rope_fp8_fuse_available(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_dsv4_kv_rope_fp8_store_pipeline == nil) return 0;
    if (g_rope_tail_inplace_pair_affine_pipeline == nil) return 0;
    if (getenv("DS4_METAL_DISABLE_INPLACE_ROPE_PAIR") != NULL) return 0;
    if (getenv("DS4_METAL_DISABLE_AFFINE_ROPE_PAIR") != NULL) return 0;
    if (!ds4_gpu_device_name_contains("M3") && !ds4_gpu_device_name_contains("M5")) return 0;
    return 1;
}

int ds4_gpu_kv_rope_fp8_store_raw_tensor(
        ds4_gpu_tensor *kv,
        ds4_gpu_tensor *raw_cache,
        uint32_t          raw_cap,
        uint32_t          row,
        uint32_t          head_dim,
        uint32_t          n_rot,
        uint32_t          pos0,
        uint32_t          n_ctx_orig,
        bool              inverse,
        float             freq_base,
        float             freq_scale,
        float             ext_factor,
        float             attn_factor,
        float             beta_fast,
        float             beta_slow) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kv || !raw_cache || raw_cap == 0 || row >= raw_cap || head_dim == 0 ||
        n_rot > head_dim || (n_rot & 1u) != 0 || raw_cap > INT32_MAX ||
        g_dsv4_kv_rope_fp8_store_pipeline == nil) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_cache);
        const uint64_t kv_bytes = (uint64_t)head_dim * sizeof(float);
        const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
        if (!kvbuf || !rawbuf ||
            ds4_gpu_tensor_bytes(kv) < kv_bytes ||
            ds4_gpu_tensor_bytes(raw_cache) < raw_bytes) {
            fprintf(stderr, "ds4: Metal fused KV RoPE/FP8 store received undersized buffers\n");
            return 0;
        }

        ds4_gpu_core_kv_fp8_store_args args = {
            .head_dim = (int32_t)head_dim,
            .n_rot = (int32_t)n_rot,
            .raw_row = (int32_t)row,
        };
        const uint64_t row_bytes = (uint64_t)head_dim * sizeof(float);
        ds4_gpu_rope_affine_pair_args rope = {
            .row_bytes = row_bytes,
            .token_bytes = row_bytes,
            .head_dim = (int32_t)head_dim,
            .n_dims = (int32_t)n_rot,
            .n_ctx_orig = (int32_t)n_ctx_orig,
            .inverse = inverse ? 1 : 0,
            .pos0 = pos0,
            .pos_step = 1,
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_dsv4_kv_rope_fp8_store_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBytes:&rope length:sizeof(rope) atIndex:1];
        [enc setBuffer:kvbuf offset:ds4_gpu_tensor_offset(kv) atIndex:2];
        [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(raw_cache) atIndex:3];
        [enc setThreadgroupMemoryLength:64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "KV RoPE/FP8 store fused")) return 0;
    }

    return 1;
}

int ds4_gpu_kv_fp8_store_raw_tensor(
        ds4_gpu_tensor *kv,
        ds4_gpu_tensor *raw_cache,
        uint32_t          raw_cap,
        uint32_t          row,
        uint32_t          head_dim,
        uint32_t          n_rot) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kv || !raw_cache || raw_cap == 0 || row >= raw_cap || head_dim == 0 ||
        n_rot > head_dim || raw_cap > INT32_MAX) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw_cache);
        const uint64_t kv_bytes = (uint64_t)head_dim * sizeof(float);
        const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
        if (!kvbuf || !rawbuf ||
            ds4_gpu_tensor_bytes(kv) < kv_bytes ||
            ds4_gpu_tensor_bytes(raw_cache) < raw_bytes) {
            fprintf(stderr, "ds4: Metal fused KV FP8/raw-store received undersized buffers\n");
            return 0;
        }

        ds4_gpu_core_kv_fp8_store_args args = {
            .head_dim = (int32_t)head_dim,
            .n_rot = (int32_t)n_rot,
            .raw_row = (int32_t)row,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_dsv4_kv_fp8_store_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:kvbuf offset:ds4_gpu_tensor_offset(kv) atIndex:1];
        [enc setBuffer:rawbuf offset:ds4_gpu_tensor_offset(raw_cache) atIndex:2];
        [enc setThreadgroupMemoryLength:64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "KV FP8/raw-store fused")) return 0;
    }

    return 1;
}

static int ds4_gpu_encode_compressor_score_with_ape(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        score_src,
        NSUInteger           score_src_offset,
        id<MTLBuffer>        score_dst,
        NSUInteger           score_dst_offset,
        id<MTLBuffer>        apebuf,
        NSUInteger           ape_offset,
        uint32_t             ape_type,
        uint32_t             width,
        uint32_t             ratio,
        uint32_t             pos0,
        uint32_t             n_tokens) {
    if (!cb || !score_src || !score_dst || !apebuf ||
        width == 0 || ratio == 0 || n_tokens == 0 ||
        (ape_type != 0u && ape_type != 1u)) {
        return 0;
    }

    const uint64_t total_elems64 = (uint64_t)n_tokens * width;
    if (total_elems64 > UINT32_MAX) {
        fprintf(stderr, "ds4: Metal compressor APE add received too many elements\n");
        return 0;
    }
    const uint32_t total_elems = (uint32_t)total_elems64;

    const bool use_fused =
        ds4_gpu_device_name_contains("M3") &&
        getenv("DS4_METAL_DISABLE_COMPRESSOR_APE_ADD") == NULL;
    if (use_fused) {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            ape_type == 1u ? "kernel_dsv4_compressor_score_ape_f16"
                           : "kernel_dsv4_compressor_score_ape_f32");
        if (pipeline) {
            ds4_gpu_dsv4_compressor_score_ape_args args = {
                .width = width,
                .ratio = ratio,
                .pos0 = pos0,
                .n_tokens = n_tokens,
            };
            NSUInteger nth = pipeline.maxTotalThreadsPerThreadgroup;
            if (nth > 256u) nth = 256u;
            if (nth == 0) return 0;

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:score_src offset:score_src_offset atIndex:1];
            [enc setBuffer:apebuf offset:ape_offset atIndex:2];
            [enc setBuffer:score_dst offset:score_dst_offset atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(
                    ((NSUInteger)total_elems + nth - 1u) / nth, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            return 1;
        }
    }

    const NSUInteger scratch_bytes = (NSUInteger)total_elems * sizeof(float);
    if (!ds4_gpu_ensure_scratch_buffer(&g_compressor_store_ape_buffer,
                                         &g_compressor_store_ape_bytes,
                                         scratch_bytes,
                                         "ds4_compressor_store_ape")) {
        return 0;
    }

    if (!ds4_gpu_encode_cpy_ape_tile_rows(cb, apebuf, ape_offset, ape_type,
                                          g_compressor_store_ape_buffer,
                                          width, ratio, pos0, n_tokens)) {
        return 0;
    }

    return ds4_gpu_encode_add_f32_1d(cb,
                                       score_src,
                                       score_src_offset,
                                       g_compressor_store_ape_buffer,
                                       0,
                                       score_dst,
                                       score_dst_offset,
                                       total_elems);
}

static int ds4_gpu_encode_compressor_set_rows_projected(
        id<MTLCommandBuffer> cb,
        ds4_gpu_tensor    *state_kv,
        ds4_gpu_tensor    *state_score,
        id<MTLBuffer>        kvbuf,
        NSUInteger           kv_offset,
        id<MTLBuffer>        scorebuf,
        NSUInteger           score_offset,
        id<MTLBuffer>        apebuf,
        NSUInteger           ape_offset,
        uint32_t             ape_type,
        uint32_t             width,
        uint32_t             ratio,
        uint32_t             pos0,
        const int32_t       *rows,
        uint32_t             n_rows,
        uint32_t             state_rows) {
    if (!cb || !state_kv || !state_score || !kvbuf || !scorebuf ||
        !apebuf || !rows || width == 0 || n_rows == 0 || state_rows == 0) {
        return 0;
    }

    const NSUInteger score_scratch_bytes = (NSUInteger)n_rows * width * sizeof(float);
    if (!ds4_gpu_ensure_scratch_buffer(&g_compressor_store_score_buffer,
                                         &g_compressor_store_score_bytes,
                                         score_scratch_bytes,
                                         "ds4_compressor_store_score")) {
        return 0;
    }

    return ds4_gpu_encode_compressor_score_with_ape(cb,
                                                      scorebuf,
                                                      score_offset,
                                                      g_compressor_store_score_buffer,
                                                      0,
                                                      apebuf,
                                                      ape_offset,
                                                      ape_type,
                                                      width,
                                                      ratio,
                                                      pos0,
                                                      n_rows) &&
           ds4_gpu_encode_set_rows_f32_i32(cb,
                                             state_kv,
                                             kvbuf,
                                             kv_offset,
                                             rows,
                                             n_rows,
                                             state_rows,
                                             width) &&
           ds4_gpu_encode_set_rows_f32_i32(cb,
                                             state_score,
                                             g_compressor_store_score_buffer,
                                             0,
                                             rows,
                                             n_rows,
                                             state_rows,
                                             width);
}

static int ds4_gpu_compressor_store_one_tensor(
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                width,
        uint32_t                ratio,
        uint32_t                pos) {
    if (!kv || !sc || !state_kv || !state_score || !model_map ||
        width == 0 || ratio == 0 || (ape_type != 0u && ape_type != 1u)) {
        return 0;
    }

    id<MTLComputePipelineState> pipeline =
        ds4_gpu_hot_pipeline(g_dsv4_compressor_store_one_pipeline,
                                "kernel_dsv4_compressor_store_one");
    if (!pipeline) return 0;

    const uint32_t state_rows = ratio == 4u ? 2u * ratio : ratio;
    const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
    const uint64_t row_bytes = (uint64_t)width * sizeof(float);
    const uint64_t state_bytes = (uint64_t)state_rows * row_bytes;
    const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;
    if (ape_offset > model_size || ape_bytes > model_size - ape_offset ||
        ds4_gpu_tensor_bytes(kv) < row_bytes ||
        ds4_gpu_tensor_bytes(sc) < row_bytes ||
        ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
        ds4_gpu_tensor_bytes(state_score) < state_bytes) {
        return 0;
    }

    uint64_t ape_inner = 0;
    id<MTLBuffer> apebuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                       ape_offset, ape_bytes,
                                                       &ape_inner);
    id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv);
    id<MTLBuffer> scbuf = ds4_gpu_tensor_buffer(sc);
    id<MTLBuffer> statekvbuf = ds4_gpu_tensor_buffer(state_kv);
    id<MTLBuffer> statescbuf = ds4_gpu_tensor_buffer(state_score);
    if (!apebuf || !kvbuf || !scbuf || !statekvbuf || !statescbuf) return 0;

    ds4_gpu_compressor_store_one_args args = {
        .width = width,
        .ratio = ratio,
        .pos = pos,
        .ape_type = ape_type,
    };

    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    if (!cb) return 0;

    const NSUInteger nth = 256u;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:kvbuf offset:ds4_gpu_tensor_offset(kv) atIndex:1];
    [enc setBuffer:scbuf offset:ds4_gpu_tensor_offset(sc) atIndex:2];
    [enc setBuffer:apebuf offset:(NSUInteger)ape_inner atIndex:3];
    [enc setBuffer:statekvbuf offset:ds4_gpu_tensor_offset(state_kv) atIndex:4];
    [enc setBuffer:statescbuf offset:ds4_gpu_tensor_offset(state_score) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)width + nth - 1u) / nth, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return ds4_gpu_finish_command_buffer(cb, owned, "compressor one-row store");
}

static ds4_gpu_bin_args ds4_gpu_make_bin_contiguous_3d_args(
        uint32_t cols,
        uint32_t rows,
        uint32_t planes) {
    const uint64_t row_bytes = (uint64_t)cols * sizeof(float);
    const uint64_t plane_bytes = (uint64_t)rows * row_bytes;
    return (ds4_gpu_bin_args) {
        .ne00 = (int32_t)cols,
        .ne01 = (int32_t)rows,
        .ne02 = (int32_t)planes,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = row_bytes,
        .nb02 = plane_bytes,
        .nb03 = (uint64_t)planes * plane_bytes,
        .ne10 = (int32_t)cols,
        .ne11 = (int32_t)rows,
        .ne12 = (int32_t)planes,
        .ne13 = 1,
        .nb10 = sizeof(float),
        .nb11 = row_bytes,
        .nb12 = plane_bytes,
        .nb13 = (uint64_t)planes * plane_bytes,
        .ne0 = (int32_t)cols,
        .ne1 = (int32_t)rows,
        .ne2 = (int32_t)planes,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = row_bytes,
        .nb2 = plane_bytes,
        .nb3 = (uint64_t)planes * plane_bytes,
        .offs = 0,
        .o1 = { 0 },
    };
}

static int ds4_gpu_ensure_compressor_pool_ggml_scratch(
        uint32_t n_rows,
        uint32_t head_dim) {
    const uint64_t pack_elems = (uint64_t)n_rows * head_dim;
    if (n_rows == 0u || head_dim == 0u ||
        pack_elems > NSUIntegerMax / sizeof(float)) {
        return 0;
    }
    const NSUInteger pack_bytes =
        (NSUInteger)pack_elems * sizeof(float);
    return
        ds4_gpu_ensure_scratch_buffer(&g_compressor_pool_product_buffer,
                                       &g_compressor_pool_product_bytes,
                                       pack_bytes,
                                       "ds4_compressor_pool_product") &&
        ds4_gpu_ensure_scratch_buffer(&g_compressor_pool_score_cont_buffer,
                                       &g_compressor_pool_score_cont_bytes,
                                       pack_bytes,
                                       "ds4_compressor_pool_score_cont") &&
        ds4_gpu_ensure_scratch_buffer(&g_compressor_pool_softmax_buffer,
                                       &g_compressor_pool_softmax_bytes,
                                       pack_bytes,
                                       "ds4_compressor_pool_softmax");
}

static int ds4_gpu_encode_dsv4_softmax_pool_one_comp_ggml_reduce(
        id<MTLCommandBuffer> cb,
        ds4_gpu_tensor    *out,
        uint32_t             n_rows,
        uint32_t             head_dim,
        bool                 decode_ratio4_one_comp) {
    id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
    if (!cb || !outbuf || n_rows == 0u || head_dim == 0u ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)head_dim * sizeof(float) ||
        !ds4_gpu_ensure_compressor_pool_ggml_scratch(n_rows, head_dim)) {
        return 0;
    }

    const bool use_pre_m5_exact_reduction_fusion_default =
        !g_ssd_streaming_mode &&
        (ds4_gpu_device_is_pre_m5_apple_silicon() ||
         ds4_gpu_device_is_m5_apple_silicon()) &&
        getenv("DS4_METAL_DISABLE_PRE_M5_COMPRESSOR_EXACT_REDUCTION_FUSION") == NULL;
    const bool request_exact_reduction_fusion =
        decode_ratio4_one_comp &&
        n_rows == 8u &&
        (head_dim == 128u || head_dim == 512u) &&
        use_pre_m5_exact_reduction_fusion_default;
    id<MTLComputePipelineState> exact_reduction_fusion_pipeline = nil;
    if (request_exact_reduction_fusion) {
        exact_reduction_fusion_pipeline = ds4_gpu_hot_pipeline(
            g_dsv4_compressor_exact_softmax_product_pipeline,
            "kernel_dsv4_compressor_exact_softmax_product_ratio4");
    }
    const bool use_exact_reduction_fusion =
        exact_reduction_fusion_pipeline != nil &&
        exact_reduction_fusion_pipeline.threadExecutionWidth == 32u &&
        exact_reduction_fusion_pipeline.maxTotalThreadsPerThreadgroup >= 32u;
    if (use_exact_reduction_fusion) {
        if (getenv(
                "DS4_METAL_TEST_POISON_COMPRESSOR_EXACT_REDUCTION_SCRATCH") != NULL) {
            const uint32_t poison_bits = 0x7fc01234u;
            float poison;
            memcpy(&poison, &poison_bits, sizeof(poison));
            if (!ds4_gpu_encode_fill_f32_rows(cb,
                                                 g_compressor_pool_softmax_buffer,
                                                 0,
                                                 n_rows,
                                                 head_dim,
                                                 poison)) {
                return 0;
            }
        }

        ds4_gpu_dsv4_compressor_pack_ratio4_args args = {
            .head_dim = head_dim,
            .n_comp = 1u,
            .replay = 1u,
            .n_threads = 32u,
        };
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:exact_reduction_fusion_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:g_compressor_pool_product_buffer offset:0 atIndex:1];
        [enc setBuffer:g_compressor_pool_score_cont_buffer offset:0 atIndex:2];
        [enc setBuffer:g_compressor_pool_softmax_buffer offset:0 atIndex:3];
        [enc setBuffer:g_compressor_pool_product_buffer offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(head_dim, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_encode_sum_rows_f32(cb,
                                             g_compressor_pool_product_buffer,
                                             0,
                                             outbuf,
                                             ds4_gpu_tensor_offset(out),
                                             n_rows,
                                             head_dim);
    }

    ds4_gpu_bin_args mul_args =
        ds4_gpu_make_bin_contiguous_3d_args(n_rows, head_dim, 1);
    return
        ds4_gpu_encode_softmax_f32_contiguous(cb,
                                                g_compressor_pool_score_cont_buffer,
                                                0,
                                                g_compressor_pool_softmax_buffer,
                                                0,
                                                n_rows,
                                                head_dim,
                                                1) &&
        ds4_gpu_encode_bin_f32_rows(cb,
                                      g_mul_pipeline,
                                      &mul_args,
                                      g_compressor_pool_product_buffer,
                                      0,
                                      g_compressor_pool_softmax_buffer,
                                      0,
                                      g_compressor_pool_product_buffer,
                                      0) &&
        ds4_gpu_encode_sum_rows_f32(cb,
                                      g_compressor_pool_product_buffer,
                                      0,
                                      outbuf,
                                      ds4_gpu_tensor_offset(out),
                                      n_rows,
                                      head_dim);
}

static int ds4_gpu_encode_dsv4_softmax_pool_one_comp_ggml(
        id<MTLCommandBuffer> cb,
        ds4_gpu_tensor    *out,
        id<MTLBuffer>        kvbuf,
        NSUInteger           kv_offset,
        uint64_t             kv_nb0,
        uint64_t             kv_nb1,
        uint64_t             kv_nb2,
        id<MTLBuffer>        scorebuf,
        NSUInteger           score_offset,
        uint64_t             score_nb0,
        uint64_t             score_nb1,
        uint64_t             score_nb2,
        uint32_t             n_rows,
        uint32_t             head_dim) {
    id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
    if (!cb || !outbuf || !kvbuf || !scorebuf || n_rows == 0 || head_dim == 0 ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)head_dim * sizeof(float)) {
        return 0;
    }

    if (!ds4_gpu_ensure_compressor_pool_ggml_scratch(n_rows, head_dim)) {
        return 0;
    }

    const uint64_t cont_row_stride = (uint64_t)n_rows * sizeof(float);
    const uint64_t cont_plane_stride = (uint64_t)head_dim * cont_row_stride;

    return
        ds4_gpu_encode_cpy_f32_f32_3d_src_strided(cb,
                                                    kvbuf,
                                                    kv_offset,
                                                    g_compressor_pool_product_buffer,
                                                    0,
                                                    n_rows,
                                                    head_dim,
                                                    1,
                                                    kv_nb0,
                                                    kv_nb1,
                                                    kv_nb2,
                                                    cont_row_stride,
                                                    cont_plane_stride) &&
        ds4_gpu_encode_cpy_f32_f32_3d_src_strided(cb,
                                                    scorebuf,
                                                    score_offset,
                                                    g_compressor_pool_score_cont_buffer,
                                                    0,
                                                    n_rows,
                                                    head_dim,
                                                    1,
                                                    score_nb0,
                                                    score_nb1,
                                                    score_nb2,
                                                    cont_row_stride,
                                                    cont_plane_stride) &&
        ds4_gpu_encode_dsv4_softmax_pool_one_comp_ggml_reduce(cb,
                                                               out,
                                                               n_rows,
                                                               head_dim,
                                                               false);
}

static int ds4_gpu_encode_dsv4_softmax_pool(
        id<MTLCommandBuffer> cb,
        ds4_gpu_tensor    *out,
        id<MTLBuffer>        kvbuf,
        NSUInteger           kv_offset,
        uint64_t             kv_nb0,
        uint64_t             kv_nb1,
        uint64_t             kv_nb2,
        id<MTLBuffer>        scorebuf,
        NSUInteger           score_offset,
        uint64_t             score_nb0,
        uint64_t             score_nb1,
        uint64_t             score_nb2,
        uint32_t             n_rows,
        uint32_t             head_dim,
        uint32_t             n_comp) {
    id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
    if (!cb || !outbuf || !kvbuf || !scorebuf ||
        n_rows == 0 || head_dim == 0 || n_comp == 0 ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)head_dim * n_comp * sizeof(float)) {
        return 0;
    }

    if (n_comp == 1) {
        return ds4_gpu_encode_dsv4_softmax_pool_one_comp_ggml(cb,
                                                                out,
                                                                kvbuf,
                                                                kv_offset,
                                                                kv_nb0,
                                                                kv_nb1,
                                                                kv_nb2,
                                                                scorebuf,
                                                                score_offset,
                                                                score_nb0,
                                                                score_nb1,
                                                                score_nb2,
                                                                n_rows,
                                                                head_dim);
    }

    ds4_gpu_dsv4_softmax_pool_args args = {
        .ne00 = (int64_t)n_rows,
        .ne01 = (int64_t)head_dim,
        .ne02 = (int64_t)n_comp,
        .nb00 = kv_nb0,
        .nb01 = kv_nb1,
        .nb02 = kv_nb2,
        .nb10 = score_nb0,
        .nb11 = score_nb1,
        .nb12 = score_nb2,
        .ne0 = (int64_t)head_dim,
        .ne1 = (int64_t)n_comp,
        .nb0 = sizeof(float),
        .nb1 = (uint64_t)head_dim * sizeof(float),
    };
    const uint64_t n = (uint64_t)head_dim * n_comp;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_dsv4_softmax_pool_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:kvbuf offset:kv_offset atIndex:1];
    [enc setBuffer:scorebuf offset:score_offset atIndex:2];
    [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255u) / 256u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_compressor_pack_ratio4_fusion_mode(uint32_t head_dim) {
    const bool default_shape = head_dim == 128u || head_dim == 512u;
    if (getenv("DS4_METAL_DISABLE_COMPRESSOR_RATIO4_PACK_FUSION") != NULL ||
        !(ds4_gpu_device_name_contains("M3") && default_shape)) {
        return 0;
    }
    if (g_dsv4_compressor_pack_ratio4_pipeline == nil) {
        return 0;
    }
    return 1;
}

static int ds4_gpu_compressor_ratio4_decode_pack_mode(uint32_t head_dim) {
    const bool default_shape = head_dim == 128u || head_dim == 512u;
    const bool default_pre_m5 =
        (ds4_gpu_device_is_pre_m5_apple_silicon() ||
         ds4_gpu_device_is_m5_apple_silicon()) && default_shape;
    if (getenv("DS4_METAL_DISABLE_PRE_M5_COMPRESSOR_RATIO4_DECODE_PACK_FUSION") != NULL ||
        !default_pre_m5) {
        return 0;
    }
    if (g_dsv4_compressor_pack_ratio4_decode_ggml_pipeline == nil) {
        return 0;
    }
    return 1;
}

static bool ds4_gpu_buffer_ranges_overlap(
        id<MTLBuffer> a,
        NSUInteger    a_offset,
        uint64_t      a_bytes,
        id<MTLBuffer> b,
        NSUInteger    b_offset,
        uint64_t      b_bytes) {
    if (a != b || a_bytes == 0u || b_bytes == 0u) return false;
    if (a_offset <= b_offset) {
        return a_bytes > (uint64_t)(b_offset - a_offset);
    }
    return b_bytes > (uint64_t)(a_offset - b_offset);
}

static int ds4_gpu_compressor_ratio4_direct_pool_mode(
        uint32_t head_dim,
        uint32_t n_comp) {
    if (n_comp <= 1u) return 0;

    const bool default_shape = head_dim == 128u || head_dim == 512u;
    if (getenv("DS4_METAL_DISABLE_COMPRESSOR_RATIO4_DIRECT_POOL") != NULL ||
        !(ds4_gpu_device_name_contains("M3") && default_shape)) {
        return 0;
    }
    if (g_dsv4_softmax_pool_ratio4_direct_pipeline == nil) {
        return 0;
    }
    return 1;
}

static int ds4_gpu_encode_compressor_ratio4_direct_pool(
        id<MTLCommandBuffer> cb,
        ds4_gpu_tensor    *out,
        id<MTLBuffer>        kvbuf,
        NSUInteger           kv_offset,
        id<MTLBuffer>        scorebuf,
        NSUInteger           score_offset,
        id<MTLBuffer>        statekvbuf,
        NSUInteger           state_kv_offset,
        id<MTLBuffer>        statescbuf,
        NSUInteger           state_score_offset,
        uint32_t             head_dim,
        uint32_t             n_comp,
        bool                 replay) {
    id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
    const uint64_t n = (uint64_t)head_dim * n_comp;
    if (!cb || !outbuf || !kvbuf || !scorebuf || !statekvbuf || !statescbuf ||
        head_dim == 0u || n_comp <= 1u || n > UINT32_MAX ||
        ds4_gpu_tensor_bytes(out) < n * sizeof(float)) {
        return 0;
    }

    id<MTLComputePipelineState> pipeline = ds4_gpu_hot_pipeline(
        g_dsv4_softmax_pool_ratio4_direct_pipeline,
        "kernel_dsv4_softmax_pool_ratio4_direct");
    if (!pipeline) return 0;

    ds4_gpu_dsv4_softmax_pool_ratio4_direct_args args = {
        .n_rows = 8,
        .head_dim = head_dim,
        .n_comp = n_comp,
        .replay = replay ? 1u : 0u,
        .pad = 0u,
    };

    NSUInteger nth = 256u;
    if (nth > pipeline.maxTotalThreadsPerThreadgroup) {
        nth = pipeline.maxTotalThreadsPerThreadgroup;
    }
    if (nth == 0u) return 0;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:kvbuf offset:kv_offset atIndex:1];
    [enc setBuffer:scorebuf offset:score_offset atIndex:2];
    [enc setBuffer:statekvbuf offset:state_kv_offset atIndex:3];
    [enc setBuffer:statescbuf offset:state_score_offset atIndex:4];
    [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + nth - 1u) / nth, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_compressor_pack_ratio4(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        kvbuf,
        NSUInteger           kv_offset,
        id<MTLBuffer>        scorebuf,
        NSUInteger           score_offset,
        id<MTLBuffer>        statekvbuf,
        NSUInteger           state_kv_offset,
        id<MTLBuffer>        statescbuf,
        NSUInteger           state_score_offset,
        uint32_t             head_dim,
        uint32_t             n_comp,
        bool                 replay) {
    if (!cb || !kvbuf || !scorebuf || !statekvbuf || !statescbuf ||
        !g_compressor_pool_kv_buffer || !g_compressor_pool_score_buffer ||
        head_dim == 0 || n_comp == 0 || head_dim > UINT32_MAX / 2u) {
        return 0;
    }

    const uint64_t total_elems64 = (uint64_t)n_comp * 8u * head_dim;
    if (total_elems64 > UINT32_MAX || n_comp > UINT32_MAX / 8u) return 0;
    id<MTLComputePipelineState> pipeline = ds4_gpu_hot_pipeline(
        g_dsv4_compressor_pack_ratio4_pipeline,
        "kernel_dsv4_compressor_pack_ratio4");
    if (!pipeline) return 0;

    NSUInteger nth = head_dim;
    if (nth > 256u) nth = 256u;
    if (nth > pipeline.maxTotalThreadsPerThreadgroup) {
        nth = pipeline.maxTotalThreadsPerThreadgroup;
    }
    if (nth == 0) return 0;

    ds4_gpu_dsv4_compressor_pack_ratio4_args args = {
        .head_dim = head_dim,
        .n_comp = n_comp,
        .replay = replay ? 1u : 0u,
        .n_threads = (uint32_t)nth,
    };

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:kvbuf offset:kv_offset atIndex:1];
    [enc setBuffer:scorebuf offset:score_offset atIndex:2];
    [enc setBuffer:statekvbuf offset:state_kv_offset atIndex:3];
    [enc setBuffer:statescbuf offset:state_score_offset atIndex:4];
    [enc setBuffer:g_compressor_pool_kv_buffer offset:0 atIndex:5];
    [enc setBuffer:g_compressor_pool_score_buffer offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(n_comp, 8u, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_compressor_ratio4_decode_pack_ggml(
        id<MTLCommandBuffer> cb,
        ds4_gpu_tensor    *out,
        id<MTLBuffer>        statekvbuf,
        NSUInteger           state_kv_offset,
        id<MTLBuffer>        statescbuf,
        NSUInteger           state_score_offset,
        uint32_t             head_dim) {
    if (!cb || !out || !statekvbuf || !statescbuf || head_dim == 0u ||
        !ds4_gpu_ensure_compressor_pool_ggml_scratch(8u, head_dim)) {
        return 0;
    }

    const bool exact_pool_enabled =
        ds4_gpu_ported_m5_decode_feature_enabled(
            "DS4_METAL_DISABLE_PRE_M5_COMPRESSOR_EXACT_POOL_RATIO4",
            "DS4_METAL_DISABLE_M5_COMPRESSOR_EXACT_POOL_RATIO4");
    if ((head_dim == 128u || head_dim == 512u) && exact_pool_enabled) {
        id<MTLComputePipelineState> exact_pool_pipeline = ds4_gpu_hot_pipeline(
            g_dsv4_compressor_exact_pool_ratio4_pipeline,
            "kernel_dsv4_compressor_exact_pool_ratio4_decode_ggml");
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const NSUInteger out_offset = ds4_gpu_tensor_offset(out);
        const uint64_t state_bytes = 16ull * head_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)head_dim * sizeof(float);
        const bool overlap =
            ds4_gpu_buffer_ranges_overlap(outbuf, out_offset, out_bytes,
                                          statekvbuf, state_kv_offset,
                                          state_bytes) ||
            ds4_gpu_buffer_ranges_overlap(outbuf, out_offset, out_bytes,
                                          statescbuf, state_score_offset,
                                          state_bytes);
        if (exact_pool_pipeline && outbuf && !overlap &&
            exact_pool_pipeline.threadExecutionWidth == 32u &&
            exact_pool_pipeline.maxTotalThreadsPerThreadgroup >= 32u) {
            if (getenv(
                    "DS4_METAL_TEST_POISON_COMPRESSOR_EXACT_REDUCTION_SCRATCH") != NULL) {
                const uint32_t poison_bits = 0x7fc01234u;
                float poison;
                memcpy(&poison, &poison_bits, sizeof(poison));
                if (!ds4_gpu_encode_fill_f32_rows(cb,
                                                   g_compressor_pool_softmax_buffer,
                                                   0,
                                                   8u,
                                                   head_dim,
                                                   poison)) {
                    return 0;
                }
            }
            ds4_gpu_dsv4_compressor_pack_ratio4_args args = {
                .head_dim = head_dim,
                .n_comp = 1u,
                .replay = 1u,
                .n_threads = 32u,
            };
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:exact_pool_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:statekvbuf offset:state_kv_offset atIndex:1];
            [enc setBuffer:statescbuf offset:state_score_offset atIndex:2];
            [enc setBuffer:g_compressor_pool_softmax_buffer offset:0 atIndex:3];
            [enc setBuffer:g_compressor_pool_product_buffer offset:0 atIndex:4];
            [enc setBuffer:outbuf offset:out_offset atIndex:5];
            [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(head_dim, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            return 1;
        }
    }

    id<MTLComputePipelineState> pipeline = ds4_gpu_hot_pipeline(
        g_dsv4_compressor_pack_ratio4_decode_ggml_pipeline,
        "kernel_dsv4_compressor_pack_ratio4_decode_ggml");
    if (!pipeline) return 0;

    NSUInteger nth = head_dim;
    if (nth > 256u) nth = 256u;
    if (nth > pipeline.maxTotalThreadsPerThreadgroup) {
        nth = pipeline.maxTotalThreadsPerThreadgroup;
    }
    if (nth == 0u) return 0;

    ds4_gpu_dsv4_compressor_pack_ratio4_args args = {
        .head_dim = head_dim,
        .n_comp = 1u,
        .replay = 1u,
        .n_threads = (uint32_t)nth,
    };

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:statekvbuf offset:state_kv_offset atIndex:1];
    [enc setBuffer:statescbuf offset:state_score_offset atIndex:2];
    [enc setBuffer:g_compressor_pool_product_buffer offset:0 atIndex:3];
    [enc setBuffer:g_compressor_pool_score_cont_buffer offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(8u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return ds4_gpu_encode_dsv4_softmax_pool_one_comp_ggml_reduce(cb,
                                                                  out,
                                                                  8u,
                                                                  head_dim,
                                                                  true);
}

static int ds4_gpu_encode_compressor_pool(
        id<MTLCommandBuffer>   cb,
        ds4_gpu_tensor      *out,
        const ds4_gpu_tensor *state_kv,
        const ds4_gpu_tensor *state_score,
        uint32_t               head_dim,
        uint32_t               ratio,
        bool                   decode_one_token) {
    id<MTLBuffer> statekvbuf = ds4_gpu_tensor_buffer(state_kv);
    id<MTLBuffer> statescbuf = ds4_gpu_tensor_buffer(state_score);
    if (!cb || !out || !statekvbuf || !statescbuf || head_dim == 0 || ratio == 0) return 0;

    const uint32_t coff = ratio == 4u ? 2u : 1u;
    const uint32_t width = coff * head_dim;
    const uint32_t rows = coff * ratio;
    const uint64_t state_bytes = (uint64_t)width * rows * sizeof(float);
    if (ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
        ds4_gpu_tensor_bytes(state_score) < state_bytes) {
        return 0;
    }

    if (ratio != 4u) {
        const uint64_t row_stride = (uint64_t)width * sizeof(float);
        return ds4_gpu_encode_dsv4_softmax_pool(cb,
                                                  out,
                                                  statekvbuf,
                                                  ds4_gpu_tensor_offset(state_kv),
                                                  row_stride,
                                                  sizeof(float),
                                                  (uint64_t)rows * row_stride,
                                                  statescbuf,
                                                  ds4_gpu_tensor_offset(state_score),
                                                  row_stride,
                                                  sizeof(float),
                                                  (uint64_t)rows * row_stride,
                                                  ratio,
                                                  head_dim,
                                                  1);
    }

    const int decode_pack_mode = decode_one_token
        ? ds4_gpu_compressor_ratio4_decode_pack_mode(head_dim)
        : 0;
    if (decode_pack_mode < 0) return 0;
    if (decode_pack_mode > 0) {
        return ds4_gpu_encode_compressor_ratio4_decode_pack_ggml(
            cb,
            out,
            statekvbuf,
            ds4_gpu_tensor_offset(state_kv),
            statescbuf,
            ds4_gpu_tensor_offset(state_score),
            head_dim);
    }

    const NSUInteger packed_bytes = (NSUInteger)8u * head_dim * sizeof(float);
    if (!ds4_gpu_ensure_scratch_buffer(&g_compressor_pool_kv_buffer,
                                         &g_compressor_pool_kv_bytes,
                                         packed_bytes,
                                         "ds4_compressor_pool_kv") ||
        !ds4_gpu_ensure_scratch_buffer(&g_compressor_pool_score_buffer,
                                         &g_compressor_pool_score_bytes,
                                         packed_bytes,
                                         "ds4_compressor_pool_score")) {
        return 0;
    }

    const uint64_t state_row_stride = (uint64_t)width * sizeof(float);
    const uint64_t pool_row_stride = (uint64_t)head_dim * sizeof(float);
    const NSUInteger curr_offset = (NSUInteger)4u * state_row_stride +
                                   (NSUInteger)head_dim * sizeof(float);
    if (!ds4_gpu_encode_concat_f32_dim1(cb,
                                          statekvbuf,
                                          ds4_gpu_tensor_offset(state_kv),
                                          4,
                                          state_row_stride,
                                          statekvbuf,
                                          ds4_gpu_tensor_offset(state_kv) + curr_offset,
                                          4,
                                          state_row_stride,
                                          g_compressor_pool_kv_buffer,
                                          0,
                                          head_dim,
                                          pool_row_stride) ||
        !ds4_gpu_encode_concat_f32_dim1(cb,
                                          statescbuf,
                                          ds4_gpu_tensor_offset(state_score),
                                          4,
                                          state_row_stride,
                                          statescbuf,
                                          ds4_gpu_tensor_offset(state_score) + curr_offset,
                                          4,
                                          state_row_stride,
                                          g_compressor_pool_score_buffer,
                                          0,
                                          head_dim,
                                          pool_row_stride)) {
        return 0;
    }

    return ds4_gpu_encode_dsv4_softmax_pool(cb,
                                              out,
                                              g_compressor_pool_kv_buffer,
                                              0,
                                              pool_row_stride,
                                              sizeof(float),
                                              packed_bytes,
                                              g_compressor_pool_score_buffer,
                                              0,
                                              pool_row_stride,
                                              sizeof(float),
                                              packed_bytes,
                                              8,
                                              head_dim,
                                              1);
}

static int ds4_gpu_encode_compressor_shift_ratio4(
        id<MTLCommandBuffer> cb,
        ds4_gpu_tensor    *state_kv,
        ds4_gpu_tensor    *state_score,
        uint32_t             width) {
    id<MTLBuffer> statekvbuf = ds4_gpu_tensor_buffer(state_kv);
    id<MTLBuffer> statescbuf = ds4_gpu_tensor_buffer(state_score);
    if (!cb || !statekvbuf || !statescbuf || !g_dsv4_ratio4_shift_pipeline || width == 0) return 0;

    ds4_gpu_dsv4_ratio4_shift_args args = { .width = width };
    const uint32_t n = 4u * width;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_dsv4_ratio4_shift_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:statekvbuf offset:ds4_gpu_tensor_offset(state_kv) atIndex:1];
    [enc setBuffer:statescbuf offset:ds4_gpu_tensor_offset(state_score) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255u) / 256u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

int ds4_gpu_compressor_prefill_tensor(
        ds4_gpu_tensor       *comp_cache,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        bool                    quantize_fp8,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!comp_cache || !state_kv || !state_score || !kv || !sc || !model_map ||
        head_dim == 0 || ratio == 0 || n_tokens == 0 ||
        n_rot > head_dim || (n_rot & 1u) != 0 ||
        (ape_type != 0u && ape_type != 1u) ||
        norm_type != 0u) {
        return 0;
    }

    @autoreleasepool {
        const uint32_t coff = ratio == 4u ? 2u : 1u;
        const uint32_t width = coff * head_dim;
        const uint32_t state_rows = coff * ratio;
        const uint32_t n_comp = n_tokens / ratio;
        const uint32_t cutoff = n_comp * ratio;
        const uint32_t rem = n_tokens - cutoff;
        const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
        const uint64_t kv_bytes = (uint64_t)n_tokens * width * sizeof(float);
        const uint64_t state_bytes = (uint64_t)state_rows * width * sizeof(float);
        const uint64_t comp_bytes = (uint64_t)n_comp * head_dim * sizeof(float);
        const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;
        const uint64_t norm_bytes = (uint64_t)head_dim * sizeof(float);

        if (ape_offset > model_size || ape_bytes > model_size - ape_offset ||
            norm_offset > model_size || norm_bytes > model_size - norm_offset) {
            fprintf(stderr, "ds4: Metal compressor prefill tensor range is outside the mapped model\n");
            return 0;
        }

        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv);
        id<MTLBuffer> scbuf = ds4_gpu_tensor_buffer(sc);
        id<MTLBuffer> compbuf = ds4_gpu_tensor_buffer(comp_cache);
        id<MTLBuffer> statekvbuf = ds4_gpu_tensor_buffer(state_kv);
        id<MTLBuffer> statescbuf = ds4_gpu_tensor_buffer(state_score);
        if (!kvbuf || !scbuf || !compbuf || !statekvbuf || !statescbuf ||
            ds4_gpu_tensor_bytes(kv) < kv_bytes ||
            ds4_gpu_tensor_bytes(sc) < kv_bytes ||
            ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
            ds4_gpu_tensor_bytes(state_score) < state_bytes ||
            (n_comp && ds4_gpu_tensor_bytes(comp_cache) < comp_bytes)) {
            fprintf(stderr, "ds4: Metal compressor prefill received undersized buffers\n");
            return 0;
        }

        uint64_t ape_inner = 0;
        id<MTLBuffer> apebuf = ds4_gpu_wrap_model_range(model_map, model_size, ape_offset, ape_bytes, &ape_inner);
        if (!apebuf) return 0;

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;

        int ok = 1;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || owned) ok = 0;

        if (ok) {
            ok = ds4_gpu_encode_fill_f32_rows(cb,
                                                statekvbuf,
                                                ds4_gpu_tensor_offset(state_kv),
                                                width,
                                                state_rows,
                                                0.0f) &&
                 ds4_gpu_encode_fill_f32_rows(cb,
                                                statescbuf,
                                                ds4_gpu_tensor_offset(state_score),
                                                width,
                                                state_rows,
                                                ds4_gpu_negative_infinity());
        }

        if (ok && ratio == 4u) {
            int32_t rows_prev[4] = { 0, 1, 2, 3 };
            const int have_prev = cutoff >= ratio ? 1 : 0;
            const uint32_t prev_start = rem == 0 ? cutoff - ratio : cutoff - ratio;
            if (have_prev) {
                ok = ds4_gpu_encode_compressor_set_rows_projected(cb,
                                                                     state_kv,
                                                                     state_score,
                                                                     kvbuf,
                                                                     ds4_gpu_tensor_offset(kv) +
                                                                             (NSUInteger)prev_start * width * sizeof(float),
                                                                     scbuf,
                                                                     ds4_gpu_tensor_offset(sc) +
                                                                             (NSUInteger)prev_start * width * sizeof(float),
                                                                     apebuf,
                                                                     (NSUInteger)ape_inner,
                                                                     ape_type,
                                                                     width,
                                                                     ratio,
                                                                     pos0 + prev_start,
                                                                     rows_prev,
                                                                     4,
                                                                     state_rows);
            }
            if (ok && rem != 0) {
                int32_t rows_cur[4];
                for (uint32_t i = 0; i < rem; i++) rows_cur[i] = (int32_t)(ratio + i);
                ok = ds4_gpu_encode_compressor_set_rows_projected(cb,
                                                                     state_kv,
                                                                     state_score,
                                                                     kvbuf,
                                                                     ds4_gpu_tensor_offset(kv) +
                                                                             (NSUInteger)cutoff * width * sizeof(float),
                                                                     scbuf,
                                                                     ds4_gpu_tensor_offset(sc) +
                                                                             (NSUInteger)cutoff * width * sizeof(float),
                                                                     apebuf,
                                                                     (NSUInteger)ape_inner,
                                                                     ape_type,
                                                                     width,
                                                                     ratio,
                                                                     pos0 + cutoff,
                                                                     rows_cur,
                                                                     rem,
                                                                     state_rows);
            }
        } else if (ok && rem != 0) {
            int32_t rows[128];
            if (rem > (uint32_t)(sizeof(rows) / sizeof(rows[0]))) {
                fprintf(stderr, "ds4: Metal compressor prefill remainder exceeds local row list\n");
                ok = 0;
            } else {
                for (uint32_t i = 0; i < rem; i++) rows[i] = (int32_t)i;
                ok = ds4_gpu_encode_compressor_set_rows_projected(cb,
                                                                     state_kv,
                                                                     state_score,
                                                                     kvbuf,
                                                                     ds4_gpu_tensor_offset(kv) +
                                                                             (NSUInteger)cutoff * width * sizeof(float),
                                                                     scbuf,
                                                                     ds4_gpu_tensor_offset(sc) +
                                                                             (NSUInteger)cutoff * width * sizeof(float),
                                                                     apebuf,
                                                                     (NSUInteger)ape_inner,
                                                                     ape_type,
                                                                     width,
                                                                     ratio,
                                                                     pos0 + cutoff,
                                                                     rows,
                                                                     rem,
                                                                     state_rows);
            }
        }

        if (ok && n_comp != 0) {
            const NSUInteger score_bytes = (NSUInteger)cutoff * width * sizeof(float);
            if (!ds4_gpu_ensure_scratch_buffer(&g_compressor_store_score_buffer,
                                                 &g_compressor_store_score_bytes,
                                                 score_bytes,
                                                 "ds4_compressor_store_score")) {
                ok = 0;
            }
            if (ok) {
                ok = ds4_gpu_encode_compressor_score_with_ape(cb,
                                                                 scbuf,
                                                                 ds4_gpu_tensor_offset(sc),
                                                                 g_compressor_store_score_buffer,
                                                                 0,
                                                                 apebuf,
                                                                 (NSUInteger)ape_inner,
                                                                 ape_type,
                                                                 width,
                                                                 ratio,
                                                                 pos0,
                                                                 cutoff);
            }

            if (ok && ratio == 4u) {
                const int direct_pool_mode =
                    ds4_gpu_compressor_ratio4_direct_pool_mode(head_dim, n_comp);
                if (ok && direct_pool_mode < 0) ok = 0;
                const uint64_t direct_output_bytes =
                    (uint64_t)n_comp * head_dim * sizeof(float);
                const uint64_t direct_input_bytes =
                    (uint64_t)n_comp * 4u * width * sizeof(float);
                const bool direct_pool_overlap = direct_pool_mode > 0 &&
                    ds4_gpu_buffer_ranges_overlap(
                        compbuf,
                        ds4_gpu_tensor_offset(comp_cache),
                        direct_output_bytes,
                        kvbuf,
                        ds4_gpu_tensor_offset(kv),
                        direct_input_bytes);
                const bool use_direct_pool =
                    direct_pool_mode > 0 && !direct_pool_overlap;
                const NSUInteger pack_bytes = (NSUInteger)n_comp * 8u * head_dim * sizeof(float);
                if (ok && !use_direct_pool &&
                    (!ds4_gpu_ensure_scratch_buffer(&g_compressor_pool_kv_buffer,
                                                      &g_compressor_pool_kv_bytes,
                                                      pack_bytes,
                                                      "ds4_compressor_pool_kv") ||
                     !ds4_gpu_ensure_scratch_buffer(&g_compressor_pool_score_buffer,
                                                      &g_compressor_pool_score_bytes,
                                                      pack_bytes,
                                                      "ds4_compressor_pool_score"))) {
                    ok = 0;
                }
                const int pack_fusion_mode = use_direct_pool ? 0 :
                    ds4_gpu_compressor_pack_ratio4_fusion_mode(head_dim);
                if (ok && pack_fusion_mode < 0) ok = 0;
                const bool use_pack_fusion = pack_fusion_mode > 0;
                if (ok && use_direct_pool) {
                    ok = ds4_gpu_encode_compressor_ratio4_direct_pool(
                        cb,
                        comp_cache,
                        kvbuf,
                        ds4_gpu_tensor_offset(kv),
                        g_compressor_store_score_buffer,
                        0,
                        statekvbuf,
                        ds4_gpu_tensor_offset(state_kv),
                        statescbuf,
                        ds4_gpu_tensor_offset(state_score),
                        head_dim,
                        n_comp,
                        false);
                }
                if (ok && use_pack_fusion) {
                    ok = ds4_gpu_encode_compressor_pack_ratio4(
                        cb,
                        kvbuf,
                        ds4_gpu_tensor_offset(kv),
                        g_compressor_store_score_buffer,
                        0,
                        statekvbuf,
                        ds4_gpu_tensor_offset(state_kv),
                        statescbuf,
                        ds4_gpu_tensor_offset(state_score),
                        head_dim,
                        n_comp,
                        false);
                }
                if (ok && !use_direct_pool && !use_pack_fusion) {
                    ok = ds4_gpu_encode_fill_f32_rows(cb,
                                                        g_compressor_pool_kv_buffer,
                                                        0,
                                                        head_dim,
                                                        8u * n_comp,
                                                        0.0f) &&
                         ds4_gpu_encode_fill_f32_rows(cb,
                                                        g_compressor_pool_score_buffer,
                                                        0,
                                                        head_dim,
                                                        8u * n_comp,
                                                        ds4_gpu_negative_infinity());
                }
                if (ok && !use_direct_pool && !use_pack_fusion) {
                    const uint64_t src_row_stride = (uint64_t)width * sizeof(float);
                    const uint64_t src_plane_stride = (uint64_t)ratio * src_row_stride;
                    const uint64_t dst_row_stride = (uint64_t)head_dim * sizeof(float);
                    const uint64_t dst_plane_stride = 8ull * dst_row_stride;
                    ok = ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                         kvbuf,
                                                         ds4_gpu_tensor_offset(kv) +
                                                                 (NSUInteger)head_dim * sizeof(float),
                                                         g_compressor_pool_kv_buffer,
                                                         (NSUInteger)4u * head_dim * sizeof(float),
                                                         head_dim,
                                                         ratio,
                                                         n_comp,
                                                         src_row_stride,
                                                         src_plane_stride,
                                                         dst_row_stride,
                                                         dst_plane_stride) &&
                         ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                         g_compressor_store_score_buffer,
                                                         (NSUInteger)head_dim * sizeof(float),
                                                         g_compressor_pool_score_buffer,
                                                         (NSUInteger)4u * head_dim * sizeof(float),
                                                         head_dim,
                                                         ratio,
                                                         n_comp,
                                                         src_row_stride,
                                                         src_plane_stride,
                                                         dst_row_stride,
                                                         dst_plane_stride);
                }
                if (ok && !use_direct_pool && !use_pack_fusion && n_comp > 1u) {
                    const uint64_t src_row_stride = (uint64_t)width * sizeof(float);
                    const uint64_t src_plane_stride = (uint64_t)ratio * src_row_stride;
                    const uint64_t dst_row_stride = (uint64_t)head_dim * sizeof(float);
                    const uint64_t dst_plane_stride = 8ull * dst_row_stride;
                    ok = ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                         kvbuf,
                                                         ds4_gpu_tensor_offset(kv),
                                                         g_compressor_pool_kv_buffer,
                                                         dst_plane_stride,
                                                         head_dim,
                                                         ratio,
                                                         n_comp - 1u,
                                                         src_row_stride,
                                                         src_plane_stride,
                                                         dst_row_stride,
                                                         dst_plane_stride) &&
                         ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                         g_compressor_store_score_buffer,
                                                         0,
                                                         g_compressor_pool_score_buffer,
                                                         dst_plane_stride,
                                                         head_dim,
                                                         ratio,
                                                         n_comp - 1u,
                                                         src_row_stride,
                                                         src_plane_stride,
                                                         dst_row_stride,
                                                         dst_plane_stride);
                }
                if (ok && !use_direct_pool) {
                    ok = ds4_gpu_encode_dsv4_softmax_pool(cb,
                                                            comp_cache,
                                                            g_compressor_pool_kv_buffer,
                                                            0,
                                                            (uint64_t)head_dim * sizeof(float),
                                                            sizeof(float),
                                                            8ull * head_dim * sizeof(float),
                                                            g_compressor_pool_score_buffer,
                                                            0,
                                                            (uint64_t)head_dim * sizeof(float),
                                                            sizeof(float),
                                                            8ull * head_dim * sizeof(float),
                                                            8,
                                                            head_dim,
                                                            n_comp);
                }
            } else if (ok) {
                const uint64_t row_stride = (uint64_t)width * sizeof(float);
                ok = ds4_gpu_encode_dsv4_softmax_pool(cb,
                                                        comp_cache,
                                                        kvbuf,
                                                        ds4_gpu_tensor_offset(kv),
                                                        row_stride,
                                                        sizeof(float),
                                                        (uint64_t)ratio * row_stride,
                                                        g_compressor_store_score_buffer,
                                                        0,
                                                        row_stride,
                                                        sizeof(float),
                                                        (uint64_t)ratio * row_stride,
                                                        ratio,
                                                        head_dim,
                                                        n_comp);
            }
        }

        if (ok && n_comp != 0) {
            ok = ds4_gpu_rms_norm_weight_rows_tensor(comp_cache,
                                                       comp_cache,
                                                       model_map,
                                                       model_size,
                                                       norm_offset,
                                                       head_dim,
                                                       n_comp,
                                                       rms_eps) != 0;
        }
        if (ok && n_comp != 0 && n_rot != 0) {
            ds4_gpu_rope_tail_batch_args rope_args = ds4_gpu_make_rope_tail_args(
                n_comp, 1, head_dim, n_rot, n_ctx_orig, false,
                freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
            cb = ds4_gpu_command_buffer(&owned);
            ok = cb && !owned &&
                 ds4_gpu_encode_rope_tail_inplace(cb,
                                                    compbuf,
                                                    ds4_gpu_tensor_offset(comp_cache),
                                                    &rope_args,
                                                    n_comp,
                                                    1,
                                                    head_dim,
                                                    pos0,
                                                    ratio);
        }
        if (ok && n_comp != 0 && quantize_fp8) {
            ok = ds4_gpu_dsv4_fp8_kv_quantize_tensor(comp_cache, n_comp, head_dim, n_rot) != 0;
        }

        if (!had_batch) {
            const int end_ok = ds4_gpu_end_commands();
            ok = end_ok && ok;
        }
        return ok ? 1 : 0;
    }
}

int ds4_gpu_compressor_prefill_ratio4_replay_tensor(
        ds4_gpu_tensor       *comp_cache,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        bool                    quantize_fp8,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!comp_cache || !state_kv || !state_score || !kv || !sc || !model_map ||
        head_dim == 0 || n_tokens == 0 || (n_tokens & 3u) != 0 || (pos0 & 3u) != 0 ||
        n_rot > head_dim || (n_rot & 1u) != 0 ||
        (ape_type != 0u && ape_type != 1u) ||
        norm_type != 0u) {
        return 0;
    }

    @autoreleasepool {
        const uint32_t ratio = 4u;
        const uint32_t width = 2u * head_dim;
        const uint32_t state_rows = 8u;
        const uint32_t n_comp = n_tokens / ratio;
        const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
        const uint64_t kv_bytes = (uint64_t)n_tokens * width * sizeof(float);
        const uint64_t state_bytes = (uint64_t)state_rows * width * sizeof(float);
        const uint64_t comp_bytes = (uint64_t)n_comp * head_dim * sizeof(float);
        const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;
        const uint64_t norm_bytes = (uint64_t)head_dim * sizeof(float);

        if (ape_offset > model_size || ape_bytes > model_size - ape_offset ||
            norm_offset > model_size || norm_bytes > model_size - norm_offset) {
            fprintf(stderr, "ds4: Metal compressor replay tensor range is outside the mapped model\n");
            return 0;
        }

        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv);
        id<MTLBuffer> scbuf = ds4_gpu_tensor_buffer(sc);
        id<MTLBuffer> compbuf = ds4_gpu_tensor_buffer(comp_cache);
        id<MTLBuffer> statekvbuf = ds4_gpu_tensor_buffer(state_kv);
        id<MTLBuffer> statescbuf = ds4_gpu_tensor_buffer(state_score);
        if (!kvbuf || !scbuf || !compbuf || !statekvbuf || !statescbuf ||
            ds4_gpu_tensor_bytes(kv) < kv_bytes ||
            ds4_gpu_tensor_bytes(sc) < kv_bytes ||
            ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
            ds4_gpu_tensor_bytes(state_score) < state_bytes ||
            ds4_gpu_tensor_bytes(comp_cache) < comp_bytes) {
            fprintf(stderr, "ds4: Metal compressor replay received undersized buffers\n");
            return 0;
        }

        uint64_t ape_inner = 0;
        id<MTLBuffer> apebuf = ds4_gpu_wrap_model_range(model_map, model_size, ape_offset, ape_bytes, &ape_inner);
        if (!apebuf) return 0;

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;

        int ok = 1;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || owned) ok = 0;

        const NSUInteger score_bytes = (NSUInteger)n_tokens * width * sizeof(float);
        const NSUInteger pack_bytes = (NSUInteger)n_comp * 8u * head_dim * sizeof(float);
        const int direct_pool_mode =
            ds4_gpu_compressor_ratio4_direct_pool_mode(head_dim, n_comp);
        if (ok && direct_pool_mode < 0) ok = 0;
        const uint64_t direct_output_bytes =
            (uint64_t)n_comp * head_dim * sizeof(float);
        const uint64_t direct_input_bytes =
            (uint64_t)n_tokens * width * sizeof(float);
        const uint64_t direct_state_bytes =
            (uint64_t)4u * width * sizeof(float);
        const bool direct_pool_overlap = direct_pool_mode > 0 &&
            (ds4_gpu_buffer_ranges_overlap(
                 compbuf,
                 ds4_gpu_tensor_offset(comp_cache),
                 direct_output_bytes,
                 kvbuf,
                 ds4_gpu_tensor_offset(kv),
                 direct_input_bytes) ||
             ds4_gpu_buffer_ranges_overlap(
                 compbuf,
                 ds4_gpu_tensor_offset(comp_cache),
                 direct_output_bytes,
                 statekvbuf,
                 ds4_gpu_tensor_offset(state_kv),
                 direct_state_bytes) ||
             ds4_gpu_buffer_ranges_overlap(
                 compbuf,
                 ds4_gpu_tensor_offset(comp_cache),
                 direct_output_bytes,
                 statescbuf,
                 ds4_gpu_tensor_offset(state_score),
                 direct_state_bytes));
        const bool use_direct_pool =
            direct_pool_mode > 0 && !direct_pool_overlap;
        if (ok && (!ds4_gpu_ensure_scratch_buffer(&g_compressor_store_score_buffer,
                                                    &g_compressor_store_score_bytes,
                                                    score_bytes,
                                                    "ds4_compressor_store_score") ||
                   (!use_direct_pool &&
                    (!ds4_gpu_ensure_scratch_buffer(&g_compressor_pool_kv_buffer,
                                                     &g_compressor_pool_kv_bytes,
                                                     pack_bytes,
                                                     "ds4_compressor_pool_kv") ||
                     !ds4_gpu_ensure_scratch_buffer(&g_compressor_pool_score_buffer,
                                                     &g_compressor_pool_score_bytes,
                                                     pack_bytes,
                                                     "ds4_compressor_pool_score"))))) {
            ok = 0;
        }

        if (ok) {
            ok = ds4_gpu_encode_compressor_score_with_ape(cb,
                                                            scbuf,
                                                            ds4_gpu_tensor_offset(sc),
                                                            g_compressor_store_score_buffer,
                                                            0,
                                                            apebuf,
                                                            (NSUInteger)ape_inner,
                                                            ape_type,
                                                            width,
                                                            ratio,
                                                            pos0,
                                                            n_tokens);
        }

        const uint64_t src_row_stride = (uint64_t)width * sizeof(float);
        const uint64_t src_plane_stride = (uint64_t)ratio * src_row_stride;
        const uint64_t dst_row_stride = (uint64_t)head_dim * sizeof(float);
        const uint64_t dst_plane_stride = 8ull * dst_row_stride;
        const NSUInteger state_off = ds4_gpu_tensor_offset(state_kv);
        const NSUInteger state_score_off = ds4_gpu_tensor_offset(state_score);
        const int pack_fusion_mode = use_direct_pool ? 0 :
            ds4_gpu_compressor_pack_ratio4_fusion_mode(head_dim);
        if (ok && pack_fusion_mode < 0) ok = 0;
        const bool use_pack_fusion = pack_fusion_mode > 0;

        if (ok && use_direct_pool) {
            ok = ds4_gpu_encode_compressor_ratio4_direct_pool(
                cb,
                comp_cache,
                kvbuf,
                ds4_gpu_tensor_offset(kv),
                g_compressor_store_score_buffer,
                0,
                statekvbuf,
                state_off,
                statescbuf,
                state_score_off,
                head_dim,
                n_comp,
                true);
        }

        if (ok && use_pack_fusion) {
            ok = ds4_gpu_encode_compressor_pack_ratio4(
                cb,
                kvbuf,
                ds4_gpu_tensor_offset(kv),
                g_compressor_store_score_buffer,
                0,
                statekvbuf,
                state_off,
                statescbuf,
                state_score_off,
                head_dim,
                n_comp,
                true);
        }

        if (ok && !use_direct_pool && !use_pack_fusion) {
            ok = ds4_gpu_encode_fill_f32_rows(cb,
                                                g_compressor_pool_kv_buffer,
                                                0,
                                                head_dim,
                                                8u * n_comp,
                                                0.0f) &&
                 ds4_gpu_encode_fill_f32_rows(cb,
                                                g_compressor_pool_score_buffer,
                                                0,
                                                head_dim,
                                                8u * n_comp,
                                                ds4_gpu_negative_infinity());
        }

        if (ok && !use_direct_pool && !use_pack_fusion) {
            ok = ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                 statekvbuf,
                                                 state_off,
                                                 g_compressor_pool_kv_buffer,
                                                 0,
                                                 head_dim,
                                                 ratio,
                                                 1,
                                                 src_row_stride,
                                                 (uint64_t)ratio * src_row_stride,
                                                 dst_row_stride,
                                                 dst_plane_stride) &&
                 ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                 statescbuf,
                                                 state_score_off,
                                                 g_compressor_pool_score_buffer,
                                                 0,
                                                 head_dim,
                                                 ratio,
                                                 1,
                                                 src_row_stride,
                                                 (uint64_t)ratio * src_row_stride,
                                                 dst_row_stride,
                                                 dst_plane_stride);
        }
        if (ok && !use_direct_pool && !use_pack_fusion) {
            ok = ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                 kvbuf,
                                                 ds4_gpu_tensor_offset(kv) +
                                                         (NSUInteger)head_dim * sizeof(float),
                                                 g_compressor_pool_kv_buffer,
                                                 (NSUInteger)4u * head_dim * sizeof(float),
                                                 head_dim,
                                                 ratio,
                                                 n_comp,
                                                 src_row_stride,
                                                 src_plane_stride,
                                                 dst_row_stride,
                                                 dst_plane_stride) &&
                 ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                 g_compressor_store_score_buffer,
                                                 (NSUInteger)head_dim * sizeof(float),
                                                 g_compressor_pool_score_buffer,
                                                 (NSUInteger)4u * head_dim * sizeof(float),
                                                 head_dim,
                                                 ratio,
                                                 n_comp,
                                                 src_row_stride,
                                                 src_plane_stride,
                                                 dst_row_stride,
                                                 dst_plane_stride);
        }
        if (ok && !use_direct_pool && !use_pack_fusion && n_comp > 1u) {
            ok = ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                 kvbuf,
                                                 ds4_gpu_tensor_offset(kv),
                                                 g_compressor_pool_kv_buffer,
                                                 dst_plane_stride,
                                                 head_dim,
                                                 ratio,
                                                 n_comp - 1u,
                                                 src_row_stride,
                                                 src_plane_stride,
                                                 dst_row_stride,
                                                 dst_plane_stride) &&
                 ds4_gpu_encode_cpy_f32_f32_3d(cb,
                                                 g_compressor_store_score_buffer,
                                                 0,
                                                 g_compressor_pool_score_buffer,
                                                 dst_plane_stride,
                                                 head_dim,
                                                 ratio,
                                                 n_comp - 1u,
                                                 src_row_stride,
                                                 src_plane_stride,
                                                 dst_row_stride,
                                                 dst_plane_stride);
        }
        if (ok && !use_direct_pool) {
            ok = ds4_gpu_encode_dsv4_softmax_pool(cb,
                                                    comp_cache,
                                                    g_compressor_pool_kv_buffer,
                                                    0,
                                                    dst_row_stride,
                                                    sizeof(float),
                                                    dst_plane_stride,
                                                    g_compressor_pool_score_buffer,
                                                    0,
                                                    dst_row_stride,
                                                    sizeof(float),
                                                    dst_plane_stride,
                                                    8,
                                                    head_dim,
                                                    n_comp);
        }
        if (ok) {
            ok = ds4_gpu_rms_norm_weight_rows_tensor(comp_cache,
                                                       comp_cache,
                                                       model_map,
                                                       model_size,
                                                       norm_offset,
                                                       head_dim,
                                                       n_comp,
                                                       rms_eps) != 0;
        }
        if (ok && n_rot != 0) {
            ds4_gpu_rope_tail_batch_args rope_args = ds4_gpu_make_rope_tail_args(
                n_comp, 1, head_dim, n_rot, n_ctx_orig, false,
                freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
            cb = ds4_gpu_command_buffer(&owned);
            ok = cb && !owned &&
                 ds4_gpu_encode_rope_tail_inplace(cb,
                                                    compbuf,
                                                    ds4_gpu_tensor_offset(comp_cache),
                                                    &rope_args,
                                                    n_comp,
                                                    1,
                                                    head_dim,
                                                    pos0,
                                                    ratio);
        }
        if (ok && quantize_fp8) {
            ok = ds4_gpu_dsv4_fp8_kv_quantize_tensor(comp_cache, n_comp, head_dim, n_rot) != 0;
        }

        if (ok) {
            ok = ds4_gpu_encode_fill_f32_rows(cb,
                                                statekvbuf,
                                                state_off,
                                                width,
                                                state_rows,
                                                0.0f) &&
                 ds4_gpu_encode_fill_f32_rows(cb,
                                                statescbuf,
                                                state_score_off,
                                                width,
                                                state_rows,
                                                ds4_gpu_negative_infinity());
        }
        if (ok) {
            int32_t rows_prev[4] = { 0, 1, 2, 3 };
            const uint32_t prev_start = n_tokens - ratio;
            ok = ds4_gpu_encode_compressor_set_rows_projected(cb,
                                                                 state_kv,
                                                                 state_score,
                                                                 kvbuf,
                                                                 ds4_gpu_tensor_offset(kv) +
                                                                         (NSUInteger)prev_start * width * sizeof(float),
                                                                 scbuf,
                                                                 ds4_gpu_tensor_offset(sc) +
                                                                         (NSUInteger)prev_start * width * sizeof(float),
                                                                 apebuf,
                                                                 (NSUInteger)ape_inner,
                                                                 ape_type,
                                                                 width,
                                                                 ratio,
                                                                 pos0 + prev_start,
                                                                 rows_prev,
                                                                 ratio,
                                                                 state_rows);
        }

        if (!had_batch) {
            const int end_ok = ds4_gpu_end_commands();
            ok = end_ok && ok;
        }
        return ok ? 1 : 0;
    }
}

int ds4_gpu_compressor_prefill_state_ratio4_tensor(
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv_tail,
        const ds4_gpu_tensor *sc_tail,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                pos0) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!state_kv || !state_score || !kv_tail || !sc_tail || !model_map ||
        head_dim == 0 || (ape_type != 0u && ape_type != 1u)) {
        return 0;
    }

    @autoreleasepool {
        const uint32_t ratio = 4u;
        const uint32_t width = 2u * head_dim;
        const uint32_t state_rows = 8u;
        const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
        const uint64_t tail_bytes = (uint64_t)ratio * width * sizeof(float);
        const uint64_t state_bytes = (uint64_t)state_rows * width * sizeof(float);
        const uint64_t ape_bytes = (uint64_t)ratio * width * elem_ape;

        if (ape_offset > model_size || ape_bytes > model_size - ape_offset) {
            fprintf(stderr, "ds4: Metal compressor prefill-state APE range is outside the mapped model\n");
            return 0;
        }

        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv_tail);
        id<MTLBuffer> scbuf = ds4_gpu_tensor_buffer(sc_tail);
        id<MTLBuffer> statekvbuf = ds4_gpu_tensor_buffer(state_kv);
        id<MTLBuffer> statescbuf = ds4_gpu_tensor_buffer(state_score);
        if (!kvbuf || !scbuf || !statekvbuf || !statescbuf ||
            ds4_gpu_tensor_bytes(kv_tail) < tail_bytes ||
            ds4_gpu_tensor_bytes(sc_tail) < tail_bytes ||
            ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
            ds4_gpu_tensor_bytes(state_score) < state_bytes) {
            fprintf(stderr, "ds4: Metal compressor prefill-state received undersized buffers\n");
            return 0;
        }

        uint64_t ape_inner = 0;
        id<MTLBuffer> apebuf = ds4_gpu_wrap_model_range(model_map, model_size, ape_offset, ape_bytes, &ape_inner);
        if (!apebuf) return 0;

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;

        int ok = 1;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || owned) ok = 0;

        if (ok) {
            ok = ds4_gpu_encode_fill_f32_rows(cb,
                                                statekvbuf,
                                                ds4_gpu_tensor_offset(state_kv),
                                                width,
                                                state_rows,
                                                0.0f) &&
                 ds4_gpu_encode_fill_f32_rows(cb,
                                                statescbuf,
                                                ds4_gpu_tensor_offset(state_score),
                                                width,
                                                state_rows,
                                                ds4_gpu_negative_infinity());
        }
        if (ok) {
            int32_t rows[4] = { 0, 1, 2, 3 };
            ok = ds4_gpu_encode_compressor_set_rows_projected(cb,
                                                                 state_kv,
                                                                 state_score,
                                                                 kvbuf,
                                                                 ds4_gpu_tensor_offset(kv_tail),
                                                                 scbuf,
                                                                 ds4_gpu_tensor_offset(sc_tail),
                                                                 apebuf,
                                                                 (NSUInteger)ape_inner,
                                                                 ape_type,
                                                                 width,
                                                                 ratio,
                                                                 pos0,
                                                                 rows,
                                                                 ratio,
                                                                 state_rows);
        }

        if (!had_batch) {
            const int end_ok = ds4_gpu_end_commands();
            ok = end_ok && ok;
        }
        return ok ? 1 : 0;
    }
}

int ds4_gpu_compressor_store_row_tensor(
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              ape_offset,
        uint32_t              ape_type,
        uint32_t              width,
        uint32_t              ratio,
        uint32_t              pos) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_gpu_compressor_store_one_tensor(kv, sc, state_kv, state_score, model_map,
                                               model_size, ape_offset, ape_type, width,
                                               ratio, pos);
}

int ds4_gpu_compressor_update_tensor(
        const ds4_gpu_tensor *kv_cur,
        const ds4_gpu_tensor *sc_cur,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        ds4_gpu_tensor       *comp_cache,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos,
        uint32_t                comp_row,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps,
        bool                    state_already_stored,
        bool                    decode_one_token,
        bool                    defer_finalize) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kv_cur || !sc_cur || !state_kv || !state_score || !comp_cache ||
        !model_map || head_dim == 0 || ratio == 0 ||
        n_rot > head_dim || (n_rot & 1u) != 0 ||
        (ape_type != 0u && ape_type != 1u) ||
        norm_type != 0u) {
        return 0;
    }

    @autoreleasepool {
        const uint32_t coff = ratio == 4u ? 2u : 1u;
        const uint32_t width = coff * head_dim;
        const uint32_t state_rows = coff * ratio;
        const uint32_t emit = ((pos + 1u) % ratio) == 0u ? 1u : 0u;
        const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
        const uint64_t kv_bytes = (uint64_t)width * sizeof(float);
        const uint64_t state_bytes = (uint64_t)state_rows * width * sizeof(float);
        const uint64_t comp_bytes = (uint64_t)(comp_row + (emit ? 1u : 0u)) * head_dim * sizeof(float);
        const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;
        const uint64_t norm_bytes = (uint64_t)head_dim * sizeof(float);

        if (ape_offset > model_size || ape_bytes > model_size - ape_offset ||
            norm_offset > model_size || norm_bytes > model_size - norm_offset) {
            fprintf(stderr, "ds4: Metal compressor tensor range is outside the mapped model\n");
            return 0;
        }

        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv_cur);
        id<MTLBuffer> scbuf = ds4_gpu_tensor_buffer(sc_cur);
        id<MTLBuffer> compbuf = ds4_gpu_tensor_buffer(comp_cache);
        if (!kvbuf || !scbuf || !compbuf ||
            ds4_gpu_tensor_bytes(kv_cur) < kv_bytes ||
            ds4_gpu_tensor_bytes(sc_cur) < kv_bytes ||
            ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
            ds4_gpu_tensor_bytes(state_score) < state_bytes ||
            (emit && ds4_gpu_tensor_bytes(comp_cache) < comp_bytes)) {
            fprintf(stderr, "ds4: Metal compressor update received undersized buffers\n");
            return 0;
        }

        if (!state_already_stored) {
            const bool use_store_one =
                getenv("DS4_METAL_DISABLE_COMPRESSOR_STORE_ONE") == NULL;
            const int store_ok = use_store_one
                ? ds4_gpu_compressor_store_one_tensor(kv_cur,
                                                        sc_cur,
                                                        state_kv,
                                                        state_score,
                                                        model_map,
                                                        model_size,
                                                        ape_offset,
                                                        ape_type,
                                                        width,
                                                        ratio,
                                                        pos)
                : ds4_gpu_compressor_store_batch_tensor(kv_cur,
                                                          sc_cur,
                                                          state_kv,
                                                          state_score,
                                                          model_map,
                                                          model_size,
                                                          ape_offset,
                                                          ape_type,
                                                          head_dim,
                                                          ratio,
                                                          pos,
                                                          1);
            if (!store_ok) {
                return 0;
            }
        }
        if (!emit) return 1;

        ds4_gpu_tensor *comp_row_view = ds4_gpu_tensor_view(
                comp_cache,
                (uint64_t)comp_row * head_dim * sizeof(float),
                (uint64_t)head_dim * sizeof(float));
        if (!comp_row_view) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        int ok = cb &&
                 ds4_gpu_encode_compressor_pool(cb,
                                                  comp_row_view,
                                                  state_kv,
                                                  state_score,
                                                  head_dim,
                                                  ratio,
                                                  decode_one_token);
        if (ok) ok = ds4_gpu_finish_command_buffer(cb, owned, "compressor DS4 softmax pool");
        if (ok && !defer_finalize) {
            ok = ds4_gpu_rms_norm_weight_rows_tensor(comp_row_view,
                                                       comp_row_view,
                                                       model_map,
                                                       model_size,
                                                       norm_offset,
                                                       head_dim,
                                                       1,
                                                       rms_eps) != 0;
        }
        if (ok && !defer_finalize) {
            const uint32_t comp_pos = pos + 1u - ratio;
            ok = ds4_gpu_rope_tail_tensor(comp_row_view,
                                            1,
                                            1,
                                            head_dim,
                                            n_rot,
                                            comp_pos,
                                            n_ctx_orig,
                                            false,
                                            freq_base,
                                            freq_scale,
                                            ext_factor,
                                            attn_factor,
                                            beta_fast,
                                            beta_slow) != 0;
        }
        if (ok && ratio == 4u && !defer_finalize) {
            cb = ds4_gpu_command_buffer(&owned);
            ok = cb &&
                 ds4_gpu_encode_compressor_shift_ratio4(cb,
                                                          state_kv,
                                                          state_score,
                                                          width);
            if (ok) ok = ds4_gpu_finish_command_buffer(cb, owned, "compressor ratio4 state shift");
        }
        ds4_gpu_tensor_free(comp_row_view);
        if (!ok) return 0;
    }

    return 1;
}

int ds4_gpu_attention_output_low_q4_K_slice_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                group0,
        uint32_t                group_cnt,
        const ds4_gpu_tensor *heads) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!low || !heads || !model_map || group_dim == 0 || rank == 0 ||
        group_cnt == 0 || group_dim > UINT32_MAX || rank > UINT32_MAX) {
        return 0;
    }

    @autoreleasepool {
        if ((group_dim % 256u) != 0) {
            fprintf(stderr, "ds4: Metal attention output low received invalid Q4_K dimensions\n");
            return 0;
        }

        uint64_t row_a_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(DS4_METAL_TENSOR_Q4_K,
                                     (uint32_t)group_dim,
                                     &row_a_bytes)) {
            return 0;
        }
        if (rank > UINT64_MAX / row_a_bytes) return 0;
        const uint64_t group_weight_bytes = rank * row_a_bytes;
        if (group0 > UINT64_MAX / group_weight_bytes ||
            group_cnt > UINT64_MAX / group_weight_bytes) {
            return 0;
        }
        const uint64_t group_skip = (uint64_t)group0 * group_weight_bytes;
        const uint64_t out_a_bytes = (uint64_t)group_cnt * group_weight_bytes;
        if (out_a_offset > UINT64_MAX - group_skip ||
            out_a_offset + group_skip > model_size ||
            out_a_bytes > model_size - (out_a_offset + group_skip)) {
            fprintf(stderr, "ds4: Metal Q4 attention output low weights are outside the mapped model\n");
            return 0;
        }

        const uint64_t heads_bytes = (uint64_t)group_cnt * group_dim * sizeof(float);
        const uint64_t low_bytes = (uint64_t)group_cnt * rank * sizeof(float);
        if (ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(low) < low_bytes) {
            fprintf(stderr, "ds4: Metal Q4 attention output low received undersized buffers\n");
            return 0;
        }

        uint64_t out_a_inner = 0;
        id<MTLBuffer> out_a_buf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                      out_a_offset + group_skip,
                                      out_a_bytes,
                                      &out_a_inner);
        if (!out_a_buf) return 0;

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;

        bool ok = true;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || owned) {
            ok = false;
        }

        if (ok) {
            ds4_gpu_mul_mv_id_args args = {
                .nei0 = (int32_t)group_cnt,
                .nei1 = 1,
                .nbi1 = 0,
                .ne00 = (int32_t)group_dim,
                .ne01 = (int32_t)rank,
                .ne02 = (int32_t)group_cnt,
                .nb00 = 1,
                .nb01 = row_a_bytes,
                .nb02 = group_weight_bytes,
                .ne10 = (int32_t)group_dim,
                .ne11 = (int32_t)group_cnt,
                .ne12 = 1,
                .ne13 = 1,
                .nb10 = sizeof(float),
                .nb11 = (uint64_t)group_dim * sizeof(float),
                .nb12 = (uint64_t)group_cnt * group_dim * sizeof(float),
                .ne0 = (int32_t)rank,
                .ne1 = (int32_t)group_cnt,
                .nb1 = (uint64_t)rank * sizeof(float),
                .nr0 = 2,
            };
            const NSUInteger nsg = 2;
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_pipeline("kernel_dsv4_attn_out_low_q4_K_f32", (int16_t)nsg);
            ok = ds4_gpu_encode_attn_out_low_q8_direct(cb,
                                                         pipeline,
                                                         &args,
                                                         out_a_buf,
                                                         (NSUInteger)out_a_inner,
                                                         ds4_gpu_tensor_buffer(heads),
                                                         ds4_gpu_tensor_offset(heads),
                                                         ds4_gpu_tensor_buffer(low),
                                                         ds4_gpu_tensor_offset(low),
                                                         32u,
                                                         nsg,
                                                         false) != 0;
        }

        if (!had_batch) {
            ok = ds4_gpu_end_commands() != 0 && ok;
        }
        return ok ? 1 : 0;
    }
}

int ds4_gpu_flash_kv_stage_f16_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_raw,
        const ds4_gpu_tensor *comp,
        uint32_t                comp_is_f16,
        uint32_t                n_comp,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !raw || !comp || raw_cap == 0 || raw_start >= raw_cap ||
        n_raw == 0 || n_raw > raw_cap || n_comp == 0 ||
        comp_is_f16 == 0 || head_dim != 512u) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t raw_bytes =
            (uint64_t)raw_cap * head_dim * sizeof(float);
        const uint64_t comp_bytes =
            (uint64_t)n_comp * head_dim *
            (comp_is_f16 ? sizeof(uint16_t) : sizeof(float));
        const uint64_t dst_bytes =
            ((uint64_t)n_raw + n_comp) * head_dim * sizeof(uint16_t);
        id<MTLBuffer> rawbuf = ds4_gpu_tensor_buffer(raw);
        id<MTLBuffer> compbuf = ds4_gpu_tensor_buffer(comp);
        id<MTLBuffer> dstbuf = ds4_gpu_tensor_buffer(dst);
        if (!rawbuf || !compbuf || !dstbuf ||
            ds4_gpu_tensor_bytes(raw) < raw_bytes ||
            ds4_gpu_tensor_bytes(comp) < comp_bytes ||
            ds4_gpu_tensor_bytes(dst) < dst_bytes) {
            fprintf(stderr,
                    "ds4: Metal gathered KV staging received undersized buffers\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!ds4_gpu_encode_flash_kv_stage_f16(
                cb,
                rawbuf,
                ds4_gpu_tensor_offset(raw),
                raw_cap,
                raw_start,
                n_raw,
                compbuf,
                ds4_gpu_tensor_offset(comp),
                comp_is_f16 != 0,
                n_comp,
                head_dim,
                dstbuf,
                ds4_gpu_tensor_offset(dst),
                nil,
                0,
                nil,
                0,
                false,
                false,
                NULL,
                nil,
                0)) {
            return 0;
        }
        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "gathered KV staging")) {
            return 0;
        }
    }
    return 1;
}

int ds4_gpu_sort_i32_rows_asc_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *src,
        uint32_t              row_width,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !src || row_width == 0 || n_rows == 0 ||
        (row_width & (row_width - 1u)) != 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_hot_pipeline(g_core_sort_i32_rows_asc_pipeline,
                                 "kernel_core_sort_i32_rows_asc");
        if (!pipeline) return 0;

        const uint64_t bytes = (uint64_t)row_width * n_rows * sizeof(int32_t);
        id<MTLBuffer> srcbuf = ds4_gpu_tensor_buffer(src);
        id<MTLBuffer> dstbuf = ds4_gpu_tensor_buffer(dst);
        if (!srcbuf || !dstbuf ||
            ds4_gpu_tensor_bytes(src) < bytes ||
            ds4_gpu_tensor_bytes(dst) < bytes) {
            fprintf(stderr, "ds4: Metal row sort received undersized buffers\n");
            return 0;
        }

        NSUInteger threads = (NSUInteger)row_width;
        const NSUInteger max_threads = pipeline.maxTotalThreadsPerThreadgroup;
        if (max_threads != 0 && threads > max_threads) threads = max_threads;
        if (threads == 0) return 0;

        const NSUInteger scratch_bytes = (NSUInteger)row_width * sizeof(int32_t);
        const NSUInteger max_tg_mem = [g_device maxThreadgroupMemoryLength];
        if (max_tg_mem != 0 && scratch_bytes > max_tg_mem) {
            fprintf(stderr, "ds4: Metal row sort scratch exceeds threadgroup memory limit\n");
            return 0;
        }

        ds4_gpu_core_topk_mask_args args = {
            .ne00 = (int64_t)row_width,
            .ne01 = (int64_t)n_rows,
            .nb00 = sizeof(int32_t),
            .nb01 = (uint64_t)row_width * sizeof(int32_t),
            .ne0 = (int64_t)row_width,
            .ne1 = (int64_t)n_rows,
            .nb0 = sizeof(int32_t),
            .nb1 = (uint64_t)row_width * sizeof(int32_t),
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:srcbuf offset:ds4_gpu_tensor_offset(src) atIndex:1];
        [enc setBuffer:dstbuf offset:ds4_gpu_tensor_offset(dst) atIndex:2];
        [enc setThreadgroupMemoryLength:scratch_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "sort i32 rows asc")) return 0;
    }

    return 1;
}

int ds4_gpu_router_select_batch_visual_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        bool                    has_bias,
        bool                    hash_mode,
        const void             *vision_map,
        uint64_t                vision_size,
        uint64_t                visual_bias_offset,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *tokens,
        uint32_t                vocab_size,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !weights || !probs || !logits || !tokens ||
        !model_map || !vision_map || vocab_size == 0 || n_tokens == 0 ||
        n_expert != 256u || n_expert_used != 6u ||
        fabsf(expert_weight_scale - 1.5f) > 1.0e-6f) return 0;

    @autoreleasepool {
        id<MTLBuffer> logitsbuf = ds4_gpu_tensor_buffer(logits);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> probsbuf = ds4_gpu_tensor_buffer(probs);
        id<MTLBuffer> tokensbuf = ds4_gpu_tensor_buffer(tokens);
        if (!logitsbuf || !selectedbuf || !weightsbuf || !probsbuf || !tokensbuf ||
            ds4_gpu_tensor_bytes(logits) < (uint64_t)n_tokens * n_expert * sizeof(float) ||
            ds4_gpu_tensor_bytes(selected) < (uint64_t)n_tokens * n_expert_used * sizeof(int) ||
            ds4_gpu_tensor_bytes(weights) < (uint64_t)n_tokens * n_expert_used * sizeof(float) ||
            ds4_gpu_tensor_bytes(probs) < (uint64_t)n_tokens * n_expert * sizeof(float) ||
            ds4_gpu_tensor_bytes(tokens) < (uint64_t)n_tokens * sizeof(int32_t)) {
            fprintf(stderr, "ds4: Metal visual router received undersized buffers\n");
            return 0;
        }

        uint64_t bias_inner = 0, hash_inner = 0, visual_inner = 0;
        id<MTLBuffer> biasbuf = nil, hashbuf = nil;
        NSUInteger bias_set_offset = 0, hash_set_offset = 0;
        if (has_bias && !hash_mode) {
            biasbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                               bias_offset,
                                               (uint64_t)n_expert * sizeof(float),
                                               &bias_inner);
            if (!biasbuf) return 0;
            bias_set_offset = (NSUInteger)bias_inner;
        }
        if (hash_mode) {
            hashbuf = ds4_gpu_wrap_model_range(
                    model_map, model_size, hash_offset,
                    (uint64_t)hash_rows * n_expert_used * sizeof(int32_t),
                    &hash_inner);
            if (!hashbuf) return 0;
            hash_set_offset = (NSUInteger)hash_inner;
        }
        id<MTLBuffer> visual_biasbuf = ds4_gpu_wrap_model_range(
                vision_map, vision_size, visual_bias_offset,
                (uint64_t)n_expert * sizeof(float), &visual_inner);
        if (!visual_biasbuf) return 0;

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        int ok = cb && ds4_gpu_encode_router_select(
                cb, selected, weights, probs,
                logitsbuf, ds4_gpu_tensor_offset(logits),
                biasbuf, bias_set_offset,
                hashbuf, hash_set_offset,
                tokensbuf, ds4_gpu_tensor_offset(tokens),
                visual_biasbuf, (NSUInteger)visual_inner,
                NULL, hash_rows, vocab_size, n_tokens,
                n_expert, n_expert_used, expert_weight_scale,
                has_bias && !hash_mode, hash_mode, true);
        if (!had_batch) ok = ds4_gpu_end_commands() != 0 && ok;
        if (!ok) return 0;
    }
    return 1;
}

int ds4_gpu_attention_output_low_q8_rows_range_tensor(
        ds4_gpu_tensor       *low,
        uint64_t              low_elem_off,
        uint32_t              low_row_groups,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              out_a_offset,
        uint64_t              group_dim,
        uint64_t              rank,
        uint32_t              n_groups_total,
        uint32_t              group0,
        uint32_t              group_cnt,
        const ds4_gpu_tensor *heads,
        uint64_t              heads_elem_off,
        uint64_t              heads_row_stride,
        uint32_t              n_rows) {
    return ds4_gpu_attn_out_low_q8_rows_impl(low, low_elem_off, low_row_groups, model_map, model_size,
                                             out_a_offset, group_dim, rank, n_groups_total, group0,
                                             group_cnt, heads, heads_elem_off, heads_row_stride, n_rows);
}

int ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor(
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
        uint32_t                kv_n_head,
        uint32_t                kv_head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        uint32_t                n_ctx_orig,
        bool                    inverse,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   eps) {
    (void)q_out; (void)q; (void)model_map; (void)model_size;
    (void)q_weight_offset; (void)q_n; (void)kv_out; (void)kv;
    (void)kv_weight_offset; (void)kv_n; (void)rows; (void)kv_n_head;
    (void)kv_head_dim; (void)n_rot; (void)pos0; (void)n_ctx_orig;
    (void)inverse; (void)freq_base; (void)freq_scale; (void)ext_factor;
    (void)attn_factor; (void)beta_fast; (void)beta_slow; (void)eps;
    return 0;
}
