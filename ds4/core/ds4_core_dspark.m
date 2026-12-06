static float g_dspark_cal_a, g_dspark_cal_b, g_dspark_cal_tau, g_dspark_conf_bias;
void ds4_gpu_dspark_draft_set_rule(float cal_a, float cal_b, float cal_tau) {
    g_dspark_cal_a = cal_a;
    g_dspark_cal_b = cal_b;
    g_dspark_cal_tau = cal_tau;
}
void ds4_gpu_dspark_draft_set_bias(float bias) {
    g_dspark_conf_bias = bias;
}

typedef struct {
    uint32_t n_embd;
    uint32_t rank;
    uint32_t vocab;
    uint32_t draft;
    int32_t  first_prev;
    float    conf_min;
    uint32_t min_len;
    float    conf_min0;
    float    cal_a;
    float    cal_b;
    float    cal_tau;
    float    conf_bias;
} ds4_gpu_dspark_draft_args;

int ds4_gpu_dspark_draft_markov_tensor(
        ds4_gpu_tensor       *state,
        ds4_gpu_tensor       *partials,
        const ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *logits,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              w1_offset,
        uint64_t              w2_offset,
        uint64_t              conf_offset,
        uint32_t              n_embd,
        uint32_t              rank,
        uint32_t              vocab,
        uint32_t              block,
        int32_t               first_prev,
        float                 conf_min,
        uint32_t              min_len,
        float                 conf_min0) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t tg_threads = 256u;
    const uint32_t n_partial = (vocab + tg_threads / 4u - 1u) / (tg_threads / 4u);
    if (!state || !partials || !hidden || !logits || !model_map || !g_batch_cb ||
        block == 0 || block > 15 || rank == 0 || (rank % 64u) != 0 || rank > 2048u ||
        (n_embd % 32u) != 0 || vocab == 0 ||
        ds4_gpu_tensor_bytes(state) < 4u * 4u + 16u * 4u + 64u * 4u + 2048u + 16u * 4u + 4u ||
        ds4_gpu_tensor_bytes(partials) < (uint64_t)n_partial * 2u * sizeof(float) ||
        ds4_gpu_tensor_bytes(hidden) < (uint64_t)block * n_embd * sizeof(float) ||
        ds4_gpu_tensor_bytes(logits) < (uint64_t)block * vocab * sizeof(float)) {
        return 0;
    }
    @autoreleasepool {
        const uint64_t mk_bytes = (uint64_t)vocab * (rank / 32u) * 34u;
        const uint64_t conf_bytes = (uint64_t)((n_embd + rank) / 32u) * 34u;
        uint64_t w1_inner = 0, w2_inner = 0, conf_inner = 0;
        id<MTLBuffer> w1buf = ds4_gpu_wrap_model_range(model_map, model_size, w1_offset, mk_bytes, &w1_inner);
        id<MTLBuffer> w2buf = ds4_gpu_wrap_model_range(model_map, model_size, w2_offset, mk_bytes, &w2_inner);
        id<MTLBuffer> cbuf = ds4_gpu_wrap_model_range(model_map, model_size, conf_offset, conf_bytes, &conf_inner);
        id<MTLComputePipelineState> conf_pso = ds4_gpu_get_pipeline("kernel_dspark_draft_confidence");
        id<MTLComputePipelineState> part_pso = ds4_gpu_get_pipeline("kernel_dspark_draft_argmax_partial");
        id<MTLComputePipelineState> final_pso = ds4_gpu_get_pipeline("kernel_dspark_draft_argmax_final");
        if (!w1buf || !w2buf || !cbuf || !conf_pso || !part_pso || !final_pso) return 0;
        id<MTLCommandBuffer> cb = g_batch_cb;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        const NSUInteger feat_n = (NSUInteger)n_embd + rank;
        for (uint32_t d = 0; d < block; d++) {
            ds4_gpu_dspark_draft_args args = {
                .n_embd = n_embd, .rank = rank, .vocab = vocab, .draft = d,
                .first_prev = first_prev, .conf_min = conf_min, .min_len = min_len,
                .conf_min0 = conf_min0,
                .cal_a = g_dspark_cal_a, .cal_b = g_dspark_cal_b, .cal_tau = g_dspark_cal_tau,
                .conf_bias = g_dspark_conf_bias,
            };
            [enc setComputePipelineState:conf_pso];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(state) offset:ds4_gpu_tensor_offset(state) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(hidden) offset:ds4_gpu_tensor_offset(hidden) atIndex:2];
            [enc setBuffer:w1buf offset:(NSUInteger)w1_inner atIndex:3];
            [enc setBuffer:cbuf offset:(NSUInteger)conf_inner atIndex:4];
            [enc setThreadgroupMemoryLength:(feat_n * sizeof(float) + 15u) & ~(NSUInteger)15u atIndex:0];
            [enc setThreadgroupMemoryLength:(feat_n + 15u) & ~(NSUInteger)15u atIndex:1];
            [enc setThreadgroupMemoryLength:((feat_n / 32u) * sizeof(float) + 15u) & ~(NSUInteger)15u atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];

            [enc setComputePipelineState:part_pso];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(state) offset:ds4_gpu_tensor_offset(state) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(logits) offset:ds4_gpu_tensor_offset(logits) atIndex:2];
            [enc setBuffer:w2buf offset:(NSUInteger)w2_inner atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(partials) offset:ds4_gpu_tensor_offset(partials) atIndex:4];
            [enc setThreadgroupMemoryLength:((NSUInteger)rank + 15u) & ~(NSUInteger)15u atIndex:0];
            [enc setThreadgroupMemoryLength:(((NSUInteger)rank / 32u) * sizeof(float) + 15u) & ~(NSUInteger)15u atIndex:1];
            [enc setThreadgroupMemoryLength:tg_threads * sizeof(float) atIndex:2];
            [enc setThreadgroupMemoryLength:tg_threads * sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_partial, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];

            [enc setComputePipelineState:final_pso];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(state) offset:ds4_gpu_tensor_offset(state) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(partials) offset:ds4_gpu_tensor_offset(partials) atIndex:2];
            [enc setBytes:&n_partial length:sizeof(n_partial) atIndex:3];
            [enc setThreadgroupMemoryLength:tg_threads * sizeof(float) atIndex:0];
            [enc setThreadgroupMemoryLength:tg_threads * sizeof(uint32_t) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
    }
    return 1;
}

#define DS4_DSPARK_BF16_ROWS_GROUP 8u
#define DS4_DSPARK_BF16_ROWS_TG (8u * DS4_DSPARK_BF16_ROWS_GROUP)

uint32_t ds4_gpu_dspark_draft_bf16_partials(uint32_t vocab) {
    return (vocab + DS4_DSPARK_BF16_ROWS_TG - 1u) / DS4_DSPARK_BF16_ROWS_TG;
}

int ds4_gpu_dspark_draft_markov_bf16_tensor(
        ds4_gpu_tensor       *state,
        ds4_gpu_tensor       *partials,
        const ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *logits,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              w1_offset,
        uint64_t              w2_offset,
        uint64_t              conf_offset,
        uint32_t              n_embd,
        uint32_t              rank,
        uint32_t              vocab,
        uint32_t              block,
        int32_t               first_prev,
        float                 conf_min,
        uint32_t              min_len,
        float                 conf_min0) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t tg_threads = 256u;
    const uint32_t n_partial = ds4_gpu_dspark_draft_bf16_partials(vocab);
    const uint32_t rows_per_group = DS4_DSPARK_BF16_ROWS_GROUP;
    if (!state || !partials || !hidden || !logits || !model_map || !g_batch_cb ||
        block == 0 || block > 15 || rank == 0 || (rank % 4u) != 0 || rank > 512u ||
        n_embd == 0 || vocab == 0 || first_prev < 0 || (uint32_t)first_prev >= vocab ||
        ds4_gpu_tensor_bytes(state) < 4u * 4u + 16u * 4u + 64u * 4u + 2048u + 16u * 4u + 4u ||
        ds4_gpu_tensor_bytes(partials) < (uint64_t)n_partial * 2u * sizeof(float) ||
        ds4_gpu_tensor_bytes(hidden) < (uint64_t)block * n_embd * sizeof(float) ||
        ds4_gpu_tensor_bytes(logits) < (uint64_t)block * vocab * sizeof(float)) {
        return 0;
    }
    @autoreleasepool {
        const uint64_t mk_bytes = (uint64_t)vocab * rank * 2u;
        const uint64_t conf_bytes = ((uint64_t)n_embd + rank) * sizeof(float);
        uint64_t w1_inner = 0, w2_inner = 0, conf_inner = 0;
        id<MTLBuffer> w1buf = ds4_gpu_wrap_model_range(model_map, model_size, w1_offset, mk_bytes, &w1_inner);
        id<MTLBuffer> w2buf = ds4_gpu_wrap_model_range(model_map, model_size, w2_offset, mk_bytes, &w2_inner);
        id<MTLBuffer> cbuf = ds4_gpu_wrap_model_range(model_map, model_size, conf_offset, conf_bytes, &conf_inner);
        id<MTLComputePipelineState> conf_pso = ds4_gpu_get_pipeline("kernel_dspark_draft_confidence_bf16");
        id<MTLComputePipelineState> part_pso = ds4_gpu_get_pipeline("kernel_dspark_draft_argmax_partial_bf16");
        id<MTLComputePipelineState> final_pso = ds4_gpu_get_pipeline("kernel_dspark_draft_argmax_final");
        if (!w1buf || !w2buf || !cbuf || !conf_pso || !part_pso || !final_pso) return 0;
        id<MTLCommandBuffer> cb = g_batch_cb;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        const NSUInteger emb_bytes = ((NSUInteger)rank * sizeof(float) + 15u) & ~(NSUInteger)15u;
        for (uint32_t d = 0; d < block; d++) {
            ds4_gpu_dspark_draft_args args = {
                .n_embd = n_embd, .rank = rank, .vocab = vocab, .draft = d,
                .first_prev = first_prev, .conf_min = conf_min, .min_len = min_len,
                .conf_min0 = conf_min0,
                .cal_a = g_dspark_cal_a, .cal_b = g_dspark_cal_b, .cal_tau = g_dspark_cal_tau,
                .conf_bias = g_dspark_conf_bias,
            };
            [enc setComputePipelineState:conf_pso];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(state) offset:ds4_gpu_tensor_offset(state) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(hidden) offset:ds4_gpu_tensor_offset(hidden) atIndex:2];
            [enc setBuffer:w1buf offset:(NSUInteger)w1_inner atIndex:3];
            [enc setBuffer:cbuf offset:(NSUInteger)conf_inner atIndex:4];
            [enc setThreadgroupMemoryLength:emb_bytes atIndex:0];
            [enc setThreadgroupMemoryLength:(tg_threads / 32u) * sizeof(float) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];

            [enc setComputePipelineState:part_pso];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(state) offset:ds4_gpu_tensor_offset(state) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(logits) offset:ds4_gpu_tensor_offset(logits) atIndex:2];
            [enc setBuffer:w2buf offset:(NSUInteger)w2_inner atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(partials) offset:ds4_gpu_tensor_offset(partials) atIndex:4];
            [enc setBytes:&rows_per_group length:sizeof(rows_per_group) atIndex:5];
            [enc setThreadgroupMemoryLength:emb_bytes atIndex:0];
            [enc setThreadgroupMemoryLength:(tg_threads / 32u) * sizeof(float) atIndex:1];
            [enc setThreadgroupMemoryLength:(tg_threads / 32u) * sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_partial, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];

            [enc setComputePipelineState:final_pso];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(state) offset:ds4_gpu_tensor_offset(state) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(partials) offset:ds4_gpu_tensor_offset(partials) atIndex:2];
            [enc setBytes:&n_partial length:sizeof(n_partial) atIndex:3];
            [enc setThreadgroupMemoryLength:tg_threads * sizeof(float) atIndex:0];
            [enc setThreadgroupMemoryLength:tg_threads * sizeof(uint32_t) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
    }
    return 1;
}
