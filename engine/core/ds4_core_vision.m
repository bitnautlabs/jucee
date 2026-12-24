typedef struct {
    uint32_t width;
    uint32_t rows;
    float eps;
} core_vision_rows_args;

static int core_vision_dispatch_rows(
        const char           *kernel,
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              width,
        uint32_t              rows,
        float                 eps,
        const char           *label) {
    uint64_t inner = 0;
    id<MTLBuffer> weight = core_gpu_weight_buffer(
            model_map, model_size, weight_offset,
            (uint64_t)width * sizeof(uint16_t), &inner, label);
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kernel);
    if (!weight || !pipeline) return 0;
    core_vision_rows_args args = { width, rows, eps };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(x)
            offset:ds4_gpu_tensor_offset(x) atIndex:1];
    [enc setBuffer:weight offset:(NSUInteger)inner atIndex:2];
    [enc setBuffer:ds4_gpu_tensor_buffer(out)
            offset:ds4_gpu_tensor_offset(out) atIndex:3];
    [enc setThreadgroupMemoryLength:8u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, label);
}

static int core_vision_dispatch_bias(
        const char           *kernel,
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *residual,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              bias_offset,
        uint32_t              width,
        uint32_t              rows,
        const char           *label) {
    uint64_t inner = 0;
    id<MTLBuffer> bias = core_gpu_weight_buffer(
            model_map, model_size, bias_offset,
            (uint64_t)width * sizeof(uint16_t), &inner, label);
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kernel);
    if (!bias || !pipeline) return 0;
    core_vision_rows_args args = { width, rows, 0.0f };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(x)
            offset:ds4_gpu_tensor_offset(x) atIndex:1];
    [enc setBuffer:bias offset:(NSUInteger)inner atIndex:2];
    if (residual) {
        [enc setBuffer:ds4_gpu_tensor_buffer(residual)
                offset:ds4_gpu_tensor_offset(residual) atIndex:3];
    }
    [enc dispatchThreads:MTLSizeMake(width, rows, 1)
         threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)width, 256u), 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, label);
}

static int core_vision_dispatch_attention(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t              rows) {
    return ds4_gpu_vision_attention_tensor(out, q, k, v, rows, 16u, 64u, 0.125f);
}
