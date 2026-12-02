int ds4_gpu_muse_logit_softcap_tensor(ds4_gpu_tensor *x, uint64_t n, float scale, float cap) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n == 0 || n > UINT32_MAX || !(cap > 0.0f) || !x || !ds4_gpu_tensor_buffer(x) ||
        ds4_gpu_tensor_bytes(x) < n * sizeof(float)) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_muse_logit_softcap");
        if (!pipeline) return 0;
        const struct { uint32_t n; float scale, cap; } args = { (uint32_t)n, scale, cap };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Muse logit softcap");
    }
}
