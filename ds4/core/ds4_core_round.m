int ds4_gpu_core_round_accept_tensor(ds4_gpu_tensor *arena, const ds4_gpu_tensor *stops, uint32_t n_stops,
                                     ds4_gpu_tensor *ring, uint32_t ring_slots) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!arena || ds4_gpu_tensor_bytes(arena) < (uint64_t)DS4_GPU_ROUND_ARENA_WORDS * sizeof(uint32_t) ||
        (n_stops && (!stops || ds4_gpu_tensor_bytes(stops) < (uint64_t)n_stops * sizeof(int32_t))) ||
        (ring_slots && (!ring || ds4_gpu_tensor_bytes(ring) <
                                 (uint64_t)ring_slots * DS4_GPU_ROUND_RING_WORDS * sizeof(uint32_t)))) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_round_accept");
        if (!pipeline) return 0;
        const struct { uint32_t n_stops, ring_slots; } args = { n_stops, ring_slots };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(arena) offset:ds4_gpu_tensor_offset(arena) atIndex:1];
        const ds4_gpu_tensor *st = n_stops ? stops : arena;
        const ds4_gpu_tensor *rg = ring_slots ? ring : arena;
        [enc setBuffer:ds4_gpu_tensor_buffer(st) offset:ds4_gpu_tensor_offset(st) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(rg) offset:ds4_gpu_tensor_offset(rg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "core round accept");
    }
}
