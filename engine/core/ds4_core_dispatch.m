typedef struct {
    id<MTLBuffer> buf;
    NSUInteger    off;
} ds4_core_bind;

static bool ds4_core_bind_tensor(ds4_core_bind *b, const ds4_gpu_tensor *t, uint64_t min_bytes, const char *what) {
    if (!t || !ds4_gpu_tensor_buffer(t) || ds4_gpu_tensor_bytes(t) < min_bytes) {
        fprintf(stderr, "ds4: %s buffer is missing or undersized (%" PRIu64 " < %" PRIu64 ")\n",
                what, t ? ds4_gpu_tensor_bytes(t) : 0, min_bytes);
        return false;
    }
    b->buf = ds4_gpu_tensor_buffer(t);
    b->off = ds4_gpu_tensor_offset(t);
    return true;
}

static bool ds4_core_bind_weight(ds4_core_bind *b, const void *map, uint64_t size,
                              uint64_t offset, uint64_t bytes, const char *what) {
    uint64_t inner = 0;
    if (!map || offset > size || bytes > size - offset) {
        fprintf(stderr, "ds4: %s range is outside the mapped model\n", what);
        return false;
    }
    b->buf = ds4_gpu_wrap_model_range(map, size, offset, bytes, &inner);
    b->off = (NSUInteger)inner;
    return b->buf != nil;
}

static bool ds4_core_bind_rows(id<MTLComputeCommandEncoder> enc, NSUInteger index, ds4_gpu_tensor *const *rows,
                               const uint64_t *offset, uint64_t bytes, uint32_t n, MTLResourceUsage usage) {
    uint64_t address[DS4_GPU_BIND_ROWS_MAX];
    if (!enc || !rows || !offset || n == 0 || n > DS4_GPU_BIND_ROWS_MAX) return false;
    for (uint32_t r = 0; r < n; r++) {
        id<MTLBuffer> buf = rows[r] ? ds4_gpu_tensor_buffer(rows[r]) : nil;
        if (!buf || offset[r] > ds4_gpu_tensor_bytes(rows[r]) ||
            bytes > ds4_gpu_tensor_bytes(rows[r]) - offset[r]) return false;
        address[r] = ds4_gpu_buffer_address(buf, ds4_gpu_tensor_offset(rows[r]) + (NSUInteger)offset[r]);
        if (!address[r]) return false;
    }
    [enc setBytes:address length:(NSUInteger)n * sizeof(address[0]) atIndex:index];
    for (uint32_t r = 0; r < n; r++) [enc useResource:ds4_gpu_tensor_buffer(rows[r]) usage:usage];
    return true;
}

static int ds4_core_dispatch_pipe(id<MTLComputePipelineState> pipeline, const char *label, const void *args, size_t args_len,
                               const ds4_core_bind *binds, int n_binds, MTLSize grid, MTLSize tg) {
    if (!pipeline) return 0;
    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:args_len atIndex:0];
        for (int i = 0; i < n_binds; i++) [enc setBuffer:binds[i].buf offset:binds[i].off atIndex:(NSUInteger)(i + 1)];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, label);
    }
}
