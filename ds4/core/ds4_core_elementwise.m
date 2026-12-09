#include "ds4_core_indexer_scratch.h"

static int ds4_gpu_encode_get_rows_2b(
        id<MTLCommandBuffer> cb,
        id<MTLComputePipelineState> pipeline,
        id<MTLBuffer>        weight,
        NSUInteger           weight_offset,
        id<MTLBuffer>        tokens,
        NSUInteger           tokens_offset,
        id<MTLBuffer>        out,
        NSUInteger           out_offset,
        uint32_t             n_vocab,
        uint32_t             n_tokens,
        uint32_t             n_embd) {
    if (!cb || !pipeline || !weight || !tokens || !out || n_vocab == 0 || n_tokens == 0 || n_embd == 0) {
        return 0;
    }

    const uint64_t src_row_bytes = (uint64_t)n_embd * sizeof(uint16_t);
    const uint64_t dst_row_bytes = (uint64_t)n_embd * sizeof(float);
    const uint64_t token_bytes = (uint64_t)n_tokens * sizeof(int32_t);
    ds4_gpu_get_rows_args args = {
        .ne00t = (int32_t)n_embd,
        .ne00 = (int32_t)n_embd,
        .nb01 = src_row_bytes,
        .nb02 = (uint64_t)n_vocab * src_row_bytes,
        .nb03 = (uint64_t)n_vocab * src_row_bytes,
        .ne10 = (int32_t)n_tokens,
        .nb10 = sizeof(int32_t),
        .nb11 = token_bytes,
        .nb12 = token_bytes,
        .nb1 = dst_row_bytes,
        .nb2 = (uint64_t)n_tokens * dst_row_bytes,
        .nb3 = (uint64_t)n_tokens * dst_row_bytes,
    };

    NSUInteger nth = (NSUInteger)n_embd;
    const NSUInteger max_threads = pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > max_threads) nth = max_threads;
    if (nth == 0) nth = 1;
    const NSUInteger nw0 = ((NSUInteger)n_embd + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:weight offset:weight_offset atIndex:1];
    [enc setBuffer:tokens offset:tokens_offset atIndex:2];
    [enc setBuffer:out offset:out_offset atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nw0 * n_tokens, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_bin_f32_rows(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_bin_args   *args,
        id<MTLBuffer>               a,
        NSUInteger                  a_off,
        id<MTLBuffer>               b,
        NSUInteger                  b_off,
        id<MTLBuffer>               out,
        NSUInteger                  out_off) {
    if (!cb || !pipeline || !args || !a || !b || !out || args->ne0 <= 0 || args->ne1 <= 0) {
        return 0;
    }

    const NSUInteger nth = ds4_gpu_bin_threads((uint32_t)args->ne0, pipeline);
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:a offset:a_off atIndex:1];
    [enc setBuffer:b offset:b_off atIndex:2];
    [enc setBuffer:out offset:out_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)args->ne1,
                                          (NSUInteger)args->ne2,
                                          (NSUInteger)args->ne3)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    int64_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ds4_gpu_kargs_sum_rows;

static int ds4_gpu_encode_fill_f32_rows(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        buf,
        NSUInteger           offset,
        uint32_t             width,
        uint32_t             rows,
        float                value) {
    if (!cb || !buf || width == 0 || rows == 0 || (width & 3u) != 0) return 0;

    ds4_gpu_unary_args args = ds4_gpu_make_unary_rows_args(width, rows, 1, 0.0f, 0.0f);
    args.val = value;

    NSUInteger nth_max = g_unary_fill_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth_max > 256u) nth_max = 256u;
    NSUInteger nth = (NSUInteger)args.ne00;
    if (nth > nth_max) nth = nth_max;
    if (nth == 0) nth = 1u;
    const NSUInteger nk0 = ((NSUInteger)args.ne00 + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_unary_fill_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:buf offset:offset atIndex:1];
    [enc setBuffer:buf offset:offset atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nk0 * (NSUInteger)args.ne01,
                                          (NSUInteger)args.ne02,
                                          (NSUInteger)args.ne03)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

typedef struct {
    uint32_t raw_cap;
    uint32_t raw_start;
    uint32_t n_raw;
    uint32_t n_comp;
    uint32_t pad_rows;
    uint32_t shared_pad;
    uint32_t comp_format;
} ds4_gpu_flash_kv_stage_f16_args;

static bool ds4_gpu_flash_kv_stage_gather_ready(uint32_t head_dim) {
    return head_dim == 512u && !g_quality_mode && g_flash_kv_stage_gather_f16_pipeline != nil &&
           getenv("DS4_METAL_DISABLE_GATHERED_KV_STAGE") == NULL &&
           (ds4_gpu_device_name_contains("M3") || ds4_gpu_device_name_contains("M5"));
}

static int ds4_gpu_encode_flash_kv_stage_f16(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        raw,
        NSUInteger           raw_offset,
        uint32_t             raw_cap,
        uint32_t             raw_start,
        uint32_t             n_raw,
        id<MTLBuffer>        comp,
        NSUInteger           comp_offset,
        uint32_t             comp_format,
        uint32_t             n_comp,
        uint32_t             head_dim,
        id<MTLBuffer>        dst,
        NSUInteger           dst_offset,
        id<MTLBuffer>        mask,
        NSUInteger           mask_offset,
        id<MTLBuffer>        pad,
        NSUInteger           pad_offset,
        bool                 fuse_pad,
        bool                 shared_pad,
        bool                *did_fuse_pad,
        id<MTLBuffer>        comp_ids,
        NSUInteger           comp_ids_offset) {
    if (did_fuse_pad) *did_fuse_pad = false;
    if (comp_ids) {
        if (!cb || !raw || !comp || !dst || raw_cap == 0 || raw_start >= raw_cap ||
            n_raw == 0 || n_raw > raw_cap || n_comp == 0 ||
            (comp_format != DS4_GPU_COMP_KV_F32 && comp_format != DS4_GPU_COMP_KV_FP4_E4M3) ||
            !ds4_gpu_flash_kv_stage_gather_ready(head_dim))
            return 0;
        const bool use_pad = fuse_pad && mask != nil && pad != nil &&
            getenv("DS4_METAL_DISABLE_GATHERED_KV_PAD_FUSION") == NULL;
        ds4_gpu_flash_kv_stage_f16_args args = {
            .raw_cap = raw_cap, .raw_start = raw_start, .n_raw = n_raw, .n_comp = n_comp,
            .pad_rows = use_pad ? 32u : 0u, .shared_pad = use_pad && shared_pad ? 1u : 0u,
            .comp_format = comp_format,
        };
        const NSUInteger total = (NSUInteger)(n_raw + n_comp) * 128u + (use_pad ? 32u * 128u + 32u : 0u);
        NSUInteger nth = g_flash_kv_stage_gather_f16_pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > total) nth = total;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (g_kv_task.pending) {
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_kv_norm_task_flush()) return 0;
            enc = ds4_gpu_compute_encoder(cb);
        }
        [enc setComputePipelineState:g_flash_kv_stage_gather_f16_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:raw offset:raw_offset atIndex:1];
        [enc setBuffer:comp offset:comp_offset atIndex:2];
        [enc setBuffer:dst offset:dst_offset atIndex:3];
        [enc setBuffer:(use_pad ? mask : dst) offset:(use_pad ? mask_offset : dst_offset) atIndex:4];
        [enc setBuffer:(use_pad ? pad : dst) offset:(use_pad ? pad_offset : dst_offset) atIndex:5];
        [enc setBuffer:comp_ids offset:comp_ids_offset atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((total + nth - 1u) / nth, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (did_fuse_pad) *did_fuse_pad = use_pad;
        return 1;
    }
    if (!cb || !raw || !comp || !dst || raw_cap == 0 ||
        raw_start >= raw_cap || n_raw == 0 || n_raw > raw_cap ||
        n_comp == 0 || head_dim == 0) {
        return 0;
    }

    const bool require =
        getenv("DS4_METAL_REQUIRE_GATHERED_KV_STAGE") != NULL;
    const bool supported_shape =
        comp_format == DS4_GPU_COMP_KV_F16 && head_dim == 512u && raw_cap <= UINT32_MAX / 128u;
    const uint64_t row_vecs64 = 128u;
    const uint64_t comp_count64 = (uint64_t)n_comp * head_dim;
    const uint64_t dst_comp_inner64 =
        (uint64_t)n_raw * head_dim * sizeof(uint16_t);
    if (comp_count64 > UINT32_MAX ||
        dst_comp_inner64 > NSUIntegerMax - dst_offset) {
        return 0;
    }
    const uint64_t total_vecs64 =
        ((uint64_t)n_raw + n_comp) * row_vecs64;
    const bool valid_grid =
        total_vecs64 != 0 && total_vecs64 <= UINT32_MAX;
    const bool eligible =
        supported_shape && valid_grid && !g_quality_mode &&
        getenv("DS4_METAL_DISABLE_GATHERED_KV_STAGE") == NULL &&
        g_flash_kv_stage_f16_pipeline != nil &&
        (ds4_gpu_device_name_contains("M3") ||
         ds4_gpu_device_name_contains("M5"));
    const bool component_disabled = eligible &&
        (ds4_gpu_env_bool("DS4_METAL_DISABLE_CONTIG_F32_F16_COPY") > 0 ||
         ds4_gpu_env_bool("DS4_METAL_DISABLE_CONTIG_F16_F16_COPY") > 0);
    const bool use_fusion = eligible && !component_disabled;
    const bool use_pad_fusion =
        use_fusion && fuse_pad && mask != nil && pad != nil &&
        getenv("DS4_METAL_DISABLE_GATHERED_KV_PAD_FUSION") == NULL;
    if (require && supported_shape && !use_fusion) {
        fprintf(stderr,
                "ds4: required Metal gathered KV staging kernel was not selected\n");
        return 0;
    }

    if (use_fusion) {
        ds4_gpu_flash_kv_stage_f16_args args = {
            .raw_cap = raw_cap,
            .raw_start = raw_start,
            .n_raw = n_raw,
            .n_comp = n_comp,
            .pad_rows = use_pad_fusion ? 32u : 0u,
            .shared_pad = use_pad_fusion && shared_pad ? 1u : 0u,
        };
        const NSUInteger total_vecs = (NSUInteger)total_vecs64 +
            (use_pad_fusion ? 32u * 128u + 32u : 0u);
        NSUInteger nth =
            g_flash_kv_stage_f16_pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > total_vecs) nth = total_vecs;
        if (nth == 0) return 0;
        const NSUInteger groups = (total_vecs + nth - 1u) / nth;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (g_kv_task.pending) {
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_kv_norm_task_flush()) return 0;
            enc = ds4_gpu_compute_encoder(cb);
        }
        [enc setComputePipelineState:g_flash_kv_stage_f16_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:raw offset:raw_offset atIndex:1];
        [enc setBuffer:comp offset:comp_offset atIndex:2];
        [enc setBuffer:dst offset:dst_offset atIndex:3];
        [enc setBuffer:(use_pad_fusion ? mask : dst)
                 offset:(use_pad_fusion ? mask_offset : dst_offset)
                atIndex:4];
        [enc setBuffer:(use_pad_fusion ? pad : dst)
                 offset:(use_pad_fusion ? pad_offset : dst_offset)
                atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (did_fuse_pad) *did_fuse_pad = use_pad_fusion;
        return 1;
    }

    if (!ds4_gpu_encode_copy_raw_ring_to_f16(cb,
                                              raw,
                                              raw_offset,
                                              raw_cap,
                                              raw_start,
                                              n_raw,
                                              head_dim,
                                              dst,
                                              dst_offset)) {
        return 0;
    }
    return ds4_gpu_encode_copy_to_f16_1d(
        cb,
        comp,
        comp_offset,
        comp_format,
        dst,
        dst_offset + (NSUInteger)dst_comp_inner64,
        (uint32_t)comp_count64);
}

typedef struct {
    int32_t  n_embd;
    int32_t  n_vocab;
    int32_t  n_tokens;
    uint64_t src_row_bytes;
    uint64_t dst_row_bytes;
    uint64_t token_stride;
} ds4_gpu_get_rows_q8_0_args;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ds4_gpu_repeat_args;

typedef struct {
    int32_t  nk0;
    int32_t  ne01;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ds4_gpu_set_rows_args;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  dim;
} ds4_gpu_concat_args;

typedef struct {
    int64_t  nk0;
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    int64_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ds4_gpu_cpy_args;

static ds4_gpu_cpy_args ds4_gpu_make_cpy_1d_args(
        uint32_t n,
        uint64_t src_elem,
        uint64_t dst_elem) {
    return (ds4_gpu_cpy_args) {
        .nk0 = (int64_t)n,
        .ne00 = (int64_t)n,
        .ne01 = 1,
        .ne02 = 1,
        .ne03 = 1,
        .nb00 = src_elem,
        .nb01 = (uint64_t)n * src_elem,
        .nb02 = (uint64_t)n * src_elem,
        .nb03 = (uint64_t)n * src_elem,
        .ne0 = (int64_t)n,
        .ne1 = 1,
        .ne2 = 1,
        .ne3 = 1,
        .nb0 = dst_elem,
        .nb1 = (uint64_t)n * dst_elem,
        .nb2 = (uint64_t)n * dst_elem,
        .nb3 = (uint64_t)n * dst_elem,
    };
}

static NSUInteger ds4_gpu_cpy_threads(uint32_t n, id<MTLComputePipelineState> pipeline) {
    NSUInteger nth = 32u;
    const NSUInteger max_threads = pipeline.maxTotalThreadsPerThreadgroup;
    while (nth < (NSUInteger)n && nth < max_threads) nth *= 2u;
    if (nth > max_threads) nth = max_threads;
    if (nth > (NSUInteger)n) nth = (NSUInteger)n;
    return nth ? nth : 1u;
}

typedef struct {
    uint32_t n;
} ds4_gpu_add_flat_args;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    int32_t  top_k;
    uint32_t causal_start;
    uint32_t causal_ratio;
} ds4_gpu_kargs_argsort;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    int32_t  top_k;
    int32_t  len;
    uint32_t causal_start;
    uint32_t causal_ratio;
    uint32_t block_width;
    uint32_t block_top_k;
} ds4_gpu_kargs_argsort_merge;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    scale;
    float    max_bias;
    float    m0;
    float    m1;
    int32_t  n_head_log2;
} ds4_gpu_softmax_args;

int ds4_gpu_tensor_copy4(ds4_gpu_tensor *const dst[4], const uint64_t dst_off[4],
                         const ds4_gpu_tensor *const src[4], const uint64_t src_off[4],
                         const uint64_t bytes[4], uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!g_batch_cb || n == 0 || n > 4) return 0;
    uint32_t cnt[4] = {0, 0, 0, 0};
    uint64_t total = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!dst[i] || !src[i] || (bytes[i] % 16u) != 0 || (dst_off[i] % 16u) != 0 ||
            (src_off[i] % 16u) != 0 ||
            dst_off[i] > ds4_gpu_tensor_bytes(dst[i]) || bytes[i] > ds4_gpu_tensor_bytes(dst[i]) - dst_off[i] ||
            src_off[i] > ds4_gpu_tensor_bytes(src[i]) || bytes[i] > ds4_gpu_tensor_bytes(src[i]) - src_off[i] ||
            bytes[i] / 16u > UINT32_MAX) {
            return 0;
        }
        cnt[i] = (uint32_t)(bytes[i] / 16u);
        total += cnt[i];
    }
    if (total == 0) return 1;
    if (total > UINT32_MAX) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = ds4_gpu_get_pipeline("kernel_copy4_f4");
        if (!pso) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
        [enc setComputePipelineState:pso];
        [enc setBytes:cnt length:sizeof(cnt) atIndex:0];
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t k = i < n ? i : 0;
            [enc setBuffer:ds4_gpu_tensor_buffer(dst[k])
                    offset:ds4_gpu_tensor_offset(dst[k]) + (NSUInteger)dst_off[k] atIndex:1 + 2 * i];
            [enc setBuffer:ds4_gpu_tensor_buffer(src[k])
                    offset:ds4_gpu_tensor_offset(src[k]) + (NSUInteger)src_off[k] atIndex:2 + 2 * i];
        }
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)total + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(g_batch_cb, enc);
    }
    return 1;
}

int ds4_gpu_comp_rows_to_f16_tensor(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src,
                                    uint32_t src_format, uint32_t rows) {
    if (!dst || !src) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (rows == 0) return 1;
    DS4MetalTensor *d = ds4_gpu_tensor_obj(dst);
    const DS4MetalTensor *s = ds4_gpu_tensor_const_obj(src);
    const uint64_t row_bytes = src_format == DS4_GPU_COMP_KV_F32 ? 2048u :
                               src_format == DS4_GPU_COMP_KV_F16 ? 1024u :
                               src_format == DS4_GPU_COMP_KV_FP4_E4M3 ? DS4_GPU_FP4_E4M3_ROW512_BYTES : 0u;
    const uint64_t src_bytes = (uint64_t)rows * row_bytes;
    if (!src_bytes || src_bytes > s.bytes || (uint64_t)rows * 1024u > d.bytes || rows > UINT32_MAX / 512u) return 0;
    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || !ds4_gpu_encode_copy_to_f16_1d(cb, s.buffer, (NSUInteger)s.offset, src_format,
                                                   d.buffer, (NSUInteger)d.offset, rows * 512u)) return 0;
        return ds4_gpu_finish_command_buffer(cb, owned, "compressed rows to F16");
    }
}

int ds4_gpu_tensor_copy_f32_to_f16(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                   const ds4_gpu_tensor *src, uint64_t src_offset,
                                   uint64_t count) {
    if (!dst || !src) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    DS4MetalTensor *d = ds4_gpu_tensor_obj(dst);
    const DS4MetalTensor *s = ds4_gpu_tensor_const_obj(src);
    if (count == 0) return 1;
    if (count > UINT64_MAX / sizeof(float) ||
        count > UINT64_MAX / sizeof(uint16_t)) {
        return 0;
    }
    const uint64_t src_bytes = count * sizeof(float);
    const uint64_t dst_bytes = count * sizeof(uint16_t);
    if (src_offset > s.bytes || src_bytes > s.bytes - src_offset ||
        dst_offset > d.bytes || dst_bytes > d.bytes - dst_offset) {
        return 0;
    }

    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        uint64_t done = 0;
        int ok = 1;
        while (done < count && ok) {
            uint64_t chunk64 = count - done;
            if (chunk64 > UINT32_MAX) chunk64 = UINT32_MAX;
            const uint32_t chunk = (uint32_t)chunk64;
            ok = ds4_gpu_encode_cpy_f32_f16_1d(
                    cb,
                    s.buffer,
                    (NSUInteger)(s.offset + src_offset + done * sizeof(float)),
                    d.buffer,
                    (NSUInteger)(d.offset + dst_offset + done * sizeof(uint16_t)),
                    chunk);
            done += chunk;
        }
        if (ok) ok = ds4_gpu_finish_command_buffer(cb, owned, "tensor f32 to f16 copy");
        return ok;
    }
}

static int ds4_gpu_tensor_copy_halves(ds4_gpu_tensor *dst, uint64_t dst_offset, uint64_t dst_elem,
                                      const ds4_gpu_tensor *src, uint64_t src_offset, uint64_t src_elem,
                                      uint64_t count, id<MTLComputePipelineState> pipeline,
                                      const char *label) {
    if (!dst || !src) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!pipeline) return 0;
    DS4MetalTensor *d = ds4_gpu_tensor_obj(dst);
    const DS4MetalTensor *s = ds4_gpu_tensor_const_obj(src);
    if (count == 0) return 1;
    if (count > UINT64_MAX / src_elem || count > UINT64_MAX / dst_elem) return 0;
    const uint64_t src_bytes = count * src_elem, dst_bytes = count * dst_elem;
    if (src_offset > s.bytes || src_bytes > s.bytes - src_offset ||
        dst_offset > d.bytes || dst_bytes > d.bytes - dst_offset) {
        return 0;
    }
    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        uint64_t done = 0;
        while (done < count) {
            uint64_t chunk64 = count - done;
            if (chunk64 > UINT32_MAX - 255u) chunk64 = UINT32_MAX - 255u;
            const uint32_t n = (uint32_t)chunk64;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&n length:sizeof(n) atIndex:0];
            [enc setBuffer:s.buffer offset:(NSUInteger)(s.offset + src_offset + done * src_elem) atIndex:1];
            [enc setBuffer:d.buffer offset:(NSUInteger)(d.offset + dst_offset + done * dst_elem) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255u) / 256u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            done += n;
        }
        return ds4_gpu_finish_command_buffer(cb, owned, label);
    }
}

int ds4_gpu_tensor_copy_f32_high_half(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                      const ds4_gpu_tensor *src, uint64_t src_offset,
                                      uint64_t count) {
    return ds4_gpu_tensor_copy_halves(dst, dst_offset, sizeof(uint16_t), src, src_offset, sizeof(float),
                                      count, g_cpy_f32_bf16_pipeline, "tensor f32 high-half copy");
}

int ds4_gpu_tensor_copy_high_half_f32(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                      const ds4_gpu_tensor *src, uint64_t src_offset,
                                      uint64_t count) {
    return ds4_gpu_tensor_copy_halves(dst, dst_offset, sizeof(float), src, src_offset, sizeof(uint16_t),
                                      count, g_cpy_bf16_f32_pipeline, "tensor high-half f32 copy");
}

int ds4_gpu_tensor_copy_f32_bf16_rne(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                     const ds4_gpu_tensor *src, uint64_t src_offset,
                                     uint64_t count) {
    return ds4_gpu_tensor_copy_halves(dst, dst_offset, sizeof(uint16_t), src, src_offset, sizeof(float),
                                      count, g_cpy_f32_bf16_rne_pipeline, "tensor f32 to bf16 rne copy");
}

int ds4_gpu_pack_slot_rows_f32_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *slots,
        uint32_t                n_rows,
        uint32_t                width,
        uint32_t                n_slots,
        uint32_t                slot_cap) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !slots || n_rows == 0 || width == 0 || n_slots == 0 ||
        slot_cap == 0 || n_rows > slot_cap) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> slotsbuf = ds4_gpu_tensor_buffer(slots);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        uint64_t row_bytes = 0;
        uint64_t slot_plane_bytes = 0;
        uint64_t slots_bytes = 0;
        uint64_t out_rows = 0;
        uint64_t out_bytes = 0;
        if ((uint64_t)width > UINT64_MAX / sizeof(float)) return 0;
        row_bytes = (uint64_t)width * sizeof(float);
        if ((uint64_t)slot_cap > UINT64_MAX / row_bytes) return 0;
        slot_plane_bytes = (uint64_t)slot_cap * row_bytes;
        if ((uint64_t)n_slots > UINT64_MAX / slot_plane_bytes) return 0;
        slots_bytes = (uint64_t)n_slots * slot_plane_bytes;
        if ((uint64_t)n_rows > UINT64_MAX / n_slots) return 0;
        out_rows = (uint64_t)n_rows * n_slots;
        if (out_rows > UINT64_MAX / row_bytes) return 0;
        out_bytes = out_rows * row_bytes;
        if (!slotsbuf || !outbuf ||
            ds4_gpu_tensor_bytes(slots) < slots_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal slot-row pack received undersized buffers\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!ds4_gpu_encode_cpy_f32_f32_3d_src_strided(cb,
                                                        slotsbuf,
                                                        ds4_gpu_tensor_offset(slots),
                                                        outbuf,
                                                        ds4_gpu_tensor_offset(out),
                                                        width,
                                                        n_slots,
                                                        n_rows,
                                                        sizeof(float),
                                                        slot_plane_bytes,
                                                        row_bytes,
                                                        row_bytes,
                                                        (uint64_t)n_slots * row_bytes)) {
            return 0;
        }
        if (!ds4_gpu_finish_command_buffer(cb, owned, "slot-row pack")) return 0;
    }

    return 1;
}

static uint64_t ds4_gpu_q8_0_row_bytes(uint32_t n_embd) {
    return (((uint64_t)n_embd + 31u) / 32u) * 34u;
}

static int ds4_gpu_q8_0_table_bytes(
        uint32_t  n_vocab,
        uint32_t  n_embd,
        uint64_t *bytes_out) {
    if (!bytes_out || n_vocab == 0 || n_embd == 0) return 0;
    const uint64_t row_bytes = ds4_gpu_q8_0_row_bytes(n_embd);
    if (row_bytes != 0 && (uint64_t)n_vocab > UINT64_MAX / row_bytes) return 0;
    *bytes_out = (uint64_t)n_vocab * row_bytes;
    return 1;
}

static int ds4_gpu_quant_table_bytes(
        uint32_t  type,
        uint32_t  n_vocab,
        uint32_t  n_embd,
        uint64_t *bytes_out) {
    if (!bytes_out || n_vocab == 0 || n_embd == 0) return 0;
    uint64_t row_bytes = 0;
    if (!ds4_gpu_quant_row_bytes(type, n_embd, &row_bytes)) return 0;
    if (row_bytes != 0 && (uint64_t)n_vocab > UINT64_MAX / row_bytes) return 0;
    *bytes_out = (uint64_t)n_vocab * row_bytes;
    return 1;
}

static int ds4_gpu_encode_get_rows_q8_0(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        weight,
        NSUInteger           weight_offset,
        id<MTLBuffer>        tokens,
        NSUInteger           tokens_offset,
        const int32_t       *single_token,
        id<MTLBuffer>        out,
        NSUInteger           out_offset,
        uint32_t             n_vocab,
        uint32_t             n_tokens,
        uint32_t             n_embd) {
    if (!cb || !weight || !out || n_vocab == 0 || n_tokens == 0 || n_embd == 0) {
        return 0;
    }
    if (!tokens && (!single_token || n_tokens != 1)) {
        return 0;
    }

    ds4_gpu_get_rows_q8_0_args args = {
        .n_embd = (int32_t)n_embd,
        .n_vocab = (int32_t)n_vocab,
        .n_tokens = (int32_t)n_tokens,
        .src_row_bytes = ds4_gpu_q8_0_row_bytes(n_embd),
        .dst_row_bytes = (uint64_t)n_embd * sizeof(float),
        .token_stride = sizeof(int32_t),
    };

    NSUInteger nth = 32u;
    const NSUInteger max_threads = g_get_rows_q8_0_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > max_threads) nth = max_threads;
    if (nth == 0) nth = 1;
    const NSUInteger nblocks = ((NSUInteger)n_embd + 31u) / 32u;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_get_rows_q8_0_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:weight offset:weight_offset atIndex:1];
    if (tokens) {
        [enc setBuffer:tokens offset:tokens_offset atIndex:2];
    } else {
        [enc setBytes:single_token length:sizeof(*single_token) atIndex:2];
    }
    [enc setBuffer:out offset:out_offset atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nblocks, n_tokens, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_get_rows_quant(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        weight,
        NSUInteger           weight_offset,
        uint32_t             weight_type,
        id<MTLBuffer>        tokens,
        NSUInteger           tokens_offset,
        const int32_t       *single_token,
        id<MTLBuffer>        out,
        NSUInteger           out_offset,
        uint32_t             n_vocab,
        uint32_t             n_tokens,
        uint32_t             n_embd) {
    if (weight_type == DS4_METAL_TENSOR_Q8_0) {
        return ds4_gpu_encode_get_rows_q8_0(cb,
                                            weight,
                                            weight_offset,
                                            tokens,
                                            tokens_offset,
                                            single_token,
                                            out,
                                            out_offset,
                                            n_vocab,
                                            n_tokens,
                                            n_embd);
    }
    if (!cb || !weight || !out || n_vocab == 0 || n_tokens == 0 || n_embd == 0) {
        return 0;
    }
    if (!tokens && (!single_token || n_tokens != 1)) {
        return 0;
    }

    uint64_t src_row_bytes = 0;
    if (!ds4_gpu_quant_row_bytes(weight_type, n_embd, &src_row_bytes)) return 0;
    ds4_gpu_get_rows_q8_0_args args = {
        .n_embd = (int32_t)n_embd,
        .n_vocab = (int32_t)n_vocab,
        .n_tokens = (int32_t)n_tokens,
        .src_row_bytes = src_row_bytes,
        .dst_row_bytes = (uint64_t)n_embd * sizeof(float),
        .token_stride = sizeof(int32_t),
    };

    id<MTLComputePipelineState> pipeline = nil;
    NSUInteger block_width = 0;
    if (weight_type == DS4_METAL_TENSOR_Q4_0) {
        pipeline = g_get_rows_q4_0_pipeline;
        block_width = 32u;
    } else if (weight_type == DS4_METAL_TENSOR_Q4_K) {
        pipeline = g_get_rows_q4_K_pipeline;
        block_width = 256u;
    }
    if (!pipeline || block_width == 0) return 0;

    NSUInteger nth = block_width;
    const NSUInteger max_threads = pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > max_threads) nth = max_threads;
    if (nth == 0) nth = 1;
    const NSUInteger nblocks = ((NSUInteger)n_embd + block_width - 1u) / block_width;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:weight offset:weight_offset atIndex:1];
    if (tokens) {
        [enc setBuffer:tokens offset:tokens_offset atIndex:2];
    } else {
        [enc setBytes:single_token length:sizeof(*single_token) atIndex:2];
    }
    [enc setBuffer:out offset:out_offset atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nblocks, n_tokens, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_repeat_hc_embedding(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        rows,
        NSUInteger           rows_offset,
        id<MTLBuffer>        out,
        NSUInteger           out_offset,
        uint32_t             n_tokens,
        uint32_t             n_embd,
        uint32_t             n_hc) {
    if (!cb || !rows || !out || n_tokens == 0 || n_embd == 0 || n_hc == 0) return 0;

    const uint64_t embd_bytes = (uint64_t)n_embd * sizeof(float);
    ds4_gpu_repeat_args args = {
        .ne00 = (int32_t)n_embd,
        .ne01 = 1,
        .ne02 = (int32_t)n_tokens,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = embd_bytes,
        .nb02 = embd_bytes,
        .nb03 = (uint64_t)n_tokens * embd_bytes,
        .ne0 = (int32_t)n_embd,
        .ne1 = (int32_t)n_hc,
        .ne2 = (int32_t)n_tokens,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = embd_bytes,
        .nb2 = (uint64_t)n_hc * embd_bytes,
        .nb3 = (uint64_t)n_tokens * n_hc * embd_bytes,
    };

    NSUInteger nth = (NSUInteger)n_embd;
    const NSUInteger max_threads = g_repeat_f32_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > max_threads) nth = max_threads;
    if (nth == 0) nth = 1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:g_repeat_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:rows offset:rows_offset atIndex:1];
    [enc setBuffer:out offset:out_offset atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_hc, n_tokens, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

int ds4_gpu_embed_token_q8_0_tensor(
        ds4_gpu_tensor *out,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || n_vocab == 0 || token >= n_vocab || n_embd == 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t out_bytes = (uint64_t)n_embd * sizeof(float);
        if (!outbuf || ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal Q8_0 embedding received undersized output buffer\n");
            return 0;
        }

        uint64_t weight_bytes = 0;
        if (!ds4_gpu_q8_0_table_bytes(n_vocab, n_embd, &weight_bytes) ||
            weight_offset > model_size ||
            weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal Q8_0 embedding range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        uint32_t token_for_kernel = token;
        id<MTLBuffer> wbuf = nil;
        const bool exact_token_row =
            getenv("DS4_METAL_DISABLE_TOKEN_EMBED_EXACT_VIEW") == NULL;
        if (exact_token_row) {
            const uint64_t row_bytes = ds4_gpu_q8_0_row_bytes(n_embd);
            const uint64_t token_rel = (uint64_t)token * row_bytes;
            if (token_rel > weight_bytes || row_bytes > weight_bytes - token_rel) {
                fprintf(stderr, "ds4: Metal Q8_0 embedding token row is outside the mapped table\n");
                return 0;
            }
            wbuf = ds4_gpu_wrap_model_exact_range(model_map,
                                                  model_size,
                                                  weight_offset + token_rel,
                                                  row_bytes,
                                                  &inner_offset);
            token_for_kernel = 0;
        } else {
            wbuf = ds4_gpu_wrap_model_range(model_map,
                                            model_size,
                                            weight_offset,
                                            weight_bytes,
                                            &inner_offset);
        }
        if (!wbuf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const int32_t token_i32 = (int32_t)token_for_kernel;
        if (!ds4_gpu_encode_get_rows_q8_0(cb,
                                           wbuf,
                                           (NSUInteger)inner_offset,
                                           nil,
                                           0,
                                           &token_i32,
                                           outbuf,
                                           ds4_gpu_tensor_offset(out),
                                           n_vocab,
                                           1,
                                           n_embd)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "q8_0 embed token")) return 0;
    }

    return 1;
}

int ds4_gpu_embed_tokens_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !tokens || !model_map || n_vocab == 0 || n_tokens == 0 || n_embd == 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> tokbuf = ds4_gpu_tensor_buffer(tokens);
        const uint64_t out_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
        const uint64_t token_bytes = (uint64_t)n_tokens * sizeof(int32_t);
        if (!outbuf || !tokbuf ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(tokens) < token_bytes) {
            fprintf(stderr, "ds4: Metal Q8_0 batched embedding received undersized buffers\n");
            return 0;
        }

        uint64_t weight_bytes = 0;
        if (!ds4_gpu_q8_0_table_bytes(n_vocab, n_embd, &weight_bytes) ||
            weight_offset > model_size ||
            weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal Q8_0 batched embedding range is outside the mapped model\n");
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

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_get_rows_q8_0(cb,
                                           wbuf,
                                           (NSUInteger)inner_offset,
                                           tokbuf,
                                           ds4_gpu_tensor_offset(tokens),
                                           NULL,
                                           outbuf,
                                           ds4_gpu_tensor_offset(out),
                                           n_vocab,
                                           n_tokens,
                                           n_embd)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "q8_0 embed tokens")) return 0;
    }

    return 1;
}

int ds4_gpu_embed_token_quant_tensor(
        ds4_gpu_tensor *out,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          weight_type,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd) {
    if (weight_type == DS4_METAL_TENSOR_Q8_0) {
        return ds4_gpu_embed_token_q8_0_tensor(out,
                                               model_map,
                                               model_size,
                                               weight_offset,
                                               n_vocab,
                                               token,
                                               n_embd);
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || n_vocab == 0 || token >= n_vocab || n_embd == 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t out_bytes = (uint64_t)n_embd * sizeof(float);
        if (!outbuf || ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal quant embedding received undersized output buffer\n");
            return 0;
        }

        uint64_t weight_bytes = 0;
        uint64_t row_bytes = 0;
        if (!ds4_gpu_quant_table_bytes(weight_type, n_vocab, n_embd, &weight_bytes) ||
            !ds4_gpu_quant_row_bytes(weight_type, n_embd, &row_bytes) ||
            weight_offset > model_size ||
            weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal quant embedding range is outside the mapped model\n");
            return 0;
        }

        const uint64_t token_rel = (uint64_t)token * row_bytes;
        if (token_rel > weight_bytes || row_bytes > weight_bytes - token_rel) {
            fprintf(stderr, "ds4: Metal quant embedding token row is outside the mapped table\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf =
            ds4_gpu_wrap_model_exact_range(model_map,
                                           model_size,
                                           weight_offset + token_rel,
                                           row_bytes,
                                           &inner_offset);
        if (!wbuf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const int32_t token_i32 = 0;
        if (!ds4_gpu_encode_get_rows_quant(cb,
                                           wbuf,
                                           (NSUInteger)inner_offset,
                                           weight_type,
                                           nil,
                                           0,
                                           &token_i32,
                                           outbuf,
                                           ds4_gpu_tensor_offset(out),
                                           n_vocab,
                                           1,
                                           n_embd)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "quant embed token")) return 0;
    }

    return 1;
}

int ds4_gpu_embed_tokens_quant_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd) {
    if (weight_type == DS4_METAL_TENSOR_Q8_0) {
        return ds4_gpu_embed_tokens_q8_0_tensor(out,
                                                tokens,
                                                model_map,
                                                model_size,
                                                weight_offset,
                                                n_vocab,
                                                n_tokens,
                                                n_embd);
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !tokens || !model_map || n_vocab == 0 || n_tokens == 0 || n_embd == 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> tokbuf = ds4_gpu_tensor_buffer(tokens);
        const uint64_t out_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
        const uint64_t token_bytes = (uint64_t)n_tokens * sizeof(int32_t);
        if (!outbuf || !tokbuf ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(tokens) < token_bytes) {
            fprintf(stderr, "ds4: Metal quant batched embedding received undersized buffers\n");
            return 0;
        }

        uint64_t weight_bytes = 0;
        if (!ds4_gpu_quant_table_bytes(weight_type, n_vocab, n_embd, &weight_bytes) ||
            weight_offset > model_size ||
            weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal quant batched embedding range is outside the mapped model\n");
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

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_get_rows_quant(cb,
                                           wbuf,
                                           (NSUInteger)inner_offset,
                                           weight_type,
                                           tokbuf,
                                           ds4_gpu_tensor_offset(tokens),
                                           NULL,
                                           outbuf,
                                           ds4_gpu_tensor_offset(out),
                                           n_vocab,
                                           n_tokens,
                                           n_embd)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "quant embed tokens")) return 0;
    }

    return 1;
}

int ds4_gpu_embed_token_hc_tensor(
        ds4_gpu_tensor *out_hc,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd,
        uint32_t          n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || !model_map || n_vocab == 0 || token >= n_vocab || n_embd == 0 || n_hc == 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out_hc);
        const uint64_t out_bytes = (uint64_t)n_embd * n_hc * sizeof(float);
        if (!outbuf || ds4_gpu_tensor_bytes(out_hc) < out_bytes) {
            fprintf(stderr, "ds4: Metal graph embedding received undersized HC output buffer\n");
            return 0;
        }

        const uint64_t weight_bytes = (uint64_t)n_vocab * n_embd * sizeof(uint16_t);
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal graph embedding range is outside the mapped model\n");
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

        const NSUInteger row_bytes = (NSUInteger)n_embd * sizeof(float);
        if (!ds4_gpu_ensure_scratch_buffer(&g_embed_rows_buffer,
                                             &g_embed_rows_bytes,
                                             row_bytes,
                                             "ds4_embed_rows")) {
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const int32_t token_i32 = (int32_t)token;
        const uint64_t src_row_bytes = (uint64_t)n_embd * sizeof(uint16_t);
        const uint64_t dst_row_bytes = (uint64_t)n_embd * sizeof(float);
        ds4_gpu_get_rows_args args = {
            .ne00t = (int32_t)n_embd,
            .ne00 = (int32_t)n_embd,
            .nb01 = src_row_bytes,
            .nb02 = (uint64_t)n_vocab * src_row_bytes,
            .nb03 = (uint64_t)n_vocab * src_row_bytes,
            .ne10 = 1,
            .nb10 = sizeof(int32_t),
            .nb11 = sizeof(int32_t),
            .nb12 = sizeof(int32_t),
            .nb1 = dst_row_bytes,
            .nb2 = dst_row_bytes,
            .nb3 = dst_row_bytes,
        };
        NSUInteger nth = (NSUInteger)n_embd;
        const NSUInteger max_threads = g_get_rows_f16_pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > max_threads) nth = max_threads;
        if (nth == 0) nth = 1;
        const NSUInteger nw0 = ((NSUInteger)n_embd + nth - 1u) / nth;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_get_rows_f16_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
        [enc setBytes:&token_i32 length:sizeof(token_i32) atIndex:2];
        [enc setBuffer:g_embed_rows_buffer offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(nw0, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_encode_repeat_hc_embedding(cb,
                                                  g_embed_rows_buffer,
                                                  0,
                                                  outbuf,
                                                  ds4_gpu_tensor_offset(out_hc),
                                                  1,
                                                  n_embd,
                                                  n_hc)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "graph embed token")) return 0;
    }

    return 1;
}

#define DS4_GPU_TOPK_RANK_SHARED_MAX_ROWS 16u

static uint32_t ds4_gpu_topk_select_min(void) {
    const char *v = getenv("DS4_METAL_TOPK_SELECT_MIN");
    return v ? (uint32_t)strtoul(v, NULL, 10) : 16384u;
}

static id<MTLComputePipelineState> ds4_gpu_topk_sort_pipeline(void) {
    static id<MTLComputePipelineState> shuffle;
    if (getenv("DS4_METAL_DISABLE_TOPK_SHUFFLE")) return g_argsort_f32_i32_desc_pipeline;
    if (!shuffle) {
        shuffle = ds4_gpu_get_pipeline("kernel_argsort_f32_i32_desc_shuffle");
        if (shuffle) fprintf(stderr, "ds4: Metal non-causal top-k sorts on the bitonic network's shuffle instance\n");
    }
    return shuffle ? shuffle : g_argsort_f32_i32_desc_pipeline;
}

static int ds4_gpu_indexer_ensure_geometric_scratch(id<MTLBuffer> __strong *buffer, NSUInteger *capacity,
                                                    uint64_t bytes, const char *label) {
    if (*buffer && *capacity >= bytes) return 1;
    if (*buffer && g_batch_cb) [g_transient_buffers addObject:*buffer];
    return ds4_gpu_ensure_scratch_buffer(buffer, capacity, (NSUInteger)ds4_indexer_scratch_capacity(bytes), label);
}

static int ds4_gpu_indexer_topk_tensor_slice(
        ds4_gpu_tensor       *selected,
        const ds4_gpu_tensor *scores,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k,
        uint32_t                causal_start,
        uint32_t                causal_ratio,
        uint64_t                selected_offset,
        uint64_t                scores_offset,
        bool                    geometric_scratch,
        uint32_t                rank_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !scores || n_comp == 0 || n_tokens == 0 || top_k == 0 || top_k > n_comp) return 0;

    @autoreleasepool {
        id<MTLComputePipelineState> sort_pipeline = causal_ratio ?
            ds4_gpu_get_pipeline(getenv("DS4_METAL_DISABLE_V41_TOPK_SHUFFLE") ?
                "kernel_argsort_f32_i32_desc_causal" : "kernel_argsort_f32_i32_desc_causal_shuffle") :
            ds4_gpu_topk_sort_pipeline();
        id<MTLComputePipelineState> merge_pipeline = causal_ratio ?
            ds4_gpu_get_pipeline(top_k == 512u && !getenv("DS4_METAL_DISABLE_V41_TOPK_PREFIX") ?
                "kernel_argsort_merge_f32_i32_desc_causal_prefix" :
                "kernel_argsort_merge_f32_i32_desc_causal") : g_argsort_merge_f32_i32_desc_pipeline;
        if (!sort_pipeline || !merge_pipeline) return 0;
        const uint64_t score_bytes = (uint64_t)n_comp * n_tokens * sizeof(float);
        const uint64_t selected_bytes = (uint64_t)top_k * n_tokens * sizeof(uint32_t);
        id<MTLBuffer> scorebuf = ds4_gpu_tensor_buffer(scores);
        id<MTLBuffer> selbuf = ds4_gpu_tensor_buffer(selected);
        const uint64_t score_size = ds4_gpu_tensor_bytes(scores), sel_size = ds4_gpu_tensor_bytes(selected);
        if (!scorebuf || !selbuf ||
            scores_offset > score_size || score_bytes > score_size - scores_offset ||
            selected_offset > sel_size || selected_bytes > sel_size - selected_offset) {
            fprintf(stderr, "ds4: Metal graph indexer top-k received undersized buffers\n");
            return 0;
        }
        const NSUInteger score_off = ds4_gpu_tensor_offset(scores) + (NSUInteger)scores_offset;
        const NSUInteger sel_off = ds4_gpu_tensor_offset(selected) + (NSUInteger)selected_offset;
        NSUInteger max_threads = g_argsort_f32_i32_desc_pipeline.maxTotalThreadsPerThreadgroup;
        if (max_threads == 0) max_threads = 256;
        int32_t nth = 1;
        while ((uint32_t)nth < n_comp && (uint64_t)2u * (uint64_t)nth <= (uint64_t)max_threads) {
            nth *= 2;
        }
        if (causal_ratio && (sort_pipeline.maxTotalThreadsPerThreadgroup < (NSUInteger)nth ||
            (causal_start + 1u) / causal_ratio <= (uint32_t)nth / 2u)) return 0;
        if (!causal_ratio && sort_pipeline.maxTotalThreadsPerThreadgroup < (NSUInteger)nth)
            sort_pipeline = g_argsort_f32_i32_desc_pipeline;
        const int32_t npr = (int32_t)((n_comp + (uint32_t)nth - 1u) / (uint32_t)nth);
        const int32_t block_top_k = (int32_t)(top_k < (uint32_t)nth ? top_k : (uint32_t)nth);
        int32_t work_width = (int32_t)top_k;
        if (npr > 1) {
            const int32_t last_block = (int32_t)n_comp - (npr - 1) * nth;
            work_width = (npr - 1) * block_top_k + (last_block < block_top_k ? last_block : block_top_k);
        }
        const uint64_t scratch_row_bytes = (uint64_t)work_width * sizeof(uint32_t);
        const bool one_pass = npr <= 1;
        const uint64_t scratch_bytes = one_pass ? scratch_row_bytes * n_tokens :
            2u * scratch_row_bytes * n_tokens;
        if (!(geometric_scratch ?
              ds4_gpu_indexer_ensure_geometric_scratch(&g_indexer_topk_buffer, &g_indexer_topk_bytes,
                                                       scratch_bytes, "ds4_indexer_topk") :
              ds4_gpu_ensure_scratch_buffer(&g_indexer_topk_buffer, &g_indexer_topk_bytes,
                                            (NSUInteger)scratch_bytes, "ds4_indexer_topk"))) {
            return 0;
        }

        ds4_gpu_kargs_argsort args = {
            .ne00 = (int32_t)n_comp,
            .ne01 = (int32_t)n_tokens,
            .ne02 = 1,
            .ne03 = 1,
            .nb00 = sizeof(float),
            .nb01 = (uint64_t)n_comp * sizeof(float),
            .nb02 = (uint64_t)n_comp * n_tokens * sizeof(float),
            .nb03 = (uint64_t)n_comp * n_tokens * sizeof(float),
            .ne0 = work_width,
            .ne1 = (int32_t)n_tokens,
            .ne2 = 1,
            .ne3 = 1,
            .top_k = block_top_k,
            .causal_start = causal_start,
            .causal_ratio = causal_ratio,
        };
        const NSUInteger smem = (((NSUInteger)nth * (sizeof(int32_t) + sizeof(float))) + 15u) & ~(NSUInteger)15u;

        static id<MTLComputePipelineState> select_pipeline, select_sort_pipeline;
        bool use_select = !causal_ratio && !one_pass && top_k <= (uint32_t)block_top_k && npr <= 1024 &&
                          n_comp >= ds4_gpu_topk_select_min() &&
                          !getenv("DS4_METAL_DISABLE_TOPK_SELECT") && !getenv("DS4_METAL_DISABLE_TOPK_RANK");
        if (use_select && !select_pipeline)
            select_pipeline = ds4_gpu_get_pipeline("kernel_argsort_select_f32_i32_desc");
        if (use_select && !select_sort_pipeline)
            select_sort_pipeline = ds4_gpu_get_pipeline("kernel_argsort_f32_i32_desc_shuffle");
        use_select = use_select && select_pipeline && select_sort_pipeline &&
                     select_sort_pipeline.maxTotalThreadsPerThreadgroup >= (NSUInteger)nth;
        if (use_select) sort_pipeline = select_sort_pipeline;

        static id<MTLComputePipelineState> rank_pipeline, rank_shared_pipeline, rank_shared_sort_pipeline;
        int rank_mode = getenv("DS4_METAL_DISABLE_TOPK_RANK") ? 0 :
                        getenv("DS4_METAL_TOPK_RANK_CHECK") ? 2 : 1;
        if (rank_mode && !rank_pipeline)
            rank_pipeline = ds4_gpu_get_pipeline("kernel_argsort_rank_f32_i32_desc");
        if (!rank_pipeline) rank_mode = 0;
        const bool use_rank = rank_mode != 0 && !causal_ratio && !one_pass &&
                              top_k <= (uint32_t)block_top_k;
        const NSUInteger rank_shared_bytes = ((NSUInteger)work_width * sizeof(float) + 15u) & ~(NSUInteger)15u;
        bool use_rank_shared = use_rank && rank_mode == 1 && !use_select &&
                               rank_rows <= DS4_GPU_TOPK_RANK_SHARED_MAX_ROWS &&
                               rank_shared_bytes <= [g_device maxThreadgroupMemoryLength] &&
                               !getenv("DS4_METAL_DISABLE_TOPK_RANK_SHARED");
        if (use_rank_shared && !rank_shared_pipeline)
            rank_shared_pipeline = ds4_gpu_get_pipeline("kernel_argsort_rank_shared_f32_i32_desc");
        if (use_rank_shared && !rank_shared_sort_pipeline)
            rank_shared_sort_pipeline = ds4_gpu_get_pipeline("kernel_argsort_f32_i32_desc_shuffle_values");
        if (use_rank_shared && (!rank_shared_pipeline || !rank_shared_sort_pipeline)) {
            fprintf(stderr, "ds4: Metal indexer top-k shared rank pipelines are missing\n");
            return 0;
        }
        use_rank_shared = use_rank_shared &&
                          rank_shared_sort_pipeline.maxTotalThreadsPerThreadgroup >= (NSUInteger)nth;
        if (use_rank_shared) sort_pipeline = rank_shared_sort_pipeline;

        id<MTLBuffer> rank_check = nil, ref = nil;
        if (use_rank && rank_mode == 2) {
            rank_check = [g_device newBufferWithLength:(NSUInteger)selected_bytes
                                               options:MTLResourceStorageModeShared];
            if (rank_check)
                ref = [g_device newBufferWithLength:(NSUInteger)selected_bytes options:MTLResourceStorageModeShared];
            if (!rank_check || !ref) {
                fprintf(stderr, "ds4: Metal indexer top-k could not allocate rank-check buffers\n");
                return 0;
            }
        }

        NSUInteger cur_off = 0;
        NSUInteger next_off = (NSUInteger)scratch_row_bytes * n_tokens;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:sort_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:scorebuf offset:score_off atIndex:1];
        [enc setBuffer:one_pass ? selbuf : g_indexer_topk_buffer
              offset:one_pass ? sel_off : cur_off
             atIndex:2];
        [enc setThreadgroupMemoryLength:smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)npr * n_tokens, 1, 1)
             threadsPerThreadgroup:MTLSizeMake((NSUInteger)nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        struct {
            int32_t  n_runs, run_len, last_len, work_width, top_k;
            uint64_t nb01;
        } rank_args = {
            .n_runs = npr,
            .run_len = block_top_k,
            .last_len = work_width - (npr - 1) * block_top_k,
            .work_width = work_width,
            .top_k = (int32_t)top_k,
            .nb01 = (uint64_t)n_comp * sizeof(float),
        };
        if (use_rank) {
            id<MTLBuffer> rank_dst = rank_check ? rank_check : selbuf;
            const NSUInteger rank_off = rank_check ? 0 : sel_off;
            enc = ds4_gpu_compute_encoder(cb);
            if (use_rank_shared) {
                static bool rank_shared_logged;
                if (!rank_shared_logged) {
                    rank_shared_logged = true;
                    fprintf(stderr, "ds4: indexer top-k ranks %u candidates in threadgroup memory (shared rank)\n",
                            n_comp);
                }
                NSUInteger rank_threads = ((NSUInteger)block_top_k + 31u) & ~(NSUInteger)31u;
                if (rank_threads > rank_shared_pipeline.maxTotalThreadsPerThreadgroup)
                    rank_threads = rank_shared_pipeline.maxTotalThreadsPerThreadgroup;
                [enc setComputePipelineState:rank_shared_pipeline];
                [enc setBytes:&rank_args length:sizeof(rank_args) atIndex:0];
                [enc setBuffer:g_indexer_topk_buffer offset:cur_off atIndex:1];
                [enc setBuffer:g_indexer_topk_buffer offset:next_off atIndex:2];
                [enc setBuffer:rank_dst offset:rank_off atIndex:3];
                [enc setThreadgroupMemoryLength:rank_shared_bytes atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)npr, n_tokens, 1)
                     threadsPerThreadgroup:MTLSizeMake(rank_threads, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                if (!ds4_gpu_finish_command_buffer(cb, owned, "indexer top-k")) return 0;
                return 1;
            }
            [enc setComputePipelineState:use_select ? select_pipeline : rank_pipeline];
            [enc setBytes:&rank_args length:sizeof(rank_args) atIndex:0];
            [enc setBuffer:scorebuf offset:score_off atIndex:1];
            [enc setBuffer:g_indexer_topk_buffer offset:cur_off atIndex:2];
            [enc setBuffer:rank_dst offset:rank_off atIndex:3];
            if (use_select) {
                NSUInteger select_threads = select_pipeline.maxTotalThreadsPerThreadgroup;
                if (select_threads > 1024u) select_threads = 1024u;
                [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(select_threads, 1, 1)];
            } else {
                [enc dispatchThreads:MTLSizeMake((NSUInteger)work_width, n_tokens, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            if (rank_mode == 1) {
                if (!ds4_gpu_finish_command_buffer(cb, owned, "indexer top-k")) return 0;
                return 1;
            }
        }

        int32_t len = block_top_k;
        while (len < work_width) {
            const int32_t nm = (work_width + 2 * len - 1) / (2 * len);
            const bool final_merge = nm == 1;
            NSUInteger merge_threads = merge_pipeline.maxTotalThreadsPerThreadgroup;
            if (merge_threads == 0 || merge_threads > 512u) merge_threads = 512u;
            if (merge_threads > (NSUInteger)len) merge_threads = (NSUInteger)len;
            if (merge_threads == 0) merge_threads = 1;

            ds4_gpu_kargs_argsort_merge merge_args = {
                .ne00 = (int64_t)n_comp,
                .ne01 = (int64_t)n_tokens,
                .ne02 = 1,
                .ne03 = 1,
                .nb00 = sizeof(float),
                .nb01 = (uint64_t)n_comp * sizeof(float),
                .nb02 = (uint64_t)n_comp * n_tokens * sizeof(float),
                .nb03 = (uint64_t)n_comp * n_tokens * sizeof(float),
                .ne0 = work_width,
                .ne1 = (int32_t)n_tokens,
                .ne2 = 1,
                .ne3 = 1,
                .top_k = nm == 1 ? (int32_t)top_k : work_width,
                .len = len,
                .causal_start = causal_start,
                .causal_ratio = causal_ratio,
                .block_width = (uint32_t)nth,
                .block_top_k = (uint32_t)block_top_k,
            };

            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:merge_pipeline];
            [enc setBytes:&merge_args length:sizeof(merge_args) atIndex:0];
            [enc setBuffer:scorebuf offset:score_off atIndex:1];
            [enc setBuffer:g_indexer_topk_buffer offset:cur_off atIndex:2];
            [enc setBuffer:final_merge ? selbuf : g_indexer_topk_buffer
                  offset:final_merge ? sel_off : next_off
                 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nm * n_tokens, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(merge_threads, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            const NSUInteger tmp = cur_off;
            cur_off = next_off;
            next_off = tmp;
            len <<= 1;
        }

        if (rank_check) {
            if (g_batch_cb && cb == g_batch_cb) ds4_gpu_close_batch_encoder();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:selbuf sourceOffset:sel_off
                        toBuffer:ref destinationOffset:0 size:(NSUInteger)selected_bytes];
            [blit endEncoding];
            const uint64_t n = (uint64_t)top_k * n_tokens;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                if (done.status == MTLCommandBufferStatusError) return;
                const int32_t *a = (const int32_t *)[ref contents];
                const int32_t *b = (const int32_t *)[rank_check contents];
                uint64_t diff = 0;
                for (uint64_t i = 0; i < n; i++) diff += a[i] != b[i];
                static uint64_t checks, mismatches;
                checks++;
                if (diff) mismatches++;
                if (diff || (checks % 256u) == 0u)
                    fprintf(stderr, "ds4: top-k rank check: %llu of %llu differ "
                            "(%llu of %llu calls differed)\n",
                            (unsigned long long)diff, (unsigned long long)n,
                            (unsigned long long)mismatches, (unsigned long long)checks);
            }];
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "indexer top-k")) return 0;
    }

    return 1;
}

static int ds4_gpu_indexer_topk_tensor_impl(ds4_gpu_tensor *selected, const ds4_gpu_tensor *scores,
                                          uint32_t n_comp, uint32_t n_tokens, uint32_t top_k,
                                          uint32_t causal_start, uint32_t causal_ratio) {
    return ds4_gpu_indexer_topk_tensor_slice(selected, scores, n_comp, n_tokens, top_k,
                                           causal_start, causal_ratio, 0, 0, false, n_tokens);
}

int ds4_gpu_indexer_topk_tensor(ds4_gpu_tensor *selected, const ds4_gpu_tensor *scores,
                               uint32_t n_comp, uint32_t n_tokens, uint32_t top_k) {
    return ds4_gpu_indexer_topk_tensor_impl(selected, scores, n_comp, n_tokens, top_k, 0, 0);
}

typedef struct {
    uint32_t n;
    uint32_t rows;
    uint32_t top_k;
    uint32_t pass;
    uint32_t parity;
    uint32_t n_tg;
} ds4_gpu_kargs_core_topk_select;

static bool ds4_gpu_core_topk_select_enabled(void) {
    const int disable = ds4_gpu_env_bool("DS4_METAL_DISABLE_V41_TOPK_SELECT");
    if (disable > 0) return false;
    if (disable == 0) return true;
    return ds4_gpu_device_is_m5_apple_silicon();
}

int ds4_gpu_core_indexer_topk_select_tensor(
        ds4_gpu_tensor       *selected,
        const ds4_gpu_tensor *scores,
        uint32_t              n_comp,
        uint32_t              n_tokens,
        uint32_t              top_k) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_core_topk_select_enabled()) return 0;
    if (!selected || !scores || n_comp < 16384u || n_comp > (1u << 23) ||
        n_tokens == 0 || top_k == 0 || top_k > 2048u || top_k > n_comp) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> hist = ds4_gpu_get_pipeline("kernel_core_topk_select_hist");
        id<MTLComputePipelineState> count = ds4_gpu_get_pipeline("kernel_core_topk_select_count");
        id<MTLComputePipelineState> write = ds4_gpu_get_pipeline("kernel_core_topk_select_write");
        id<MTLComputePipelineState> sort = ds4_gpu_get_pipeline("kernel_core_topk_select_sort");
        id<MTLComputePipelineState> zero = ds4_gpu_get_pipeline("kernel_core_topk_select_zero");
        if (!hist || !count || !write || !sort || !zero ||
            hist.maxTotalThreadsPerThreadgroup < 1024u || count.maxTotalThreadsPerThreadgroup < 1024u ||
            write.maxTotalThreadsPerThreadgroup < 1024u || sort.maxTotalThreadsPerThreadgroup < 1024u) return 0;
        const uint64_t score_bytes = (uint64_t)n_comp * n_tokens * sizeof(float);
        const uint64_t selected_bytes = (uint64_t)top_k * n_tokens * sizeof(uint32_t);
        id<MTLBuffer> scorebuf = ds4_gpu_tensor_buffer(scores);
        id<MTLBuffer> selbuf = ds4_gpu_tensor_buffer(selected);
        if (!scorebuf || !selbuf ||
            ds4_gpu_tensor_bytes(scores) < score_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes) return 0;
        const NSUInteger score_off = ds4_gpu_tensor_offset(scores);
        const NSUInteger sel_off = ds4_gpu_tensor_offset(selected);
        const uint32_t n_tg = (n_comp + 2047u) / 2048u;
        const NSUInteger state_off = (NSUInteger)n_tokens * 4u * 2048u * sizeof(uint32_t);
        const NSUInteger counts_off = state_off + (NSUInteger)n_tokens * 4u * sizeof(uint32_t);
        const NSUInteger bytes = counts_off + (NSUInteger)n_tokens * 4096u * 2u * sizeof(uint32_t);
        id<MTLBuffer> before = g_topk_select_buffer;
        if (!ds4_gpu_ensure_scratch_buffer(&g_topk_select_buffer, &g_topk_select_bytes, bytes,
                                           "ds4_topk_select")) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const bool taped = g_tape_rec != nil;
        const bool need_zero = taped || g_topk_select_buffer != before || n_tokens != g_topk_select_rows;
        ds4_gpu_kargs_core_topk_select args = {n_comp, n_tokens, top_k, 0,
                                               taped ? 0u : g_topk_select_parity, n_tg};
        if (taped) {
            if (g_tape_slot == 0u) g_topk_select_rows = 0u;
        } else {
            g_topk_select_parity ^= 1u;
            g_topk_select_rows = n_tokens;
        }
        id<MTLComputeCommandEncoder> enc;
        if (need_zero) {
            const uint32_t words = taped ? (uint32_t)(state_off / sizeof(uint32_t)) :
                (uint32_t)(g_topk_select_bytes / sizeof(uint32_t));
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:zero];
            [enc setBuffer:g_topk_select_buffer offset:0 atIndex:0];
            [enc setBytes:&words length:sizeof(words) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((words + 255u) / 256u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        for (args.pass = 0; args.pass < 3u; args.pass++) {
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:hist];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:scorebuf offset:score_off atIndex:1];
            [enc setBuffer:g_topk_select_buffer offset:0 atIndex:2];
            [enc setThreadgroupMemoryLength:2048u * sizeof(uint32_t) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, n_tokens, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:count];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:scorebuf offset:score_off atIndex:1];
        [enc setBuffer:g_topk_select_buffer offset:0 atIndex:2];
        [enc setBuffer:g_topk_select_buffer offset:state_off atIndex:3];
        [enc setBuffer:g_topk_select_buffer offset:counts_off atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, n_tokens, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:write];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:scorebuf offset:score_off atIndex:1];
        [enc setBuffer:g_topk_select_buffer offset:state_off atIndex:2];
        [enc setBuffer:g_topk_select_buffer offset:counts_off atIndex:3];
        [enc setBuffer:selbuf offset:sel_off atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, n_tokens, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        id<MTLComputePipelineState> sort512 = top_k <= 512u ?
            ds4_gpu_get_pipeline("kernel_core_topk_select_sort512") : nil;
        if (sort512 && sort512.maxTotalThreadsPerThreadgroup < 512u) sort512 = nil;
        enc = ds4_gpu_compute_encoder(cb);
        if (sort512) {
            [enc setComputePipelineState:sort512];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:scorebuf offset:score_off atIndex:1];
            [enc setBuffer:selbuf offset:sel_off atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        } else {
            [enc setComputePipelineState:sort];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:scorebuf offset:score_off atIndex:1];
            [enc setBuffer:selbuf offset:sel_off atIndex:2];
            [enc setThreadgroupMemoryLength:2u * 2048u * sizeof(uint32_t) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "indexer top-k radix select") ? 1 : 0;
    }
}

int ds4_gpu_indexer_topk_chunked_tensor(ds4_gpu_tensor *picked, const ds4_gpu_tensor *scores,
                                       uint32_t n_comp, uint32_t rows, uint32_t top_k, uint32_t chunk_rows) {
    if (!chunk_rows || !rows) return 0;
    for (uint32_t at = 0; at < rows;) {
        const uint32_t count = rows - at < chunk_rows ? rows - at : chunk_rows;
        const uint64_t picked_offset = (uint64_t)at * top_k * sizeof(uint32_t);
        const uint64_t score_offset = (uint64_t)at * n_comp * sizeof(float);
        if (!ds4_gpu_indexer_topk_tensor_slice(picked, scores, n_comp, count, top_k, 0, 0,
                                              picked_offset, score_offset, true, rows))
            return 0;
        at += count;
    }
    return 1;
}

int ds4_gpu_indexer_topk_rows_tensor(ds4_gpu_tensor *selected, const ds4_gpu_tensor *scores,
                                     uint32_t n_comp, uint32_t n_tokens, uint32_t top_k,
                                     uint32_t causal_start, uint32_t causal_ratio) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !scores || !n_comp || !n_tokens || !top_k || !causal_ratio ||
        n_tokens > UINT32_MAX - causal_start) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_argsort_f32_i32_desc_causal_rows");
        if (!pipeline) return 0;
        const uint64_t last = ((uint64_t)causal_start + n_tokens) / causal_ratio;
        const uint32_t widest = last < n_comp ? (uint32_t)last : n_comp;
        NSUInteger network = 1;
        while (network < widest) network *= 2u;
        NSUInteger one_row_max = g_argsort_f32_i32_desc_pipeline.maxTotalThreadsPerThreadgroup;
        if (one_row_max == 0) one_row_max = 256;
        if (network > one_row_max || network > pipeline.maxTotalThreadsPerThreadgroup) return 0;
        id<MTLBuffer> scorebuf = ds4_gpu_tensor_buffer(scores);
        id<MTLBuffer> selbuf = ds4_gpu_tensor_buffer(selected);
        if (!scorebuf || !selbuf ||
            ds4_gpu_tensor_bytes(scores) < (uint64_t)n_comp * n_tokens * sizeof(float) ||
            ds4_gpu_tensor_bytes(selected) < (uint64_t)top_k * n_tokens * sizeof(int32_t)) {
            fprintf(stderr, "ds4: Metal graph indexer top-k rows received undersized buffers\n");
            return 0;
        }
        ds4_gpu_kargs_argsort args = {
            .ne00 = (int32_t)n_comp,
            .ne01 = (int32_t)n_tokens,
            .ne02 = 1,
            .ne03 = 1,
            .nb00 = sizeof(float),
            .nb01 = (uint64_t)n_comp * sizeof(float),
            .nb02 = (uint64_t)n_comp * n_tokens * sizeof(float),
            .nb03 = (uint64_t)n_comp * n_tokens * sizeof(float),
            .ne0 = (int32_t)top_k,
            .ne1 = (int32_t)n_tokens,
            .ne2 = 1,
            .ne3 = 1,
            .top_k = (int32_t)top_k,
            .causal_start = causal_start,
            .causal_ratio = causal_ratio,
        };
        const NSUInteger smem = ((network * (sizeof(int32_t) + sizeof(float))) + 15u) & ~(NSUInteger)15u;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:scorebuf offset:ds4_gpu_tensor_offset(scores) atIndex:1];
        [enc setBuffer:selbuf offset:ds4_gpu_tensor_offset(selected) atIndex:2];
        [enc setThreadgroupMemoryLength:smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(network, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "indexer top-k rows") ? 1 : 0;
    }
}

int ds4_gpu_topk_values_tensor(ds4_gpu_tensor *selected,
                               ds4_gpu_tensor *values,
                               const ds4_gpu_tensor *scores,
                               uint32_t n_comp,
                               uint32_t top_k) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !values || !scores || !g_topk_f32_i32_values_pipeline ||
        n_comp == 0u || top_k == 0u || top_k > n_comp) {
        return 0;
    }
    const uint64_t score_bytes = (uint64_t)n_comp * sizeof(float);
    const uint64_t result_bytes = (uint64_t)top_k * sizeof(uint32_t);
    id<MTLBuffer> scorebuf = ds4_gpu_tensor_buffer(scores);
    id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
    id<MTLBuffer> valuesbuf = ds4_gpu_tensor_buffer(values);
    if (!scorebuf || !selectedbuf || !valuesbuf ||
        ds4_gpu_tensor_bytes(scores) < score_bytes ||
        ds4_gpu_tensor_bytes(selected) < result_bytes ||
        ds4_gpu_tensor_bytes(values) < result_bytes) {
        fprintf(stderr, "ds4: Metal compact top-k received undersized buffers\n");
        return 0;
    }

    @autoreleasepool {
        struct { uint32_t n, k; } args = {n_comp, top_k};
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_topk_f32_i32_values_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:scorebuf offset:ds4_gpu_tensor_offset(scores) atIndex:1];
        [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:2];
        [enc setBuffer:valuesbuf offset:ds4_gpu_tensor_offset(values) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "compact top-k values")) return 0;
    }
    return 1;
}

int ds4_gpu_rows_argmax_tensor(
        ds4_gpu_tensor       *out_idx,
        const ds4_gpu_tensor *x,
        uint32_t              n_cols,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_idx || !x || n_cols == 0 || n_rows == 0 ||
        ds4_gpu_tensor_bytes(out_idx) < (uint64_t)n_rows * sizeof(int32_t) ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * n_cols * sizeof(float)) {
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pso = ds4_gpu_get_pipeline("kernel_rows_argmax_f32");
        if (!pso) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const NSUInteger nt = 1024u;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pso];
        [enc setBytes:&n_cols length:sizeof(n_cols) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(out_idx) offset:ds4_gpu_tensor_offset(out_idx) atIndex:2];
        [enc setThreadgroupMemoryLength:nt * sizeof(float) atIndex:0];
        [enc setThreadgroupMemoryLength:nt * sizeof(uint32_t) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "rows argmax")) return 0;
    }
    return 1;
}

int ds4_gpu_repeat_hc_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *row,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !row || n_embd == 0 || n_hc == 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> rowbuf = ds4_gpu_tensor_buffer(row);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t row_bytes = (uint64_t)n_embd * sizeof(float);
        const uint64_t out_bytes = row_bytes * n_hc;
        if (!rowbuf || !outbuf ||
            ds4_gpu_tensor_bytes(row) < row_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal HC repeat received undersized buffers\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!ds4_gpu_encode_repeat_hc_embedding(cb,
                                                  rowbuf,
                                                  ds4_gpu_tensor_offset(row),
                                                  outbuf,
                                                  ds4_gpu_tensor_offset(out),
                                                  1,
                                                  n_embd,
                                                  n_hc)) {
            return 0;
        }
        if (!ds4_gpu_finish_command_buffer(cb, owned, "HC repeat")) return 0;
    }

    return 1;
}

static void ds4_gpu_set_rows_thread_shape(
        uint32_t    width,
        NSUInteger *nth_out,
        NSUInteger *nrptg_out) {
    const NSUInteger nk0 = width ? (NSUInteger)width : 1u;
    const NSUInteger max_threads = g_set_rows_f32_i32_pipeline
        ? (NSUInteger)g_set_rows_f32_i32_pipeline.maxTotalThreadsPerThreadgroup
        : 1024u;

    NSUInteger nth = 32u;
    while (nth < nk0 && nth < max_threads) {
        nth *= 2u;
    }

    NSUInteger nrptg = 1u;
    if (nth > nk0) {
        nrptg = (nth + nk0 - 1u) / nk0;
        nth = nk0;
        if (nrptg * nth > max_threads) {
            nrptg--;
        }
    }

    if (nth > nk0) nth = nk0;
    if (nth == 0u) nth = 1u;
    if (nrptg == 0u) nrptg = 1u;

    *nth_out = nth;
    *nrptg_out = nrptg;
}

static int ds4_gpu_encode_f16_round_copy_for_raw_store(
        id<MTLCommandBuffer>   cb,
        const ds4_gpu_tensor *src,
        uint32_t               n) {
    id<MTLBuffer> srcbuf = ds4_gpu_tensor_buffer(src);
    const uint64_t src_bytes = (uint64_t)n * sizeof(float);
    if (!srcbuf || ds4_gpu_tensor_bytes(src) < src_bytes) {
        fprintf(stderr, "ds4: Metal raw KV store received undersized source buffer\n");
        return 0;
    }
    if (!ds4_gpu_ensure_scratch_buffer(&g_f16_round_scratch_buffer,
                                         &g_f16_round_scratch_bytes,
                                         (NSUInteger)n * sizeof(uint16_t),
                                         "ds4_f16_round_scratch") ||
        !ds4_gpu_ensure_scratch_buffer(&g_raw_store_round_buffer,
                                         &g_raw_store_round_bytes,
                                         (NSUInteger)n * sizeof(float),
                                         "ds4_raw_store_round")) {
        return 0;
    }

    if (!ds4_gpu_encode_cpy_f32_f16_1d(cb,
                                         srcbuf,
                                         ds4_gpu_tensor_offset(src),
                                         g_f16_round_scratch_buffer,
                                         0,
                                         n)) {
        return 0;
    }
    return ds4_gpu_encode_cpy_f16_f32_1d(cb,
                                           g_f16_round_scratch_buffer,
                                           0,
                                           g_raw_store_round_buffer,
                                           0,
                                           n);
}

static int ds4_gpu_encode_set_rows_f32_i32(
        id<MTLCommandBuffer> cb,
        ds4_gpu_tensor    *dst,
        id<MTLBuffer>        srcbuf,
        NSUInteger           src_off,
        const int32_t       *rows,
        uint32_t             n_rows,
        uint32_t             dst_rows,
        uint32_t             width) {
    id<MTLBuffer> dstbuf = ds4_gpu_tensor_buffer(dst);
    const uint64_t dst_bytes = (uint64_t)dst_rows * width * sizeof(float);
    const uint64_t src_bytes = (uint64_t)n_rows * width * sizeof(float);
    if (!dstbuf || !srcbuf || !rows || n_rows == 0 || width == 0 ||
        ds4_gpu_tensor_bytes(dst) < dst_bytes ||
        src_bytes > NSUIntegerMax - src_off) {
        fprintf(stderr, "ds4: Metal DS4 set_rows received invalid buffers\n");
        return 0;
    }

    const uint64_t row_bytes = (uint64_t)width * sizeof(float);
    const uint64_t rows_bytes = (uint64_t)n_rows * sizeof(int32_t);
    ds4_gpu_set_rows_args args = {
        .nk0 = (int32_t)width,
        .ne01 = (int32_t)n_rows,
        .nb01 = row_bytes,
        .nb02 = (uint64_t)n_rows * row_bytes,
        .nb03 = (uint64_t)n_rows * row_bytes,
        .ne11 = 1,
        .ne12 = 1,
        .nb10 = sizeof(int32_t),
        .nb11 = rows_bytes,
        .nb12 = rows_bytes,
        .nb1 = row_bytes,
        .nb2 = (uint64_t)dst_rows * row_bytes,
        .nb3 = (uint64_t)dst_rows * row_bytes,
    };

    NSUInteger nth;
    NSUInteger nrptg;
    ds4_gpu_set_rows_thread_shape(width, &nth, &nrptg);

    id<MTLBuffer> rowsbuf = nil;
    if (rows_bytes > 4096u) {
        rowsbuf = ds4_gpu_new_transient_buffer((NSUInteger)rows_bytes, "ds4_set_rows_indices");
        if (!rowsbuf) return 0;
        memcpy([rowsbuf contents], rows, (NSUInteger)rows_bytes);
    }

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_set_rows_f32_i32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:srcbuf offset:src_off atIndex:1];
    if (rowsbuf) {
        [enc setBuffer:rowsbuf offset:0 atIndex:2];
    } else {
        [enc setBytes:rows length:(NSUInteger)rows_bytes atIndex:2];
    }
    [enc setBuffer:dstbuf offset:ds4_gpu_tensor_offset(dst) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_rows + nrptg - 1u) / nrptg, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, nrptg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static int ds4_gpu_encode_add_f32_1d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        a,
        NSUInteger           a_off,
        id<MTLBuffer>        b,
        NSUInteger           b_off,
        id<MTLBuffer>        out,
        NSUInteger           out_off,
        uint32_t             n) {
    if (!cb || !a || !b || !out || n == 0) return 0;

    ds4_gpu_add_flat_args args = { .n = n };
    NSUInteger nth = g_add2_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > 256u) nth = 256u;
    if (nth > (NSUInteger)n) nth = (NSUInteger)n;
    if (nth == 0u) nth = 1u;
    const NSUInteger groups = ((NSUInteger)n + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_add2_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:a offset:a_off atIndex:1];
    [enc setBuffer:b offset:b_off atIndex:2];
    [enc setBuffer:out offset:out_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

int ds4_gpu_store_raw_kv_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                row,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!raw_cache || !kv || raw_cap == 0 || row >= raw_cap || head_dim == 0 || raw_cap > INT32_MAX) return 0;

    @autoreleasepool {
        const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
        if (ds4_gpu_tensor_bytes(raw_cache) < raw_bytes) {
            fprintf(stderr, "ds4: Metal raw KV store received undersized destination buffer\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const int32_t row_i32 = (int32_t)row;
        if (!ds4_gpu_encode_f16_round_copy_for_raw_store(cb, kv, head_dim) ||
            !ds4_gpu_encode_set_rows_f32_i32(cb, raw_cache,
                                               g_raw_store_round_buffer,
                                               0,
                                               &row_i32,
                                               1,
                                               raw_cap,
                                               head_dim)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "raw KV DS4 set_rows store")) return 0;
    }

    return 1;
}

int ds4_gpu_store_raw_kv_batch_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!raw_cache || !kv || raw_cap == 0 || n_tokens == 0 || head_dim == 0 || raw_cap > INT32_MAX) return 0;

    @autoreleasepool {
        const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
        if (ds4_gpu_tensor_bytes(raw_cache) < raw_bytes) {
            fprintf(stderr, "ds4: Metal raw KV batch store received undersized destination buffer\n");
            return 0;
        }

        int32_t rows_stack[512];
        int32_t *rows = rows_stack;
        if (n_tokens > (uint32_t)(sizeof(rows_stack) / sizeof(rows_stack[0]))) {
            rows = malloc((size_t)n_tokens * sizeof(*rows));
            if (!rows) {
                fprintf(stderr, "ds4: failed to allocate raw KV set_rows index list\n");
                return 0;
            }
        }
        for (uint32_t t = 0; t < n_tokens; t++) {
            rows[t] = (int32_t)((pos0 + t) % raw_cap);
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) {
            if (rows != rows_stack) free(rows);
            return 0;
        }

        const uint64_t n = (uint64_t)n_tokens * head_dim;
        const int ok = n <= UINT32_MAX &&
            ds4_gpu_encode_f16_round_copy_for_raw_store(cb, kv, (uint32_t)n) &&
            ds4_gpu_encode_set_rows_f32_i32(cb, raw_cache,
                                               g_raw_store_round_buffer,
                                               0,
                                               rows,
                                               n_tokens,
                                               raw_cap,
                                               head_dim);
        if (rows != rows_stack) free(rows);
        if (!ok) return 0;

        if (!ds4_gpu_finish_command_buffer(cb, owned, "raw KV batch DS4 set_rows store")) return 0;
    }

    return 1;
}

typedef struct {
    uint32_t n_total;
    uint32_t width;
    uint32_t ratio;
    uint32_t pos0;
} ds4_gpu_cpy_tile_rows_args;

static int ds4_gpu_encode_cpy_ape_tile_rows(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        ape,
        NSUInteger           ape_off,
        uint32_t             ape_type,
        id<MTLBuffer>        dst,
        uint32_t             width,
        uint32_t             ratio,
        uint32_t             pos0,
        uint32_t             n_tokens) {
    if (!cb || !ape || !dst || width == 0 || ratio == 0 || n_tokens == 0) return 0;
    const uint64_t n_total64 = (uint64_t)n_tokens * width;
    if (n_total64 > UINT32_MAX) return 0;
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
        ape_type == 1u ? "kernel_cpy_tile_rows_f16_f32" : "kernel_cpy_tile_rows_f32_f32");
    if (!pipeline) return 0;
    ds4_gpu_cpy_tile_rows_args args = { (uint32_t)n_total64, width, ratio, pos0 };
    const NSUInteger nth = 256;
    const NSUInteger groups = ((NSUInteger)args.n_total + nth - 1u) / nth;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ape offset:ape_off atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

int ds4_gpu_compressor_store_batch_tensor(
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kv || !sc || !state_kv || !state_score || !model_map ||
        head_dim == 0 || ratio == 0 || n_tokens == 0 ||
        (ape_type != 0u && ape_type != 1u)) {
        return 0;
    }

    @autoreleasepool {
        const uint32_t coff = ratio == 4u ? 2u : 1u;
        const uint32_t width = coff * head_dim;
        const uint32_t state_rows = coff * ratio;
        const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
        const uint64_t kv_bytes = (uint64_t)n_tokens * width * sizeof(float);
        const uint64_t state_bytes = (uint64_t)state_rows * width * sizeof(float);
        const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;

        if (ape_offset > model_size || ape_bytes > model_size - ape_offset) {
            fprintf(stderr, "ds4: Metal compressor batch APE range is outside the mapped model\n");
            return 0;
        }

        id<MTLBuffer> kvbuf = ds4_gpu_tensor_buffer(kv);
        id<MTLBuffer> scbuf = ds4_gpu_tensor_buffer(sc);
        if (!kvbuf || !scbuf ||
            ds4_gpu_tensor_bytes(kv) < kv_bytes ||
            ds4_gpu_tensor_bytes(sc) < kv_bytes ||
            ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
            ds4_gpu_tensor_bytes(state_score) < state_bytes) {
            fprintf(stderr, "ds4: Metal compressor batch store received undersized buffers\n");
            return 0;
        }

        uint64_t ape_inner = 0;
        id<MTLBuffer> apebuf = ds4_gpu_wrap_model_range(model_map, model_size, ape_offset, ape_bytes, &ape_inner);
        if (!apebuf) return 0;

        const uint64_t total_elems64 = (uint64_t)n_tokens * width;
        if (total_elems64 > UINT32_MAX || state_rows > INT32_MAX) {
            fprintf(stderr, "ds4: Metal compressor batch store received too many elements\n");
            return 0;
        }
        const uint32_t total_elems = (uint32_t)total_elems64;
        const NSUInteger scratch_bytes = (NSUInteger)total_elems * sizeof(float);
        if (!ds4_gpu_ensure_scratch_buffer(&g_compressor_store_ape_buffer,
                                             &g_compressor_store_ape_bytes,
                                             scratch_bytes,
                                             "ds4_compressor_store_ape") ||
            !ds4_gpu_ensure_scratch_buffer(&g_compressor_store_score_buffer,
                                             &g_compressor_store_score_bytes,
                                             scratch_bytes,
                                             "ds4_compressor_store_score")) {
            return 0;
        }

        int32_t rows_stack[16];
        int32_t *rows = rows_stack;
        if (n_tokens > (uint32_t)(sizeof(rows_stack) / sizeof(rows_stack[0]))) {
            rows = malloc((size_t)n_tokens * sizeof(*rows));
            if (!rows) {
                fprintf(stderr, "ds4: failed to allocate compressor set_rows index list\n");
                return 0;
            }
        }
        for (uint32_t t = 0; t < n_tokens; t++) {
            const uint32_t pos_mod = (pos0 + t) % ratio;
            rows[t] = (int32_t)(ratio == 4u ? ratio + pos_mod : pos_mod);
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) {
            if (rows != rows_stack) free(rows);
            return 0;
        }

        int ok = ds4_gpu_encode_cpy_ape_tile_rows(cb, apebuf, (NSUInteger)ape_inner, ape_type,
                                                  g_compressor_store_ape_buffer,
                                                  width, ratio, pos0, n_tokens);

        if (ok) {
            ok = ds4_gpu_encode_add_f32_1d(cb,
                                             scbuf,
                                             ds4_gpu_tensor_offset(sc),
                                             g_compressor_store_ape_buffer,
                                             0,
                                             g_compressor_store_score_buffer,
                                             0,
                                             total_elems);
        }
        if (ok) {
            ok = ds4_gpu_encode_set_rows_f32_i32(cb,
                                                   state_kv,
                                                   kvbuf,
                                                   ds4_gpu_tensor_offset(kv),
                                                   rows,
                                                   n_tokens,
                                                   state_rows,
                                                   width);
        }
        if (ok) {
            ok = ds4_gpu_encode_set_rows_f32_i32(cb,
                                                   state_score,
                                                   g_compressor_store_score_buffer,
                                                   0,
                                                   rows,
                                                   n_tokens,
                                                   state_rows,
                                                   width);
        }
        if (rows != rows_stack) free(rows);
        if (!ok) return 0;

        if (!ds4_gpu_finish_command_buffer(cb, owned, "compressor batch DS4 store")) return 0;
    }

    return 1;
}

static int ds4_gpu_encode_softmax_f32_contiguous(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             width,
        uint32_t             rows,
        uint32_t             planes) {
    if (!cb || !src || !dst || width == 0 || rows == 0 || planes == 0) return 0;

    const uint64_t row_bytes = (uint64_t)width * sizeof(float);
    const uint64_t plane_bytes = (uint64_t)rows * row_bytes;
    ds4_gpu_softmax_args args = {
        .ne00 = (int32_t)width,
        .ne01 = (int32_t)rows,
        .ne02 = (int32_t)planes,
        .nb01 = row_bytes,
        .nb02 = plane_bytes,
        .nb03 = (uint64_t)planes * plane_bytes,
        .ne11 = (int32_t)width,
        .ne12 = (int32_t)rows,
        .ne13 = (int32_t)planes,
        .nb11 = row_bytes,
        .nb12 = plane_bytes,
        .nb13 = (uint64_t)planes * plane_bytes,
        .nb1 = row_bytes,
        .nb2 = plane_bytes,
        .nb3 = (uint64_t)planes * plane_bytes,
        .scale = 1.0f,
        .max_bias = 0.0f,
        .m0 = 0.0f,
        .m1 = 0.0f,
        .n_head_log2 = 1,
    };

    id<MTLComputePipelineState> pipeline =
        (width % 4u) == 0 ? g_soft_max_f32_4_pipeline : g_soft_max_f32_pipeline;
    if (!pipeline) return 0;

    NSUInteger nth = 32u;
    if ((width % 4u) == 0) {
        while (nth < (NSUInteger)(width / 4u) &&
               nth * (NSUInteger)rows * (NSUInteger)planes < 256u) {
            nth *= 2u;
        }
    } else {
        while (nth < (NSUInteger)width &&
               nth * (NSUInteger)rows * (NSUInteger)planes < 256u) {
            nth *= 2u;
        }
    }
    const NSUInteger max_threads = pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > max_threads) nth = max_threads;
    if (nth == 0) nth = 1u;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:src offset:src_off atIndex:2];
    [enc setBuffer:src offset:src_off atIndex:3];
    [enc setBuffer:dst offset:dst_off atIndex:4];
    [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(rows, planes, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_concat_f32_dim1(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src0,
        NSUInteger           src0_offset,
        uint32_t             src0_rows,
        uint64_t             src0_row_stride,
        id<MTLBuffer>        src1,
        NSUInteger           src1_offset,
        uint32_t             src1_rows,
        uint64_t             src1_row_stride,
        id<MTLBuffer>        dst,
        NSUInteger           dst_offset,
        uint32_t             cols,
        uint64_t             dst_row_stride) {
    if (!cb || !src0 || !src1 || !dst || cols == 0 || src0_rows == 0 || src1_rows == 0) {
        return 0;
    }

    const uint32_t rows = src0_rows + src1_rows;
    const uint64_t src0_plane = (uint64_t)src0_rows * src0_row_stride;
    const uint64_t src1_plane = (uint64_t)src1_rows * src1_row_stride;
    const uint64_t dst_plane = (uint64_t)rows * dst_row_stride;
    ds4_gpu_concat_args args = {
        .ne00 = (int32_t)cols,
        .ne01 = (int32_t)src0_rows,
        .ne02 = 1,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = src0_row_stride,
        .nb02 = src0_plane,
        .nb03 = src0_plane,
        .ne10 = (int32_t)cols,
        .ne11 = (int32_t)src1_rows,
        .ne12 = 1,
        .ne13 = 1,
        .nb10 = sizeof(float),
        .nb11 = src1_row_stride,
        .nb12 = src1_plane,
        .nb13 = src1_plane,
        .ne0 = (int32_t)cols,
        .ne1 = (int32_t)rows,
        .ne2 = 1,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = dst_row_stride,
        .nb2 = dst_plane,
        .nb3 = dst_plane,
        .dim = 1,
    };

    NSUInteger nth = cols < 1024u ? (NSUInteger)cols : 1024u;
    const NSUInteger max_threads = g_concat_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > max_threads) nth = max_threads;
    if (nth == 0) nth = 1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_concat_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src0 offset:src0_offset atIndex:1];
    [enc setBuffer:src1 offset:src1_offset atIndex:2];
    [enc setBuffer:dst offset:dst_offset atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_cpy_f32_f32_3d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             cols,
        uint32_t             rows,
        uint32_t             planes,
        uint64_t             src_row_stride,
        uint64_t             src_plane_stride,
        uint64_t             dst_row_stride,
        uint64_t             dst_plane_stride) {
    if (!cb || !src || !dst || cols == 0 || rows == 0 || planes == 0) return 0;

    ds4_gpu_cpy_args args = {
        .nk0 = (int64_t)cols,
        .ne00 = (int64_t)cols,
        .ne01 = (int64_t)rows,
        .ne02 = (int64_t)planes,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = src_row_stride,
        .nb02 = src_plane_stride,
        .nb03 = (uint64_t)planes * src_plane_stride,
        .ne0 = (int64_t)cols,
        .ne1 = (int64_t)rows,
        .ne2 = (int64_t)planes,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = dst_row_stride,
        .nb2 = dst_plane_stride,
        .nb3 = (uint64_t)planes * dst_plane_stride,
    };
    const NSUInteger nth = ds4_gpu_cpy_threads(cols, g_cpy_f32_f32_pipeline);
    const NSUInteger col_groups = ((NSUInteger)cols + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_cpy_f32_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:dst offset:dst_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(col_groups * rows, planes, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static int ds4_gpu_encode_cpy_f32_f32_3d_src_strided(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             cols,
        uint32_t             rows,
        uint32_t             planes,
        uint64_t             src_col_stride,
        uint64_t             src_row_stride,
        uint64_t             src_plane_stride,
        uint64_t             dst_row_stride,
        uint64_t             dst_plane_stride) {
    if (!cb || !src || !dst || cols == 0 || rows == 0 || planes == 0) return 0;

    ds4_gpu_cpy_args args = {
        .nk0 = (int64_t)cols,
        .ne00 = (int64_t)cols,
        .ne01 = (int64_t)rows,
        .ne02 = (int64_t)planes,
        .ne03 = 1,
        .nb00 = src_col_stride,
        .nb01 = src_row_stride,
        .nb02 = src_plane_stride,
        .nb03 = (uint64_t)planes * src_plane_stride,
        .ne0 = (int64_t)cols,
        .ne1 = (int64_t)rows,
        .ne2 = (int64_t)planes,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = dst_row_stride,
        .nb2 = dst_plane_stride,
        .nb3 = (uint64_t)planes * dst_plane_stride,
    };
    const NSUInteger nth = ds4_gpu_cpy_threads(cols, g_cpy_f32_f32_pipeline);
    const NSUInteger col_groups = ((NSUInteger)cols + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_cpy_f32_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:dst offset:dst_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(col_groups * rows, planes, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static int ds4_gpu_encode_cpy_f32_f16_1d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             n) {
    if (!cb || !src || !dst || n == 0) return 0;

    const int use_contiguous =
        ds4_gpu_env_bool("DS4_METAL_DISABLE_CONTIG_F32_F16_COPY") <= 0;
    id<MTLComputePipelineState> pipeline = use_contiguous
        ? g_cpy_contig_f32_f16_pipeline
        : g_cpy_f32_f16_pipeline;
    const NSUInteger work_items = use_contiguous
        ? ((NSUInteger)n + 3u) / 4u
        : (NSUInteger)n;
    const NSUInteger nth = ds4_gpu_cpy_threads((uint32_t)work_items, pipeline);
    const NSUInteger groups = (work_items + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    if (use_contiguous) {
        [enc setBytes:&n length:sizeof(n) atIndex:0];
    } else {
        ds4_gpu_cpy_args args =
            ds4_gpu_make_cpy_1d_args(n, sizeof(float), sizeof(uint16_t));
        [enc setBytes:&args length:sizeof(args) atIndex:0];
    }
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:dst offset:dst_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static int ds4_gpu_encode_cpy_f32_f16_3d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             cols,
        uint32_t             rows,
        uint32_t             planes,
        uint64_t             src_row_stride,
        uint64_t             src_plane_stride,
        uint64_t             dst_row_stride,
        uint64_t             dst_plane_stride) {
    if (!cb || !src || !dst || cols == 0 || rows == 0 || planes == 0) return 0;

    ds4_gpu_cpy_args args = {
        .nk0 = (int64_t)cols,
        .ne00 = (int64_t)cols,
        .ne01 = (int64_t)rows,
        .ne02 = (int64_t)planes,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = src_row_stride,
        .nb02 = src_plane_stride,
        .nb03 = (uint64_t)planes * src_plane_stride,
        .ne0 = (int64_t)cols,
        .ne1 = (int64_t)rows,
        .ne2 = (int64_t)planes,
        .ne3 = 1,
        .nb0 = sizeof(uint16_t),
        .nb1 = dst_row_stride,
        .nb2 = dst_plane_stride,
        .nb3 = (uint64_t)planes * dst_plane_stride,
    };
    const NSUInteger nth = ds4_gpu_cpy_threads(cols, g_cpy_f32_f16_pipeline);
    const NSUInteger col_groups = ((NSUInteger)cols + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_cpy_f32_f16_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:dst offset:dst_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(col_groups * rows, planes, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static int ds4_gpu_encode_cpy_f16_f16_3d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             cols,
        uint32_t             rows,
        uint32_t             planes,
        uint64_t             src_row_stride,
        uint64_t             src_plane_stride,
        uint64_t             dst_row_stride,
        uint64_t             dst_plane_stride) {
    if (!cb || !src || !dst || cols == 0 || rows == 0 || planes == 0) return 0;

    ds4_gpu_cpy_args args = {
        .nk0 = (int64_t)cols,
        .ne00 = (int64_t)cols,
        .ne01 = (int64_t)rows,
        .ne02 = (int64_t)planes,
        .ne03 = 1,
        .nb00 = sizeof(uint16_t),
        .nb01 = src_row_stride,
        .nb02 = src_plane_stride,
        .nb03 = (uint64_t)planes * src_plane_stride,
        .ne0 = (int64_t)cols,
        .ne1 = (int64_t)rows,
        .ne2 = (int64_t)planes,
        .ne3 = 1,
        .nb0 = sizeof(uint16_t),
        .nb1 = dst_row_stride,
        .nb2 = dst_plane_stride,
        .nb3 = (uint64_t)planes * dst_plane_stride,
    };
    const NSUInteger nth = ds4_gpu_cpy_threads(cols, g_cpy_f16_f16_pipeline);
    const NSUInteger col_groups = ((NSUInteger)cols + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_cpy_f16_f16_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:dst offset:dst_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(col_groups * rows, planes, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static int ds4_gpu_encode_cpy_f16_f32_1d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             n) {
    if (!cb || !src || !dst || n == 0) return 0;

    const int use_contiguous =
        ds4_gpu_env_bool("DS4_METAL_DISABLE_CONTIG_F32_F16_COPY") <= 0;
    id<MTLComputePipelineState> pipeline = use_contiguous
        ? g_cpy_contig_f16_f32_pipeline
        : g_cpy_f16_f32_pipeline;
    const NSUInteger work_items = use_contiguous
        ? ((NSUInteger)n + 3u) / 4u
        : (NSUInteger)n;
    const NSUInteger nth = ds4_gpu_cpy_threads((uint32_t)work_items, pipeline);
    const NSUInteger groups = (work_items + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    if (use_contiguous) {
        [enc setBytes:&n length:sizeof(n) atIndex:0];
    } else {
        ds4_gpu_cpy_args args =
            ds4_gpu_make_cpy_1d_args(n, sizeof(uint16_t), sizeof(float));
        [enc setBytes:&args length:sizeof(args) atIndex:0];
    }
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:dst offset:dst_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

static int ds4_gpu_encode_fp4_e4m3_rows(id<MTLCommandBuffer> cb, id<MTLBuffer> src, NSUInteger src_off,
                                        id<MTLBuffer> ids, NSUInteger ids_off,
                                        id<MTLBuffer> dst, NSUInteger dst_off, uint32_t rows, bool f16);

static int ds4_gpu_encode_copy_to_f16_1d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        uint32_t             src_format,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             n) {
    if (!cb || !src || !dst) return 0;
    if (n == 0) return 1;
    if (src_format == DS4_GPU_COMP_KV_FP4_E4M3) {
        if (n % 512u) return 0;
        return ds4_gpu_encode_fp4_e4m3_rows(cb, src, src_off, nil, 0, dst, dst_off, n / 512u, true);
    }
    if (src_format == DS4_GPU_COMP_KV_F32) {
        return ds4_gpu_encode_cpy_f32_f16_1d(cb, src, src_off, dst, dst_off, n);
    }
    if (src_format != DS4_GPU_COMP_KV_F16) return 0;

    if (ds4_gpu_env_bool("DS4_METAL_DISABLE_CONTIG_F16_F16_COPY") <= 0) {
        const NSUInteger work_items = ((NSUInteger)n + 3u) / 4u;
        const NSUInteger nth = ds4_gpu_cpy_threads(
                (uint32_t)work_items,
                g_cpy_contig_f16_f16_pipeline);
        const NSUInteger groups = (work_items + nth - 1u) / nth;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_cpy_contig_f16_f16_pipeline];
        [enc setBytes:&n length:sizeof(n) atIndex:0];
        [enc setBuffer:src offset:src_off atIndex:1];
        [enc setBuffer:dst offset:dst_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return 1;
    }

    if (g_batch_cb && cb == g_batch_cb) ds4_gpu_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = ds4_gpu_blit_encoder(cb, "f16_copy", 1u);
    if (!blit) return 0;
    [blit copyFromBuffer:src
            sourceOffset:src_off
                toBuffer:dst
       destinationOffset:dst_off
                    size:(NSUInteger)n * sizeof(uint16_t)];
    [blit endEncoding];
    return 1;
}

static int ds4_gpu_encode_copy_raw_ring_to_f16(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        raw,
        NSUInteger           raw_offset,
        uint32_t             raw_cap,
        uint32_t             raw_start,
        uint32_t             n_raw,
        uint32_t             head_dim,
        id<MTLBuffer>        dst,
        NSUInteger           dst_offset) {
    if (!cb || !raw || !dst || raw_cap == 0 || raw_start >= raw_cap ||
        n_raw == 0 || n_raw > raw_cap || head_dim == 0) {
        return 0;
    }

    const NSUInteger raw_row_bytes = (NSUInteger)head_dim * sizeof(float);
    const NSUInteger dst_row_bytes = (NSUInteger)head_dim * sizeof(uint16_t);
    const uint32_t tail_rows = raw_cap - raw_start < n_raw
        ? raw_cap - raw_start
        : n_raw;
    const uint32_t head_rows = n_raw - tail_rows;
    const uint64_t tail_count = (uint64_t)tail_rows * head_dim;
    const uint64_t head_count = (uint64_t)head_rows * head_dim;
    const uint64_t raw_inner = (uint64_t)raw_start * raw_row_bytes;
    const uint64_t dst_inner = (uint64_t)tail_rows * dst_row_bytes;
    if (tail_count > UINT32_MAX || head_count > UINT32_MAX ||
        raw_inner > NSUIntegerMax - raw_offset ||
        dst_inner > NSUIntegerMax - dst_offset) {
        return 0;
    }

    if (tail_rows &&
        !ds4_gpu_encode_cpy_f32_f16_1d(
                cb,
                raw,
                raw_offset + (NSUInteger)raw_inner,
                dst,
                dst_offset,
                (uint32_t)tail_count)) {
        return 0;
    }
    if (head_rows &&
        !ds4_gpu_encode_cpy_f32_f16_1d(
                cb,
                raw,
                raw_offset,
                dst,
                dst_offset + (NSUInteger)dst_inner,
                (uint32_t)head_count)) {
        return 0;
    }
    return 1;
}

int ds4_gpu_swiglu_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        uint32_t                n,
        float                   clamp,
        float                   weight) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !gate || !up || n == 0) return 0;
    if (!isfinite(clamp) || clamp < 0.0f || !isfinite(weight)) return 0;

    @autoreleasepool {
        id<MTLBuffer> gatebuf = ds4_gpu_tensor_buffer(gate);
        id<MTLBuffer> upbuf = ds4_gpu_tensor_buffer(up);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t bytes = (uint64_t)n * sizeof(float);
        if (!gatebuf || !upbuf || !outbuf ||
            ds4_gpu_tensor_bytes(gate) < bytes ||
            ds4_gpu_tensor_bytes(up) < bytes ||
            ds4_gpu_tensor_bytes(out) < bytes) {
            fprintf(stderr, "ds4: Metal SwiGLU received undersized buffers\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_glu_args args = {
            .ne00 = (int32_t)n,
            .nb01 = (uint64_t)n * sizeof(float),
            .ne10 = (int32_t)n,
            .nb11 = (uint64_t)n * sizeof(float),
            .ne0 = (int32_t)n,
            .nb1 = (uint64_t)n * sizeof(float),
            .i00 = 0,
            .i10 = 0,
            .alpha = weight,
            .limit = clamp,
        };
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_store_bf16_pipeline(g_swiglu_flat_pipeline, "kernel_swiglu_flat_f32_rbf16");
        NSUInteger nth = pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > (NSUInteger)n) nth = (NSUInteger)n;
        if (nth == 0u) nth = 1u;
        const NSUInteger groups = ((NSUInteger)n + nth - 1u) / nth;

        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gatebuf offset:ds4_gpu_tensor_offset(gate) atIndex:1];
        [enc setBuffer:upbuf offset:ds4_gpu_tensor_offset(up) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "SwiGLU")) return 0;
    }

    return 1;
}

int ds4_gpu_add_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t                n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !a || !b || n == 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> abuf = ds4_gpu_tensor_buffer(a);
        id<MTLBuffer> bbuf = ds4_gpu_tensor_buffer(b);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t bytes = (uint64_t)n * sizeof(float);
        if (!abuf || !bbuf || !outbuf ||
            ds4_gpu_tensor_bytes(a) < bytes ||
            ds4_gpu_tensor_bytes(b) < bytes ||
            ds4_gpu_tensor_bytes(out) < bytes) {
            fprintf(stderr, "ds4: Metal tensor add received undersized buffers\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_add_flat_args args = { .n = n };
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_store_bf16_pipeline(g_add2_pipeline, "kernel_add2_f32_rbf16");
        NSUInteger nth = pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > (NSUInteger)n) nth = (NSUInteger)n;
        if (nth == 0u) nth = 1u;
        const NSUInteger groups = ((NSUInteger)n + nth - 1u) / nth;

        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:abuf offset:ds4_gpu_tensor_offset(a) atIndex:1];
        [enc setBuffer:bbuf offset:ds4_gpu_tensor_offset(b) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "tensor add")) return 0;
    }

    return 1;
}

int ds4_gpu_add_bf16_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t              n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !a || !b || n == 0 || !g_add2_bf16_f32_pipeline) return 0;

    @autoreleasepool {
        id<MTLBuffer> abuf = ds4_gpu_tensor_buffer(a);
        id<MTLBuffer> bbuf = ds4_gpu_tensor_buffer(b);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t in_bytes = (uint64_t)n * sizeof(uint16_t);
        const uint64_t out_bytes = (uint64_t)n * sizeof(float);
        if (!abuf || !bbuf || !outbuf ||
            ds4_gpu_tensor_bytes(a) < in_bytes ||
            ds4_gpu_tensor_bytes(b) < in_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal bf16 tensor add received undersized buffers\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_add_flat_args args = { .n = n };
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        id<MTLComputePipelineState> pipeline = g_add2_bf16_f32_pipeline;
        NSUInteger nth = pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > (NSUInteger)n) nth = (NSUInteger)n;
        if (nth == 0u) nth = 1u;
        const NSUInteger groups = ((NSUInteger)n + nth - 1u) / nth;

        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:abuf offset:ds4_gpu_tensor_offset(a) atIndex:1];
        [enc setBuffer:bbuf offset:ds4_gpu_tensor_offset(b) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "bf16 tensor add")) return 0;
    }

    return 1;
}

int ds4_gpu_add3_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        const ds4_gpu_tensor *c,
        uint32_t                n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !a || !b || !c || n == 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> abuf = ds4_gpu_tensor_buffer(a);
        id<MTLBuffer> bbuf = ds4_gpu_tensor_buffer(b);
        id<MTLBuffer> cbuf = ds4_gpu_tensor_buffer(c);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t bytes = (uint64_t)n * sizeof(float);
        if (!abuf || !bbuf || !cbuf || !outbuf ||
            ds4_gpu_tensor_bytes(a) < bytes ||
            ds4_gpu_tensor_bytes(b) < bytes ||
            ds4_gpu_tensor_bytes(c) < bytes ||
            ds4_gpu_tensor_bytes(out) < bytes) {
            fprintf(stderr, "ds4: Metal tensor add3 received undersized buffers\n");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_add_flat_args args = { .n = n };
        NSUInteger nth = g_add3_pipeline.maxTotalThreadsPerThreadgroup;
        if (nth > 256u) nth = 256u;
        if (nth > (NSUInteger)n) nth = (NSUInteger)n;
        if (nth == 0u) nth = 1u;
        const NSUInteger groups = ((NSUInteger)n + nth - 1u) / nth;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_add3_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:abuf offset:ds4_gpu_tensor_offset(a) atIndex:1];
        [enc setBuffer:bbuf offset:ds4_gpu_tensor_offset(b) atIndex:2];
        [enc setBuffer:cbuf offset:ds4_gpu_tensor_offset(c) atIndex:3];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "tensor add3")) return 0;
    }

    return 1;
}

static int ds4_gpu_encode_get_rows_i32_token_rows(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        table,
        NSUInteger           table_off,
        id<MTLBuffer>        tokens,
        NSUInteger           tokens_off,
        const int32_t       *token_inline,
        id<MTLBuffer>        selected,
        NSUInteger           selected_off,
        uint32_t             hash_rows,
        uint32_t             n_cols,
        uint32_t             n_tokens) {
    if (!cb || !table || !selected || hash_rows == 0 || n_cols == 0 || n_tokens == 0) return 0;
    if (!tokens && !token_inline) return 0;

    const uint64_t table_row_bytes = (uint64_t)n_cols * sizeof(int32_t);
    const uint64_t token_bytes = (uint64_t)n_tokens * sizeof(int32_t);
    ds4_gpu_get_rows_args args = {
        .ne00t = (int64_t)n_cols,
        .ne00 = (int64_t)n_cols,
        .nb01 = table_row_bytes,
        .nb02 = (uint64_t)hash_rows * table_row_bytes,
        .nb03 = (uint64_t)hash_rows * table_row_bytes,
        .ne10 = (int32_t)n_tokens,
        .nb10 = sizeof(int32_t),
        .nb11 = token_bytes,
        .nb12 = token_bytes,
        .nb1 = table_row_bytes,
        .nb2 = (uint64_t)n_tokens * table_row_bytes,
        .nb3 = (uint64_t)n_tokens * table_row_bytes,
    };

    NSUInteger nth = (NSUInteger)n_cols;
    const NSUInteger max_threads = g_get_rows_i32_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > max_threads) nth = max_threads;
    if (nth == 0) nth = 1u;
    const NSUInteger nw0 = ((NSUInteger)n_cols + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_get_rows_i32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:table offset:table_off atIndex:1];
    if (tokens) {
        [enc setBuffer:tokens offset:tokens_off atIndex:2];
    } else {
        [enc setBytes:token_inline length:sizeof(*token_inline) atIndex:2];
    }
    [enc setBuffer:selected offset:selected_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nw0 * n_tokens, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_get_rows_f32_router_weights(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        probs,
        NSUInteger           probs_off,
        id<MTLBuffer>        selected,
        NSUInteger           selected_off,
        id<MTLBuffer>        weights,
        NSUInteger           weights_off,
        uint32_t             n_expert,
        uint32_t             n_expert_used,
        uint32_t             n_tokens) {
    if (!cb || !probs || !selected || !weights || n_expert == 0 || n_expert_used == 0 || n_tokens == 0) return 0;

    const uint64_t probs_token_bytes = (uint64_t)n_expert * sizeof(float);
    const uint64_t selected_row_bytes = (uint64_t)n_expert_used * sizeof(int32_t);
    const uint64_t weights_row_bytes = (uint64_t)n_expert_used * sizeof(float);
    ds4_gpu_get_rows_args args = {
        .ne00t = 1,
        .ne00 = 1,
        .nb01 = sizeof(float),
        .nb02 = probs_token_bytes,
        .nb03 = (uint64_t)n_tokens * probs_token_bytes,
        .ne10 = (int64_t)n_expert_used,
        .nb10 = sizeof(int32_t),
        .nb11 = selected_row_bytes,
        .nb12 = (uint64_t)n_tokens * selected_row_bytes,
        .nb1 = sizeof(float),
        .nb2 = weights_row_bytes,
        .nb3 = (uint64_t)n_tokens * weights_row_bytes,
    };

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_get_rows_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:probs offset:probs_off atIndex:1];
    [enc setBuffer:selected offset:selected_off atIndex:2];
    [enc setBuffer:weights offset:weights_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_expert_used, n_tokens, 1)
         threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static bool core_tensor_has_floats(const ds4_gpu_tensor *tensor, uint64_t count) {
    return tensor && count <= UINT64_MAX / sizeof(float) &&
           ds4_gpu_tensor_bytes(tensor) >= count * sizeof(float);
}

int ds4_gpu_core_quantize(ds4_gpu_tensor *x, uint32_t width, uint32_t rows,
                          ds4_gpu_activation_format format) {
    const uint32_t block = format == DS4_GPU_ACT_FP4_E4M3 ? 16u : 32u;
    if (!width || !rows || format < DS4_GPU_ACT_BF16 || format > DS4_GPU_ACT_FP4_E4M3 ||
        (format != DS4_GPU_ACT_BF16 && width % block) ||
        !core_tensor_has_floats(x, (uint64_t)width * rows)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        const uint64_t count = (uint64_t)width * rows;
        const bool linear = format == DS4_GPU_ACT_BF16 && count <= UINT32_MAX &&
            ds4_gpu_tensor_offset(x) % 16u == 0 &&
            !getenv("DS4_METAL_DISABLE_V41_LINEAR_BF16");
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(linear ?
            "kernel_core_bf16_linear" : "kernel_core_quantize");
        if (!pipeline) return 0;
        const uint32_t args[] = {width, rows, (uint32_t)format};
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        if (linear) [enc setBytes:&count length:sizeof(count) atIndex:0];
        else [enc setBytes:args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        if (linear) {
            [enc dispatchThreadgroups:MTLSizeMake((count + 1023u) / 1024u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(((uint64_t)width + block - 1u) / block, rows, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "V4.1 activation quantization");
    }
}

int ds4_gpu_core_quantize_pack_sessions(const ds4_gpu_tensor *x, const uint32_t *src_row, const uint32_t *width,
                                        ds4_gpu_tensor *const *dst, const uint32_t *dst_row,
                                        ds4_gpu_tensor *const *copy, uint32_t entries) {
    enum { E = DS4_GPU_BIND_ROWS_MAX };
    if (!x || !src_row || !width || !dst || !dst_row || !copy || !entries || entries > E ||
        ds4_gpu_tensor_offset(x) % 16u) return 0;
    struct { uint32_t src_row, width; } args[E];
    uint64_t dst_off[E], copy_off[E] = {0};
    for (uint32_t e = 0; e < entries; e++) {
        const uint64_t row_bytes = width[e] == 128u ? DS4_GPU_FP4_E8M0_ROW128_BYTES :
            width[e] == 512u ? DS4_GPU_FP4_E4M3_ROW512_BYTES : 0u;
        if (!row_bytes || !dst[e] || !copy[e] || ds4_gpu_tensor_offset(dst[e]) % 4u ||
            ds4_gpu_tensor_offset(copy[e]) % 16u ||
            !core_tensor_has_floats(x, ((uint64_t)src_row[e] + 1u) * width[e]) ||
            !core_tensor_has_floats(copy[e], width[e]) ||
            ds4_gpu_tensor_bytes(dst[e]) < ((uint64_t)dst_row[e] + 1u) * row_bytes) return 0;
        args[e].src_row = src_row[e];
        args[e].width = width[e];
        dst_off[e] = (uint64_t)dst_row[e] * row_bytes;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_quantize_pack_fp4_sessions");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:(NSUInteger)entries * sizeof(args[0]) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        if (!ds4_core_bind_rows(enc, 2, dst, dst_off, 0, entries, MTLResourceUsageWrite) ||
            !ds4_core_bind_rows(enc, 3, copy, copy_off, 0, entries, MTLResourceUsageWrite)) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return -1;
        }
        [enc setBytes:&entries length:sizeof(entries) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)entries + 3u) / 4u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "packed activation quantization, each row its own cache") ?
            1 : -1;
    }
}

int ds4_gpu_core_quantize_pack(const ds4_gpu_tensor *x, uint32_t width, uint32_t rows,
                               ds4_gpu_activation_format format,
                               ds4_gpu_tensor *dst, uint32_t dst_row) {
    const bool e8m0 = format == DS4_GPU_ACT_FP4_E8M0 && width == 128u;
    const bool e4m3 = format == DS4_GPU_ACT_FP4_E4M3 && width == 512u;
    const uint64_t row_bytes = e8m0 ? DS4_GPU_FP4_E8M0_ROW128_BYTES : DS4_GPU_FP4_E4M3_ROW512_BYTES;
    if ((!e8m0 && !e4m3) || !rows || dst_row > UINT32_MAX - rows ||
        !core_tensor_has_floats(x, (uint64_t)width * rows) || ds4_gpu_tensor_offset(x) % 16u ||
        !dst || !ds4_gpu_tensor_buffer(dst) || ds4_gpu_tensor_offset(dst) % 4u ||
        ds4_gpu_tensor_bytes(dst) < ((uint64_t)dst_row + rows) * row_bytes) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(e8m0 ?
            "kernel_core_quantize_pack_fp4_e8m0" : "kernel_core_quantize_pack_fp4_e4m3");
        if (!pipeline) return 0;
        const uint32_t args[] = {rows, dst_row};
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(dst) offset:ds4_gpu_tensor_offset(dst) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + 3u) / 4u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "packed activation quantization");
    }
}

static int ds4_gpu_encode_fp4_e4m3_rows(id<MTLCommandBuffer> cb, id<MTLBuffer> src, NSUInteger src_off,
                                        id<MTLBuffer> ids, NSUInteger ids_off,
                                        id<MTLBuffer> dst, NSUInteger dst_off, uint32_t rows, bool f16) {
    if (!cb || !src || !dst || !rows) return rows == 0;
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(f16 ?
        "kernel_core_fp4_e4m3_rows_f16" : "kernel_core_fp4_e4m3_rows_f32");
    if (!pipeline) return 0;
    const uint32_t args[] = {rows, ids ? 1u : 0u};
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:(ids ? ids : src) offset:(ids ? ids_off : src_off) atIndex:2];
    [enc setBuffer:dst offset:dst_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows * 128u + 255u) / 256u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_sum_rows_f32(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             width,
        uint32_t             rows) {
    if (!cb || !src || !dst || width == 0 || rows == 0) return 0;

    const uint64_t src_row_bytes = (uint64_t)width * sizeof(float);
    ds4_gpu_kargs_sum_rows args = {
        .ne00 = (int64_t)width,
        .ne01 = (int64_t)rows,
        .ne02 = 1,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = src_row_bytes,
        .nb02 = (uint64_t)rows * src_row_bytes,
        .nb03 = (uint64_t)rows * src_row_bytes,
        .ne0 = 1,
        .ne1 = (int64_t)rows,
        .ne2 = 1,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = sizeof(float),
        .nb2 = (uint64_t)rows * sizeof(float),
        .nb3 = (uint64_t)rows * sizeof(float),
    };

    NSUInteger nth = 32u;
    const NSUInteger max_threads = g_sum_rows_f32_f32_pipeline.maxTotalThreadsPerThreadgroup;
    while (nth < (NSUInteger)args.ne00 && nth < max_threads) nth *= 2u;
    if (nth > max_threads) nth = max_threads;
    if (nth > (NSUInteger)args.ne00) nth = (NSUInteger)args.ne00;
    if (nth == 0) nth = 1u;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_sum_rows_f32_f32_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:dst offset:dst_off atIndex:2];
    [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}
