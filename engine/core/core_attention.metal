struct ds4_metal_args_core_topk_mask {
    int64_t  ne00;
    int64_t  ne01;
    uint64_t nb00;
    uint64_t nb01;
    int64_t  ne0;
    int64_t  ne1;
    uint64_t nb0;
    uint64_t nb1;
};

struct ds4_metal_args_core_indexed_attention {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_raw;
    uint32_t raw_cap;
    uint32_t raw_start;
    uint32_t n_comp;
    uint32_t top_k;
    uint32_t pos0;
    uint32_t window;
    uint32_t ratio;
    uint32_t comp_kv_format;
    uint32_t n_splits;
    uint64_t q_token_stride;
    uint64_t q_head_stride;
    uint64_t raw_row_stride;
    uint64_t comp_row_stride;
    uint64_t topk_token_stride;
    uint64_t dst_token_stride;
    uint64_t dst_head_stride;
    float    scale;
};

struct ds4_metal_args_core_indexer_score_one {
    uint32_t n_rows;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t key_format;
    float    scale;
};

struct ds4_metal_args_core_directional_steering_project {
    uint32_t width;
    uint32_t rows;
    uint32_t layer;
    uint32_t n_threads;
    float    scale;
};

kernel void kernel_core_directional_steering_project_f32(
        constant ds4_metal_args_core_directional_steering_project & args,
        device float *x,
        device const float *directions,
        threadgroup float *scratch [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]]) {
    if (row >= args.rows || args.width == 0) return;

    device float *xr = x + (uint64_t)row * args.width;
    device const float *dir = directions + (uint64_t)args.layer * args.width;
    const uint nth = args.n_threads;

    float sum = 0.0f;
    for (uint i = tid; i < args.width; i += nth) {
        sum += xr[i] * dir[i];
    }
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0; step >>= 1) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float coeff = args.scale * scratch[0];
    for (uint i = tid; i < args.width; i += nth) {
        xr[i] -= coeff * dir[i];
    }
}

static inline float core_quant_weight_at(
        uint weight_type,
        device const char *row,
        uint col);

static inline float core_cache_load_f32_or_f16(
        device const char *base,
        uint64_t index,
        uint cache_f16) {
    if (cache_f16 != 0u) {
        return (float)((device const half *)base)[index];
    }
    return ((device const float *)base)[index];
}

static inline void core_cache_store_f32_or_f16(
        device char *base,
        uint64_t index,
        uint cache_f16,
        float x) {
    if (cache_f16 != 0u) {
        ((device half *)base)[index] = (half)x;
    } else {
        ((device float *)base)[index] = x;
    }
}

static inline float4 core_cache_load4_f32_or_f16(
        device const char *base,
        uint64_t index,
        uint cache_f16) {
    if (cache_f16 != 0u) {
        device const half *h = (device const half *)base;
        return float4((float)h[index + 0u],
                      (float)h[index + 1u],
                      (float)h[index + 2u],
                      (float)h[index + 3u]);
    }
    return ((device const float4 *)base)[index >> 2u];
}

static inline float core_index_key_load(device const char *base, uint64_t index, uint format) {
    if (format == 2u) return core_fp4_e8m0_packed_load((device const uchar *)base, index);
    return core_cache_load_f32_or_f16(base, index, format);
}

static inline float4 core_index_key_load4(device const char *base, uint64_t index, uint format) {
    if (format == 2u) return core_fp4_e8m0_packed_load4((device const uchar *)base, index);
    return float4(core_cache_load_f32_or_f16(base, index + 0u, format),
                  core_cache_load_f32_or_f16(base, index + 1u, format),
                  core_cache_load_f32_or_f16(base, index + 2u, format),
                  core_cache_load_f32_or_f16(base, index + 3u, format));
}

static inline float core_q8_0_weight_at(
        device const char *row,
        uint col) {
    const uint block = col >> 5;
    const uint qi = col & 31u;
    device const char *block_base = row + (uint64_t)block * 34u;
    const float d = (float)(*((device const half *)block_base));
    device const int8_t *qs = (device const int8_t *)(block_base + 2u);
    return d * (float)qs[qi];
}

#define DS4_METAL_GGUF_Q4_0 2u

#define DS4_METAL_GGUF_Q4_K 12u

static inline float core_q4_0_weight_at(device const char *row, uint col) {
    const uint block = col >> 5;
    const uint qi = col & 31u;
    device const char *block_base = row + (uint64_t)block * 18u;
    const float d = (float)(*((device const half *)block_base));
    device const uchar *qs = (device const uchar *)(block_base + 2u);
    const uchar packed = qs[qi & 15u];
    const uchar q = (qi < 16u) ? (packed & 0x0f) : (packed >> 4);
    return d * ((float)q - 8.0f);
}

static inline float core_q4_K_weight_at(device const char *row, uint col) {
    const uint block = col >> 8u;
    const uint idx = col & 255u;
    device const char *block_base = row + (uint64_t)block * 144u;
    const float d = (float)(*((device const half *)(block_base + 0u)));
    const float dmin = (float)(*((device const half *)(block_base + 2u)));
    device const uchar *scales = (device const uchar *)(block_base + 4u);
    device const uchar *qs = (device const uchar *)(block_base + 16u);
    const uint group = idx >> 5u;
    const uint l = idx & 31u;
    const uchar2 sm = ds4_dense_q4_K_scale_min((int)group, 0, scales);
    const uint byte_off = (group >> 1u) * 32u + l;
    const uint shift = (group & 1u) * 4u;
    const uint q = ((uint)qs[byte_off] >> shift) & 0x0fu;
    return d * (float)sm.x * (float)q - dmin * (float)sm.y;
}

static inline float core_quant_weight_at(
        uint weight_type,
        device const char *row,
        uint col) {
    if (weight_type == DS4_METAL_GGUF_Q4_0) return core_q4_0_weight_at(row, col);
    if (weight_type == DS4_METAL_GGUF_Q4_K) return core_q4_K_weight_at(row, col);
    return core_q8_0_weight_at(row, col);
}

kernel void kernel_core_indexer_score_one(
        constant ds4_metal_args_core_indexer_score_one & args,
        device const char *q,
        device const float *weights,
        device const char *indexer_key_cache,
        device float *scores,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint row = tgpig.x;
    if (row >= args.n_rows) return;
    const uint nth = ntg_u.x;
    float score = 0.0f;
    for (uint h = 0; h < args.n_head; h++) {
        float partial = 0.0f;
        device const float *qh =
            (device const float *)(q + (uint64_t)h * args.head_dim * sizeof(float));
        for (uint d = tid; d < args.head_dim; d += nth) {
            const float k = core_index_key_load(indexer_key_cache,
                                                      (uint64_t)row * args.head_dim + d,
                                                      args.key_format);
            partial += qh[d] * k;
        }
        scratch[tid] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = nth >> 1; step > 0; step >>= 1) {
            if (tid < step) scratch[tid] += scratch[tid + step];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            score += max(scratch[0] * args.scale, 0.0f) * weights[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) scores[row] = score;
}

kernel void kernel_core_indexer_score_one_direct(
        constant ds4_metal_args_core_indexer_score_one & args,
        device const char *q,
        device const float *weights,
        device const char *indexer_key_cache,
        device float *scores,
        threadgroup float *shared [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= args.n_rows || args.n_head != 32u || args.head_dim != 128u) {
        return;
    }

    threadgroup float *ktg = shared;
    threadgroup float *psum = ktg + 128u;

    if (tid < 128u) {
        ktg[tid] = core_index_key_load(indexer_key_cache,
                                             (uint64_t)row * 128u + tid,
                                             args.key_format);
    }

    float acc = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint head0 = 0; head0 < 32u; head0 += 4u) {
        const uint head = head0 + (uint)sg;
        device const float4 *q4 = (device const float4 *)(q +
            (uint64_t)head * 128u * sizeof(float));
        threadgroup const float4 *k4 = (threadgroup const float4 *)ktg;

        float s = dot(q4[lane], k4[lane]);
        s = simd_sum(s);
        if (lane == 0) {
            psum[sg] = max(s * args.scale, 0.0f) * weights[head];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            acc += psum[0];
            acc += psum[1];
            acc += psum[2];
            acc += psum[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        scores[row] = acc;
    }
}

kernel void kernel_core_topk_mask(
        constant ds4_metal_args_core_topk_mask & args,
        device const char * topk,
        device       char * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t n = args.ne0 * args.ne1;
    if ((int64_t) gid >= n) {
        return;
    }

    const int64_t ic = gid % args.ne0;
    const int64_t it = gid / args.ne0;

    (void)topk;
    *((device float *) (dst + ic*args.nb0 + it*args.nb1)) = -INFINITY;
}

kernel void kernel_core_topk_mask_scatter(
        constant ds4_metal_args_core_topk_mask & args,
        device const char * topk,
        device       char * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t n = args.ne00 * args.ne01;
    if ((int64_t) gid >= n) {
        return;
    }

    const int64_t ik = gid % args.ne00;
    const int64_t it = gid / args.ne00;
    const int32_t idx = *((device const int32_t *) (topk + ik*args.nb00 + it*args.nb01));
    if (idx >= 0 && (int64_t)idx < args.ne0) {
        *((device float *) (dst + (int64_t)idx*args.nb0 + it*args.nb1)) = 0.0f;
    }
}

struct ds4_metal_args_core_causal_comp_mask {
    uint32_t n_comp;
    uint32_t n_rows;
    uint32_t pos0;
    uint32_t ratio;
    uint32_t n_keys;
};

kernel void kernel_core_causal_comp_mask(
        constant ds4_metal_args_core_causal_comp_mask & args,
        device const uint   * selected,
        device       ushort * dst,
        uint gid [[thread_position_in_grid]]) {
    const ulong n = (ulong)args.n_comp * args.n_rows;
    if ((ulong)gid >= n) {
        return;
    }
    const uint col = gid % args.n_comp;
    const uint row = gid / args.n_comp;
    const ulong visible = ((ulong)args.pos0 + row + 1ul) / args.ratio;
    const bool chosen = (selected[(ulong)row * args.n_comp + col] & 0x7fffffffu) == 0u;
    dst[(ulong)row * args.n_keys + col] = (ulong)col < visible && chosen ? ushort(0x0000u) : ushort(0xfc00u);
}

kernel void kernel_core_sort_i32_rows_asc(
        constant ds4_metal_args_core_topk_mask & args,
        device const char * src,
        device       char * dst,
        threadgroup int32_t * row_tmp [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint n_threads [[threads_per_threadgroup]]) {
    const uint top_k = (uint)args.ne00;
    if (row >= (uint)args.ne01 || tid >= n_threads) {
        return;
    }

    for (uint i = tid; i < top_k; i += n_threads) {
        row_tmp[i] = *((device const int32_t *) (src + (uint64_t)i*args.nb00 + (uint64_t)row*args.nb01));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2; k <= top_k; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint i = tid; i < top_k; i += n_threads) {
                const uint other = i ^ j;
                if (other > i && other < top_k) {
                    const int32_t a = row_tmp[i];
                    const int32_t b = row_tmp[other];
                    const bool up = (i & k) == 0;
                    if ((up && a > b) || (!up && a < b)) {
                        row_tmp[i] = b;
                        row_tmp[other] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < top_k; i += n_threads) {
        *((device int32_t *) (dst + (uint64_t)i*args.nb00 + (uint64_t)row*args.nb01)) = row_tmp[i];
    }
}

static inline void core_attend_f32_row_as_f16(
        device const char *kv,
        uint64_t row_stride,
        uint row,
        half4 q0,
        half4 q1,
        half4 q2,
        half4 q3,
        float scale,
        ushort lane,
        thread float &M,
        thread float &S,
        thread float4 &o0,
        thread float4 &o1,
        thread float4 &o2,
        thread float4 &o3) {
    device const float4 *kv4 = (device const float4 *)(kv + (uint64_t)row * row_stride);
    const half4 k0 = (half4)kv4[lane +  0];
    const half4 k1 = (half4)kv4[lane + 32];
    const half4 k2 = (half4)kv4[lane + 64];
    const half4 k3 = (half4)kv4[lane + 96];

    float score = dot((float4)q0, (float4)k0) +
                  dot((float4)q1, (float4)k1) +
                  dot((float4)q2, (float4)k2) +
                  dot((float4)q3, (float4)k3);
    score = simd_sum(score) * scale;

    const float old_m = M;
    const float new_m = max(M, score);
    const float old_scale = exp(old_m - new_m);
    const float row_scale = exp(score - new_m);

    S = S * old_scale + row_scale;
    o0 *= old_scale;
    o1 *= old_scale;
    o2 *= old_scale;
    o3 *= old_scale;

    o0 += (float4)k0 * row_scale;
    o1 += (float4)k1 * row_scale;
    o2 += (float4)k2 * row_scale;
    o3 += (float4)k3 * row_scale;
    M = new_m;
}

static inline void core_attend_shared_f32_row_as_f16(
        threadgroup const float4 *kv4,
        half4 q0,
        half4 q1,
        half4 q2,
        half4 q3,
        float scale,
        ushort lane,
        thread float &M,
        thread float &S,
        thread float4 &o0,
        thread float4 &o1,
        thread float4 &o2,
        thread float4 &o3) {
    const half4 k0 = (half4)kv4[lane +  0];
    const half4 k1 = (half4)kv4[lane + 32];
    const half4 k2 = (half4)kv4[lane + 64];
    const half4 k3 = (half4)kv4[lane + 96];

    float score = dot((float4)q0, (float4)k0) +
                  dot((float4)q1, (float4)k1) +
                  dot((float4)q2, (float4)k2) +
                  dot((float4)q3, (float4)k3);
    score = simd_sum(score) * scale;

    const float old_m = M;
    const float new_m = max(M, score);
    const float old_scale = exp(old_m - new_m);
    const float row_scale = exp(score - new_m);

    S = S * old_scale + row_scale;
    o0 *= old_scale;
    o1 *= old_scale;
    o2 *= old_scale;
    o3 *= old_scale;

    o0 += (float4)k0 * row_scale;
    o1 += (float4)k1 * row_scale;
    o2 += (float4)k2 * row_scale;
    o3 += (float4)k3 * row_scale;
    M = new_m;
}

static inline void core_attend_shared_f32_row_as_f16_at(
        threadgroup const float4 *kv4,
        uint row_in_tg,
        half4 q0,
        half4 q1,
        half4 q2,
        half4 q3,
        float scale,
        ushort lane,
        thread float &M,
        thread float &S,
        thread float4 &o0,
        thread float4 &o1,
        thread float4 &o2,
        thread float4 &o3) {
    core_attend_shared_f32_row_as_f16(kv4 + row_in_tg * 128u,
                                      q0, q1, q2, q3,
                                      scale,
                                      lane,
                                      M, S,
                                      o0, o1, o2, o3);
}

static inline void core_attend_shared_h4_row(
        threadgroup const half4 *kv4,
        half4 q0,
        half4 q1,
        half4 q2,
        half4 q3,
        float scale,
        ushort lane,
        thread float &M,
        thread float &S,
        thread float4 &o0,
        thread float4 &o1,
        thread float4 &o2,
        thread float4 &o3) {
    const half4 k0 = kv4[lane +  0];
    const half4 k1 = kv4[lane + 32];
    const half4 k2 = kv4[lane + 64];
    const half4 k3 = kv4[lane + 96];

    float score = dot((float4)q0, (float4)k0) +
                  dot((float4)q1, (float4)k1) +
                  dot((float4)q2, (float4)k2) +
                  dot((float4)q3, (float4)k3);
    score = simd_sum(score) * scale;

    const float old_m = M;
    const float new_m = max(M, score);
    const float old_scale = exp(old_m - new_m);
    const float row_scale = exp(score - new_m);

    S = S * old_scale + row_scale;
    o0 *= old_scale;
    o1 *= old_scale;
    o2 *= old_scale;
    o3 *= old_scale;

    o0 += (float4)k0 * row_scale;
    o1 += (float4)k1 * row_scale;
    o2 += (float4)k2 * row_scale;
    o3 += (float4)k3 * row_scale;
    M = new_m;
}

static inline void core_attend_shared_h4_row_at(
        threadgroup const half4 *kv4,
        uint row_in_tg,
        half4 q0,
        half4 q1,
        half4 q2,
        half4 q3,
        float scale,
        ushort lane,
        thread float &M,
        thread float &S,
        thread float4 &o0,
        thread float4 &o1,
        thread float4 &o2,
        thread float4 &o3) {
    core_attend_shared_h4_row(kv4 + row_in_tg * 128u,
                              q0, q1, q2, q3,
                              scale,
                              lane,
                              M, S,
                              o0, o1, o2, o3);
}

static inline half4 core_load_cache_h4(
        device const char *kv,
        uint64_t row_stride,
        uint row,
        uint col,
        uint format) {
    device const char *base = kv + (uint64_t)row * row_stride;
    if (format == 1u) {
        return ((device const half4 *)base)[col];
    }
    if (format == 2u) {
        return core_fp4_e4m3_packed_load_h4((device const uchar *)base, col);
    }
    if (format == 3u) {
        return core_fp4_e4m3_split_load_h4((device const uchar *)base, col);
    }
    return (half4)((device const float4 *)base)[col];
}

static inline void core_attend_sink(
        float score,
        thread float &M,
        thread float &S,
        thread float4 &o0,
        thread float4 &o1,
        thread float4 &o2,
        thread float4 &o3) {
    const float old_m = M;
    const float new_m = max(M, score);
    const float old_scale = exp(old_m - new_m);
    const float row_scale = exp(score - new_m);

    S = S * old_scale + row_scale;
    o0 *= old_scale;
    o1 *= old_scale;
    o2 *= old_scale;
    o3 *= old_scale;
    M = new_m;
}

template <bool R>
kernel void kernel_core_indexed_mixed_attention_heads8_impl(
        constant ds4_metal_args_core_indexed_attention & args,
        device const char *q,
        device const char *raw_kv,
        device const char *comp_kv,
        device const char *topk,
        device const char *sinks,
        device       char *dst,
        threadgroup half4 *kv_shared [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    const uint token = tgpig.x;
    if (token >= args.n_tokens) {
        return;
    }
    const uint head_in = tgpig.y * 8u + (uint)sg;
    const bool live = head_in < args.n_head;
    const uint head = live ? head_in : args.n_head - 1u;

    device const float4 *q4 = (device const float4 *)(q +
        (uint64_t)token * args.q_token_stride +
        (uint64_t)head  * args.q_head_stride);
    const half4 q0 = (half4)q4[lane +  0];
    const half4 q1 = (half4)q4[lane + 32];
    const half4 q2 = (half4)q4[lane + 64];
    const half4 q3 = (half4)q4[lane + 96];

    float M = -FLT_MAX/2.0f;
    float S = 0.0f;
    float4 o0 = 0.0f;
    float4 o1 = 0.0f;
    float4 o2 = 0.0f;
    float4 o3 = 0.0f;

    const uint qpos = args.pos0 + token;
    const uint last_pos = args.pos0 + args.n_tokens - 1u;
    const uint first_raw_pos = last_pos + 1u - args.n_raw;
    const uint raw_last_pos = first_raw_pos + args.n_raw - 1u;
    const uint window_first = (args.window != 0u && qpos + 1u > args.window) ?
        qpos + 1u - args.window : 0u;
    uint first = max(first_raw_pos, window_first);
    uint last = min(qpos, raw_last_pos);

    if (first <= last) {
        for (uint pos = first; pos <= last; pos++) {
            const uint logical = pos - first_raw_pos;
            const uint row = (args.raw_start + logical) % args.raw_cap;
            device const float4 *src = (device const float4 *)(raw_kv +
                (uint64_t)row * args.raw_row_stride);
            if (tid < 128) kv_shared[tid] = (half4)src[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            core_attend_shared_h4_row(kv_shared,
                                      q0, q1, q2, q3,
                                      args.scale,
                                      lane,
                                      M, S,
                                      o0, o1, o2, o3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint visible = (qpos + 1u) / args.ratio;
    visible = min(visible, args.n_comp);
    device const int32_t *row_topk = (device const int32_t *)(topk +
        (uint64_t)token * args.topk_token_stride);
    for (uint i = 0; i < args.top_k; i++) {
        const int32_t idx = row_topk[i];
        if (idx < 0) {
            continue;
        }
        if ((uint)idx >= visible) {
            break;
        }
        if (tid < 128) {
            kv_shared[tid] = core_load_cache_h4(comp_kv,
                                                args.comp_row_stride,
                                                (uint)idx,
                                                tid,
                                                args.comp_kv_format);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        core_attend_shared_h4_row(kv_shared,
                                  q0, q1, q2, q3,
                                  args.scale,
                                  lane,
                                  M, S,
                                  o0, o1, o2, o3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    core_attend_sink(((device const float *)sinks)[head], M, S, o0, o1, o2, o3);

    const float inv_s = S == 0.0f ? 0.0f : 1.0f/S;
    if (!live) return;
    device float4 *dst4 = (device float4 *)(dst +
        (uint64_t)token * args.dst_token_stride +
        (uint64_t)head  * args.dst_head_stride);
    dst4[lane +  0] = ds4_store_value<R>(o0 * inv_s);
    dst4[lane + 32] = ds4_store_value<R>(o1 * inv_s);
    dst4[lane + 64] = ds4_store_value<R>(o2 * inv_s);
    dst4[lane + 96] = ds4_store_value<R>(o3 * inv_s);
}

typedef decltype(kernel_core_indexed_mixed_attention_heads8_impl<false>) kernel_core_indexed_mixed_attention_t;

template [[host_name("kernel_core_indexed_mixed_attention_heads8")]]
kernel kernel_core_indexed_mixed_attention_t kernel_core_indexed_mixed_attention_heads8_impl<false>;
template [[host_name("kernel_core_indexed_mixed_attention_heads8_rbf16")]]
kernel kernel_core_indexed_mixed_attention_t kernel_core_indexed_mixed_attention_heads8_impl<true>;

template <bool R>
kernel void kernel_core_indexed_mixed_attention_heads16_dual_impl(
        constant ds4_metal_args_core_indexed_attention &args,
        device const char *q,
        device const char *raw_kv,
        device const char *comp_kv,
        device const char *topk,
        device const char *sinks,
        device char *dst,
        threadgroup half4 *kv_shared [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint token = tgpig.x;
    if (token >= args.n_tokens) return;
    const uint head0_in = tgpig.y*16u + (uint)sg;
    const bool live0 = head0_in < args.n_head;
    const uint head0 = live0 ? head0_in : args.n_head - 1u;
    const uint head1 = head0_in + 8u;

    device const float4 *qa = (device const float4 *)(q +
        (uint64_t)token*args.q_token_stride +
        (uint64_t)head0*args.q_head_stride);
    half4 qa0 = (half4)qa[lane + 0];
    half4 qa1 = (half4)qa[lane + 32];
    half4 qa2 = (half4)qa[lane + 64];
    half4 qa3 = (half4)qa[lane + 96];
    half4 qb0 = half4(0.0h), qb1 = half4(0.0h);
    half4 qb2 = half4(0.0h), qb3 = half4(0.0h);
    if (head1 < args.n_head) {
        device const float4 *qb = (device const float4 *)(q +
            (uint64_t)token*args.q_token_stride +
            (uint64_t)head1*args.q_head_stride);
        qb0 = (half4)qb[lane + 0];
        qb1 = (half4)qb[lane + 32];
        qb2 = (half4)qb[lane + 64];
        qb3 = (half4)qb[lane + 96];
    }

    float Ma = -FLT_MAX/2.0f, Sa = 0.0f;
    float Mb = -FLT_MAX/2.0f, Sb = 0.0f;
    float4 ao0 = 0.0f, ao1 = 0.0f, ao2 = 0.0f, ao3 = 0.0f;
    float4 bo0 = 0.0f, bo1 = 0.0f, bo2 = 0.0f, bo3 = 0.0f;

    const uint qpos = args.pos0 + token;
    const uint last_pos = args.pos0 + args.n_tokens - 1u;
    const uint first_raw_pos = last_pos + 1u - args.n_raw;
    const uint raw_last_pos = first_raw_pos + args.n_raw - 1u;
    const uint window_first = (args.window != 0u && qpos + 1u > args.window) ?
        qpos + 1u - args.window : 0u;
    const uint first = max(first_raw_pos, window_first);
    const uint last = min(qpos, raw_last_pos);
    if (first <= last) {
        for (uint pos = first; pos <= last; pos++) {
            const uint logical = pos - first_raw_pos;
            const uint row = (args.raw_start + logical)%args.raw_cap;
            device const float4 *src = (device const float4 *)(raw_kv +
                (uint64_t)row*args.raw_row_stride);
            if (tid < 128) kv_shared[tid] = (half4)src[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            core_attend_shared_h4_row(kv_shared, qa0, qa1, qa2, qa3,
                args.scale, lane, Ma, Sa, ao0, ao1, ao2, ao3);
            if (head1 < args.n_head) {
                core_attend_shared_h4_row(kv_shared, qb0, qb1, qb2, qb3,
                    args.scale, lane, Mb, Sb, bo0, bo1, bo2, bo3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint visible = min((qpos + 1u)/args.ratio, args.n_comp);
    device const int32_t *row_topk = (device const int32_t *)(topk +
        (uint64_t)token*args.topk_token_stride);
    for (uint i = 0; i < args.top_k; i++) {
        const int32_t idx = row_topk[i];
        if (idx < 0) continue;
        if ((uint)idx >= visible) break;
        if (tid < 128) {
            kv_shared[tid] = core_load_cache_h4(comp_kv,
                args.comp_row_stride, (uint)idx, tid, args.comp_kv_format);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        core_attend_shared_h4_row(kv_shared, qa0, qa1, qa2, qa3,
            args.scale, lane, Ma, Sa, ao0, ao1, ao2, ao3);
        if (head1 < args.n_head) {
            core_attend_shared_h4_row(kv_shared, qb0, qb1, qb2, qb3,
                args.scale, lane, Mb, Sb, bo0, bo1, bo2, bo3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    core_attend_sink(((device const float *)sinks)[head0],
        Ma, Sa, ao0, ao1, ao2, ao3);
    const float ia = Sa == 0.0f ? 0.0f : 1.0f/Sa;
    device float4 *da = (device float4 *)(dst +
        (uint64_t)token*args.dst_token_stride +
        (uint64_t)head0*args.dst_head_stride);
    if (live0) {
        da[lane + 0] = ds4_store_value<R>(ao0*ia); da[lane + 32] = ds4_store_value<R>(ao1*ia);
        da[lane + 64] = ds4_store_value<R>(ao2*ia); da[lane + 96] = ds4_store_value<R>(ao3*ia);
    }
    if (head1 < args.n_head) {
        core_attend_sink(((device const float *)sinks)[head1],
            Mb, Sb, bo0, bo1, bo2, bo3);
        const float ib = Sb == 0.0f ? 0.0f : 1.0f/Sb;
        device float4 *db = (device float4 *)(dst +
            (uint64_t)token*args.dst_token_stride +
            (uint64_t)head1*args.dst_head_stride);
        db[lane + 0] = ds4_store_value<R>(bo0*ib); db[lane + 32] = ds4_store_value<R>(bo1*ib);
        db[lane + 64] = ds4_store_value<R>(bo2*ib); db[lane + 96] = ds4_store_value<R>(bo3*ib);
    }
}

template [[host_name("kernel_core_indexed_mixed_attention_heads16_dual")]]
kernel kernel_core_indexed_mixed_attention_t kernel_core_indexed_mixed_attention_heads16_dual_impl<false>;
template [[host_name("kernel_core_indexed_mixed_attention_heads16_dual_rbf16")]]
kernel kernel_core_indexed_mixed_attention_t kernel_core_indexed_mixed_attention_heads16_dual_impl<true>;

#ifdef DS4_METAL_HAS_TENSOR
static inline half4 core_nax_slot_kv_h4(
        constant ds4_metal_args_core_indexed_attention &args,
        device const char *raw_kv,
        device const char *comp_kv,
        bool window_tile,
        int row,
        uint col) {
    if (row < 0) return half4(0.0h);
    if (window_tile) {
        return (half4)((device const float4 *)(raw_kv + (uint64_t)row * args.raw_row_stride))[col];
    }
    return core_load_cache_h4(comp_kv, args.comp_row_stride, (uint)row, col, args.comp_kv_format);
}

kernel void kernel_core_indexed_mixed_attention_nax(
        constant ds4_metal_args_core_indexed_attention &args,
        device const char *q,
        device const char *raw_kv,
        device const char *comp_kv,
        device const char *topk,
        device const char *sinks,
        device char *dst,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D4 = 128, KT = 128, G = 16;
    const uint token = tgpig.x;
    if (token >= args.n_tokens) return;
    const uint head0 = tgpig.y * G;

    threadgroup half4 Qs[G * D4];
    threadgroup half Ph[G * KT];
    threadgroup half Pl[G * KT];
    threadgroup int kpos[2][KT];
    threadgroup float Mx[4][G];
    threadgroup float Sm[4][G];
    threadgroup uint Open[2][4];

    for (uint i = tid; i < G * D4; i += 128u) {
        const uint r = i / D4, c = i % D4;
        const uint head = head0 + r;
        Qs[i] = head < args.n_head ?
            (half4)((device const float4 *)(q + (uint64_t)token * args.q_token_stride +
                (uint64_t)head * args.q_head_stride))[c] :
            half4(0.0h);
    }

    const uint qpos = args.pos0 + token;
    const uint last_pos = args.pos0 + args.n_tokens - 1u;
    const uint first_raw_pos = last_pos + 1u - args.n_raw;
    const uint raw_last_pos = first_raw_pos + args.n_raw - 1u;
    const uint window_first = (args.window != 0u && qpos + 1u > args.window) ?
        qpos + 1u - args.window : 0u;
    const uint first = max(first_raw_pos, window_first);
    const uint last = min(qpos, raw_last_pos);
    const uint window_rows = first <= last ? last - first + 1u : 0u;
    const uint visible = min((qpos + 1u) / args.ratio, args.n_comp);
    device const int32_t *row_topk = (device const int32_t *)(topk +
        (uint64_t)token * args.topk_token_stride);

    const short2 fc = ds4_core_frag_coord(lane);
    const uint r0 = (uint)fc.y, r1 = r0 + 8u, fn = (uint)fc.x;
    const uint kq = (uint)sg * 32u;
    const uint dim4 = (uint)sg * 32u;

    vec<float, 8> O[4][2];
    FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short b = 0; b < 2; b++) O[a][b] = 0.0f;
    float m0 = -3.0e38f, m1 = -3.0e38f, l0 = 0.0f, l1 = 0.0f;

    const uint n_tiles = 1u + args.top_k / KT;
    for (uint tile = 0; tile < n_tiles; tile++) {
        const uint buf = tile & 1u;
        const bool window_tile = tile == 0u;
        int row;
        if (window_tile) {
            row = tid < window_rows ?
                (int)((args.raw_start + first + tid - first_raw_pos) % args.raw_cap) : -1;
        } else {
            const int32_t idx = row_topk[(tile - 1u) * KT + tid];
            row = idx >= 0 && (uint)idx < visible ? (int)idx : -1;
        }
        kpos[buf][tid] = row;
        const bool live = simd_any(row >= 0);
        if (lane == 0) Open[buf][sg] = live ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((Open[buf][0] | Open[buf][1] | Open[buf][2] | Open[buf][3]) == 0u) continue;

        const int ka = kpos[buf][kq + r0], kb = kpos[buf][kq + r1];
        const int kc = kpos[buf][kq + 16u + r0], kd = kpos[buf][kq + 16u + r1];
        vec<float, 8> S0 = 0.0f, S1 = 0.0f;
        for (uint kk = 0; kk < 512u; kk += 16u) {
            const uint col = (kk + fn) / 4u;
            const half4 qa = Qs[r0 * D4 + col], qb = Qs[r1 * D4 + col];
            const half4 xa = core_nax_slot_kv_h4(args, raw_kv, comp_kv, window_tile, ka, col);
            const half4 xb = core_nax_slot_kv_h4(args, raw_kv, comp_kv, window_tile, kb, col);
            const half4 xc = core_nax_slot_kv_h4(args, raw_kv, comp_kv, window_tile, kc, col);
            const half4 xd = core_nax_slot_kv_h4(args, raw_kv, comp_kv, window_tile, kd, col);
            vec<half, 8> a, b0, b1;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                a[j] = qa[j]; a[4 + j] = qb[j];
                b0[j] = xa[j]; b0[4 + j] = xb[j];
                b1[j] = xc[j]; b1[4 + j] = xd[j];
            }
            ds4_core_frag_mma_t<true>(S0, S1, a, b0, b1);
        }

        float mx0 = -3.0e38f, mx1 = -3.0e38f;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const bool live0 = kpos[buf][kq + fn + j] >= 0;
            const bool live1 = kpos[buf][kq + 16u + fn + j] >= 0;
            S0[j] = live0 ? S0[j] * args.scale : -3.0e38f;
            S0[4 + j] = live0 ? S0[4 + j] * args.scale : -3.0e38f;
            S1[j] = live1 ? S1[j] * args.scale : -3.0e38f;
            S1[4 + j] = live1 ? S1[4 + j] * args.scale : -3.0e38f;
            mx0 = max(mx0, max(S0[j], S1[j]));
            mx1 = max(mx1, max(S0[4 + j], S1[4 + j]));
        }
        mx0 = max(mx0, simd_shuffle_xor(mx0, 1)); mx0 = max(mx0, simd_shuffle_xor(mx0, 8));
        mx1 = max(mx1, simd_shuffle_xor(mx1, 1)); mx1 = max(mx1, simd_shuffle_xor(mx1, 8));
        if ((lane & 9) == 0) { Mx[sg][r0] = mx0; Mx[sg][r1] = mx1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float n0 = max(m0, max(max(Mx[0][r0], Mx[1][r0]), max(Mx[2][r0], Mx[3][r0])));
        const float n1 = max(m1, max(max(Mx[0][r1], Mx[1][r1]), max(Mx[2][r1], Mx[3][r1])));
        const float c0 = m0 > -1.0e38f ? exp(m0 - n0) : 0.0f;
        const float c1 = m1 > -1.0e38f ? exp(m1 - n1) : 0.0f;
        float s0 = 0.0f, s1 = 0.0f;
        FOR_UNROLL (short f = 0; f < 2; f++) {
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const float x0 = f ? S1[j] : S0[j];
                const float x1 = f ? S1[4 + j] : S0[4 + j];
                const float p0 = x0 > -1.0e38f ? exp(x0 - n0) : 0.0f;
                const float p1 = x1 > -1.0e38f ? exp(x1 - n1) : 0.0f;
                const half h0 = (half)p0, h1 = (half)p1;
                const half e0 = (half)(p0 - (float)h0), e1 = (half)(p1 - (float)h1);
                const uint slot = kq + 16u * (uint)f + fn + (uint)j;
                Ph[r0 * KT + slot] = h0; Pl[r0 * KT + slot] = e0;
                Ph[r1 * KT + slot] = h1; Pl[r1 * KT + slot] = e1;
                s0 += (float)h0 + (float)e0;
                s1 += (float)h1 + (float)e1;
            }
        }
        s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 8);
        s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 8);
        if ((lane & 9) == 0) { Sm[sg][r0] = s0; Sm[sg][r1] = s1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        l0 = l0 * c0 + ((Sm[0][r0] + Sm[1][r0]) + (Sm[2][r0] + Sm[3][r0]));
        l1 = l1 * c1 + ((Sm[0][r1] + Sm[1][r1]) + (Sm[2][r1] + Sm[3][r1]));
        m0 = n0; m1 = n1;
        FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short b = 0; b < 2; b++) {
            FOR_UNROLL (short j = 0; j < 4; j++) { O[a][b][j] *= c0; O[a][b][4 + j] *= c1; }
        }

        for (uint kk = 0; kk < KT; kk += 16u) {
            const half4 ha = *(threadgroup const half4 *)(Ph + r0 * KT + kk + fn);
            const half4 hb = *(threadgroup const half4 *)(Ph + r1 * KT + kk + fn);
            const half4 la = *(threadgroup const half4 *)(Pl + r0 * KT + kk + fn);
            const half4 lb = *(threadgroup const half4 *)(Pl + r1 * KT + kk + fn);
            vec<half, 8> ahi, alo;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                ahi[j] = ha[j]; ahi[4 + j] = hb[j];
                alo[j] = la[j]; alo[4 + j] = lb[j];
            }
            const int va = kpos[buf][kk + r0], vb = kpos[buf][kk + r1];
            FOR_UNROLL (short nc = 0; nc < 4; nc++) {
                const uint col = dim4 + 8u * (uint)nc + fn / 4u;
                const half4 v0 = core_nax_slot_kv_h4(args, raw_kv, comp_kv, window_tile, va, col);
                const half4 v1 = core_nax_slot_kv_h4(args, raw_kv, comp_kv, window_tile, vb, col);
                const half4 v2 = core_nax_slot_kv_h4(args, raw_kv, comp_kv, window_tile, va, col + 4u);
                const half4 v3 = core_nax_slot_kv_h4(args, raw_kv, comp_kv, window_tile, vb, col + 4u);
                vec<half, 8> b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    b0[j] = v0[j]; b0[4 + j] = v1[j];
                    b1[j] = v2[j]; b1[4 + j] = v3[j];
                }
                ds4_core_frag_mma_t<false>(O[nc][0], O[nc][1], ahi, b0, b1);
                ds4_core_frag_mma_t<false>(O[nc][0], O[nc][1], alo, b0, b1);
            }
        }
    }

    const uint head_a = head0 + r0, head_b = head0 + r1;
    device const float *sink = (device const float *)sinks;
    const float sa = sink[min(head_a, args.n_head - 1u)];
    const float sb = sink[min(head_b, args.n_head - 1u)];
    const float na = max(m0, sa), nb = max(m1, sb);
    const float ca = m0 > -1.0e38f ? exp(m0 - na) : 0.0f;
    const float cb = m1 > -1.0e38f ? exp(m1 - nb) : 0.0f;
    const float la_sum = l0 * ca + exp(sa - na);
    const float lb_sum = l1 * cb + exp(sb - nb);
    const float ia = la_sum == 0.0f ? 0.0f : ca / la_sum;
    const float ib = lb_sum == 0.0f ? 0.0f : cb / lb_sum;
    FOR_UNROLL (short nc = 0; nc < 4; nc++) FOR_UNROLL (short f = 0; f < 2; f++) {
        const uint d = (dim4 + 8u * (uint)nc) * 4u + 16u * (uint)f + fn;
        if (head_a < args.n_head) {
            device float4 *o = (device float4 *)(dst + (uint64_t)token * args.dst_token_stride +
                (uint64_t)head_a * args.dst_head_stride + (uint64_t)d * sizeof(float));
            *o = float4(O[nc][f][0], O[nc][f][1], O[nc][f][2], O[nc][f][3]) * ia;
        }
        if (head_b < args.n_head) {
            device float4 *o = (device float4 *)(dst + (uint64_t)token * args.dst_token_stride +
                (uint64_t)head_b * args.dst_head_stride + (uint64_t)d * sizeof(float));
            *o = float4(O[nc][f][4], O[nc][f][5], O[nc][f][6], O[nc][f][7]) * ib;
        }
    }
}
#endif

kernel void kernel_core_indexed_mixed_attention_heads8_rb16(
        constant ds4_metal_args_core_indexed_attention & args,
        device const char *q,
        device const char *raw_kv,
        device const char *comp_kv,
        device const char *topk,
        device const char *sinks,
        device       char *dst,
        threadgroup half4 *kv_shared [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    const uint token = tgpig.x;
    if (token >= args.n_tokens) {
        return;
    }
    const uint head_in = tgpig.y * 8u + (uint)sg;
    const bool live = head_in < args.n_head;
    const uint head = live ? head_in : args.n_head - 1u;

    device const float4 *q4 = (device const float4 *)(q +
        (uint64_t)token * args.q_token_stride +
        (uint64_t)head  * args.q_head_stride);
    const half4 q0 = (half4)q4[lane +  0];
    const half4 q1 = (half4)q4[lane + 32];
    const half4 q2 = (half4)q4[lane + 64];
    const half4 q3 = (half4)q4[lane + 96];

    float M = -FLT_MAX/2.0f;
    float S = 0.0f;
    float4 o0 = 0.0f;
    float4 o1 = 0.0f;
    float4 o2 = 0.0f;
    float4 o3 = 0.0f;

    const uint qpos = args.pos0 + token;
    const uint last_pos = args.pos0 + args.n_tokens - 1u;
    const uint first_raw_pos = last_pos + 1u - args.n_raw;
    const uint raw_last_pos = first_raw_pos + args.n_raw - 1u;
    const uint window_first = (args.window != 0u && qpos + 1u > args.window) ?
        qpos + 1u - args.window : 0u;
    uint first = max(first_raw_pos, window_first);
    uint last = min(qpos, raw_last_pos);

    if (first <= last) {
        for (uint pos0 = first; pos0 <= last; pos0 += 16u) {
            const uint n_rows = min(16u, last - pos0 + 1u);
            for (uint off = (uint)tid; off < n_rows * 128u; off += 256u) {
                const uint r = off >> 7;
                const uint c = off & 127u;
                const uint logical = pos0 + r - first_raw_pos;
                const uint row = (args.raw_start + logical) % args.raw_cap;
                device const float4 *src = (device const float4 *)(raw_kv +
                    (uint64_t)row * args.raw_row_stride);
                kv_shared[off] = (half4)src[c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < n_rows; r++) {
                core_attend_shared_h4_row_at(kv_shared,
                                             r,
                                             q0, q1, q2, q3,
                                             args.scale,
                                             lane,
                                             M, S,
                                             o0, o1, o2, o3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint visible = (qpos + 1u) / args.ratio;
    visible = min(visible, args.n_comp);
    device const int32_t *row_topk = (device const int32_t *)(topk +
        (uint64_t)token * args.topk_token_stride);
    bool stop = false;
    for (uint i = 0; i < args.top_k && !stop; i += 16u) {
        uint rows[16];
        uint n_rows = 0;
        for (uint j = 0; j < 16u && i + j < args.top_k; j++) {
            const int32_t idx = row_topk[i + j];
            if (idx < 0) {
                continue;
            }
            if ((uint)idx >= visible) {
                stop = true;
                break;
            }
            rows[n_rows++] = (uint)idx;
        }
        if (n_rows == 0) {
            continue;
        }
        for (uint off = (uint)tid; off < n_rows * 128u; off += 256u) {
            const uint r = off >> 7;
            const uint c = off & 127u;
            kv_shared[off] = core_load_cache_h4(comp_kv,
                                                args.comp_row_stride,
                                                rows[r],
                                                c,
                                                args.comp_kv_format);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < n_rows; r++) {
            core_attend_shared_h4_row_at(kv_shared,
                                         r,
                                         q0, q1, q2, q3,
                                         args.scale,
                                         lane,
                                         M, S,
                                         o0, o1, o2, o3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    core_attend_sink(((device const float *)sinks)[head], M, S, o0, o1, o2, o3);

    const float inv_s = S == 0.0f ? 0.0f : 1.0f/S;
    if (!live) return;
    device float4 *dst4 = (device float4 *)(dst +
        (uint64_t)token * args.dst_token_stride +
        (uint64_t)head  * args.dst_head_stride);
    dst4[lane +  0] = o0 * inv_s;
    dst4[lane + 32] = o1 * inv_s;
    dst4[lane + 64] = o2 * inv_s;
    dst4[lane + 96] = o3 * inv_s;
}

kernel void kernel_core_indexed_mixed_attention_heads8_split(
        constant ds4_metal_args_core_indexed_attention & args,
        device const char *q,
        device const char *raw_kv,
        device const char *comp_kv,
        device const char *topk,
        device       char *tmp,
        threadgroup half4 *kv_shared [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    constexpr uint rows_per_block = 16u;
    constexpr uint vecs_per_row = 128u;

    const uint token = tgpig.x;
    const uint split = tgpig.z;
    const uint n_splits = args.n_splits;
    if (token >= args.n_tokens || n_splits < 2u || n_splits > 31u || split >= n_splits) {
        return;
    }
    const uint head_in = tgpig.y * 8u + (uint)sg;
    const bool live = head_in < args.n_head;
    const uint head = live ? head_in : args.n_head - 1u;

    device const float4 *q4 = (device const float4 *)(q +
        (uint64_t)token * args.q_token_stride +
        (uint64_t)head  * args.q_head_stride);
    const half4 q0 = (half4)q4[lane +  0];
    const half4 q1 = (half4)q4[lane + 32];
    const half4 q2 = (half4)q4[lane + 64];
    const half4 q3 = (half4)q4[lane + 96];

    float M = -FLT_MAX/2.0f;
    float S = 0.0f;
    float4 o0 = 0.0f;
    float4 o1 = 0.0f;
    float4 o2 = 0.0f;
    float4 o3 = 0.0f;

    const uint qpos = args.pos0 + token;
    const uint last_pos = args.pos0 + args.n_tokens - 1u;
    const uint first_raw_pos = last_pos + 1u - args.n_raw;
    const uint raw_last_pos = first_raw_pos + args.n_raw - 1u;
    const uint window_first = (args.window != 0u && qpos + 1u > args.window) ?
        qpos + 1u - args.window : 0u;
    const uint raw_first = max(first_raw_pos, window_first);
    const uint raw_last = min(qpos, raw_last_pos);
    const uint raw_count = raw_first <= raw_last ?
        raw_last - raw_first + 1u : 0u;
    const uint total_rows = raw_count + args.top_k;
    const uint rows_per_split =
        (total_rows + n_splits - 1u) / n_splits;
    const uint split_first = min(split * rows_per_split, total_rows);
    const uint split_last = min(split_first + rows_per_split, total_rows);
    const uint visible = min((qpos + 1u) / args.ratio, args.n_comp);
    device const int32_t *row_topk = (device const int32_t *)(topk +
        (uint64_t)token * args.topk_token_stride);

    for (uint seq0 = split_first; seq0 < split_last;
         seq0 += rows_per_block) {
        const uint n_rows = min(rows_per_block, split_last - seq0);
        for (uint off = (uint)tid;
             off < n_rows * vecs_per_row;
             off += 256u) {
            const uint r = off / vecs_per_row;
            const uint c = off - r * vecs_per_row;
            const uint seq = seq0 + r;
            half4 value = half4(0.0h);
            if (seq < raw_count) {
                const uint pos = raw_first + seq;
                const uint logical = pos - first_raw_pos;
                const uint row = (args.raw_start + logical) % args.raw_cap;
                device const float4 *src = (device const float4 *)(raw_kv +
                    (uint64_t)row * args.raw_row_stride);
                value = (half4)src[c];
            } else {
                const int32_t idx = row_topk[seq - raw_count];
                if (idx >= 0 && (uint)idx < visible) {
                    value = core_load_cache_h4(comp_kv,
                                               args.comp_row_stride,
                                               (uint)idx,
                                               c,
                                               args.comp_kv_format);
                }
            }
            kv_shared[off] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < n_rows; r++) {
            const uint seq = seq0 + r;
            bool valid = true;
            if (seq >= raw_count) {
                const int32_t idx = row_topk[seq - raw_count];
                valid = idx >= 0 && (uint)idx < visible;
            }
            if (valid) {
                core_attend_shared_h4_row_at(kv_shared,
                                             r,
                                             q0, q1, q2, q3,
                                             args.scale,
                                             lane,
                                             M, S,
                                             o0, o1, o2, o3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!live) return;
    const uint64_t n_rows = (uint64_t)args.n_tokens * args.n_head;
    const uint64_t row = (uint64_t)token * args.n_head + head;
    device float4 *partials = (device float4 *)tmp;
    partials[(row * vecs_per_row + lane +  0u) * n_splits + split] = o0;
    partials[(row * vecs_per_row + lane + 32u) * n_splits + split] = o1;
    partials[(row * vecs_per_row + lane + 64u) * n_splits + split] = o2;
    partials[(row * vecs_per_row + lane + 96u) * n_splits + split] = o3;

    if (lane == 0u) {
        device float *stats = (device float *)(partials +
            n_rows * vecs_per_row * n_splits);
        const uint64_t stat = (row * n_splits + split) * 2u;
        stats[stat + 0u] = S;
        stats[stat + 1u] = M;
    }
}

kernel void kernel_core_indexed_mixed_attention_heads8_split_reduce(
        constant ds4_metal_args_core_indexed_attention & args,
        device const char *tmp,
        device const char *sinks,
        device       char *dst,
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr uint vecs_per_row = 128u;
    const uint n_splits = args.n_splits;
    const uint64_t n_rows = (uint64_t)args.n_tokens * args.n_head;
    const uint64_t row = tgpig;
    if (row >= n_rows || n_splits < 2u || n_splits > 31u) {
        return;
    }

    device const float4 *partials = (device const float4 *)tmp;
    device const float *stats = (device const float *)(partials +
        n_rows * vecs_per_row * n_splits);
    float part_sum = 0.0f;
    float part_max = -FLT_MAX/2.0f;
    if ((uint)lane < n_splits) {
        const uint64_t stat = (row * n_splits + (uint)lane) * 2u;
        part_sum = stats[stat + 0u];
        part_max = stats[stat + 1u];
    } else if ((uint)lane == n_splits) {
        const uint head = (uint)(row % args.n_head);
        part_sum = 1.0f;
        part_max = ((device const float *)sinks)[head];
    }

    const float global_max = simd_max(part_max);
    const float part_scale = part_sum > 0.0f ?
        exp(part_max - global_max) : 0.0f;
    const float total_sum = simd_sum(part_sum * part_scale);
    const float inv_sum = total_sum > 0.0f ? 1.0f / total_sum : 0.0f;

    device float4 *out = (device float4 *)dst + row * vecs_per_row;
    for (uint i = (uint)sg; i < vecs_per_row; i += 4u) {
        float4 value = float4(0.0f);
        if ((uint)lane < n_splits) {
            value = partials[(row * vecs_per_row + i) * n_splits +
                             (uint)lane] * part_scale;
        }
        value = simd_sum(value);
        if (lane == 0u) {
            out[i] = value * inv_sum;
        }
    }
}

static inline float core_indexer_dot128_shared_q(
        float4 c0,
        float4 c1,
        float4 c2,
        float4 c3,
        threadgroup const float4 *q4,
        ushort lane) {
    float sum = 0.0f;
    if (lane < 8) {
        const ushort ib = lane >> 1;
        const ushort il = lane & 1;
        const ushort base = ib*8 + il*4;
        sum += dot(c0, q4[base + 0]);
        sum += dot(c1, q4[base + 1]);
        sum += dot(c2, q4[base + 2]);
        sum += dot(c3, q4[base + 3]);
    }
    return simd_sum(sum);
}

kernel void kernel_core_tp_keepalive(
        device float * out,
        constant uint & iters,
        uint tid [[thread_position_in_grid]]) {
    float a = out[tid];
    const float b = 1.000001f;
    for (uint i = 0; i < iters; i++) {
        a = fma(a, b, 0.000001f);
        a = fma(a, b, -0.000001f);
    }
    out[tid] = a;
}

kernel void kernel_tp_slot_mask(
        constant uint4 & args,
        device const int * src,
        device int * dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.x) return;
    const uint slot = gid % args.y;
    dst[gid] = slot - args.z < args.w ? src[gid] : -1;
}

kernel void kernel_tp_read_bandwidth(
        device const uint4 * src,
        device uint * sink,
        constant ulong & n_words,
        uint gid [[thread_position_in_grid]],
        uint gsz [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (ulong i = gid; i < n_words; i += gsz) acc ^= src[i];
    if (acc.x == 0x9e3779b9u && acc.y == acc.z) sink[0] = acc.w;
}

kernel void kernel_core_tp_flag_set(
        device atomic_uint & flag,
        constant uint & value,
        uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        atomic_store_explicit(&flag, value, memory_order_relaxed);
    }
}

kernel void kernel_core_tp_flag_set_checked(
        device atomic_uint & flag,
        device atomic_uint & check,
        constant uint & value,
        device const uint * payload,
        constant uint & words,
        threadgroup uint * shmem [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    uint sum = 0u;
    for (uint i = tid; i < words; i += 256u) sum += payload[i];
    sum = simd_sum(sum);
    if (tiisg == 0) shmem[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0u;
        for (uint s = 0; s < 8u; s++) total += shmem[s];
        atomic_store_explicit(&check, total ^ (value * 0x9E3779B9u), memory_order_relaxed);
        atomic_store_explicit(&flag, value, memory_order_relaxed);
    }
}

kernel void kernel_core_tp_poll_release(
        device const uint * region,
        constant uint & value,
        constant uint & nlines,
        device uint * status,
        uint tid [[thread_index_in_threadgroup]]) {
    const uint rounds = nlines / 32u;
    float spin = 1.0f;
    for (uint r = 0; r < rounds; r++) {
        const uint line = r * 32u + tid;
        const uint x = region[line * 32u];
        const uint hit = (x == value) ? line : 0xffffffffu;
        const uint first = simd_min(hit);
        if (first != 0xffffffffu) {
            if (tid == 0) status[0] = first;
            return;
        }
        uint pause = 0u;
        if (r >= 160u) pause = 375000u;
        else if (r >= 96u) pause = 150000u;
        else if (r >= 64u) pause = 20000u;
        else if (r >= 32u) pause = 1200u;
        else if (r >= 16u) pause = 150u;
        for (uint i = 0; i < pause; i++) {
            spin = fma(spin, 1.000001f, 0.000001f);
            spin = fma(spin, 1.000001f, -0.000001f);
        }
    }
    if (tid == 0) status[0] = 0xffffffffu;
    if (spin == 0.0f) status[1] = 0u;
}

kernel void kernel_flash_attn_ext_vec_reduce_rope(
        constant ds4_metal_args_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        constant ds4_metal_args_core_rope_affine_pair & rope,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    ds4_flash_attn_vec_reduce_row(args, htmp, dst, tgpig, tiisg, sgitg,
                                  (short)FC_flash_attn_ext_vec_reduce_NWG,
                                  (short)FC_flash_attn_ext_vec_reduce_DV);

    threadgroup_barrier(mem_flags::mem_device);

    const int n_nope = rope.head_dim - rope.n_dims;
    if (n_nope < 0) {
        return;
    }
    device char * row = dst + (uint64_t)tgpig * rope.row_bytes;
    ds4_rope_tail_pair_affine_row(rope,
                                  (device const char *)row,
                                  row,
                                  n_nope,
                                  rope.pos0,
                                  tiitg,
                                  (uint)(32 * FC_flash_attn_ext_vec_reduce_NWG));
}

kernel void kernel_core_flash_attn_vec_packed32_reduce_rope_f16_dk512_dv512(
        constant ds4_metal_args_flash_attn_ext_vec & args [[buffer(0)]],
        device const char * q                         [[buffer(1)]],
        device const char * k                         [[buffer(2)]],
        device const char * v                         [[buffer(3)]],
        device const char * mask                      [[buffer(4)]],
        device const char * sinks                     [[buffer(5)]],
        device const char * pad                       [[buffer(6)]],
        device       char * dst                       [[buffer(7)]],
        constant ds4_metal_args_core_rope_affine_pair & rope
                                                        [[buffer(8)]],
        threadgroup char * shmem [[threadgroup(0)]],
        uint head       [[threadgroup_position_in_grid]],
        ushort tiitg    [[thread_index_in_threadgroup]],
        ushort tiisg    [[thread_index_in_simdgroup]],
        ushort sgitg    [[simdgroup_index_in_threadgroup]]) {
    if (!FC_flash_attn_ext_vec_has_mask ||
        !FC_flash_attn_ext_vec_has_sinks ||
         FC_flash_attn_ext_vec_has_bias ||
         FC_flash_attn_ext_vec_has_scap ||
         FC_flash_attn_ext_vec_nsg != 1 ||
         FC_flash_attn_ext_vec_nwg != 32 ||
         FC_flash_attn_ext_vec_ns10 != 512 ||
         FC_flash_attn_ext_vec_ns20 != 512 ||
         args.ne01 != 1 || args.ne02 != 64 || args.ne03 != 1 ||
         args.ne_12_2 != 1 || args.ne_12_3 != 1 ||
         args.ne31 != 1 || args.ne32 != 1 || args.ne33 != 1 ||
         args.ne11 <= 0 || args.ne11 > 1024 || head >= (uint)args.ne02 ||
         args.nb02 != 2048 || args.nb11 != 1024 || args.nb21 != 1024 ||
         rope.head_dim != 512 || rope.n_dims != 64 ||
         rope.row_bytes != 2048 || rope.inverse == 0) {
        return;
    }

    ds4_flash_attn_vec_packed8_reduce_f16_512(
        args, q, k, v, mask, sinks, pad, dst, shmem,
        head, tiisg, sgitg);

    threadgroup_barrier(mem_flags::mem_device);

    const int n_nope = rope.head_dim - rope.n_dims;
    device char * row = dst + (uint64_t)head * rope.row_bytes;
    ds4_rope_tail_pair_affine_row(rope,
                                  (device const char *)row,
                                  row,
                                  n_nope,
                                  rope.pos0,
                                  tiitg,
                                  32u * 32u);
}

struct ds4_metal_args_core_indexer_qat {
    uint32_t n_rows;
    uint32_t head_dim;
    uint64_t row_stride;
};

kernel void kernel_core_indexer_hadamard_fp4_f32(
        constant ds4_metal_args_core_indexer_qat & args,
        device   char  * x,
        threadgroup float * scratch [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]]) {
    if (row >= args.n_rows || args.head_dim != 128u || tid >= 128u) {
        return;
    }

    threadgroup float *vals = scratch;
    threadgroup float *absbuf = scratch + 128;
    device float *xr = (device float *)(x + (uint64_t)row * args.row_stride);

    vals[tid] = xr[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 1u; stride < 128u; stride <<= 1u) {
        if ((tid & stride) == 0u) {
            const uint base = (tid & ~(2u * stride - 1u)) + (tid & (stride - 1u));
            const float a = vals[base];
            const float b = vals[base + stride];
            vals[base] = a + b;
            vals[base + stride] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float v = vals[tid] * 0.08838834764831845f;
    const uint block = tid >> 5u;
    const uint lane = tid & 31u;
    const uint block_base = block * 32u;
    absbuf[tid] = abs(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 16u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            absbuf[block_base + lane] = max(absbuf[block_base + lane],
                                            absbuf[block_base + lane + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float amax = max(absbuf[block_base], 7.052966104933725e-38f);
    const float scale = exp2(ceil(log2(amax / 6.0f)));
    xr[tid] = core_e2m1fn_dequant(clamp(v / scale, -6.0f, 6.0f)) * scale;
}

struct ds4_metal_args_core_indexer_scores_batch {
    uint32_t n_rows;
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t pos0;
    uint32_t key_format;
    uint32_t row_group_size;
    uint32_t mask_rows;
    uint32_t mask_stride;
    uint64_t q_token_stride;
    uint64_t q_head_stride;
    uint64_t weights_token_stride;
    uint64_t score_token_stride;
    float    scale;
};

static inline uint core_indexer_batch_visible_rows(
        constant ds4_metal_args_core_indexer_scores_batch &args,
        uint token) {
    const uint group = max(args.row_group_size, 1u);
    return min((args.pos0 + token + 1u) / group, args.n_rows);
}

kernel void kernel_core_indexer_scores_rows_direct(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *weights,
        device const char *indexer_key_cache,
        device char *scores,
        uint tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg * 4u + (uint)sg;
    if (row >= args.n_rows) return;
    const uint64_t kbase = (uint64_t)row * 128u + (uint64_t)lane * 4u;
    const float4 k = core_index_key_load4(indexer_key_cache, kbase, args.key_format);
    for (uint token = 0; token < args.n_tokens; token++) {
        device float *dst = (device float *)(scores +
            (uint64_t)token * args.score_token_stride) + row;
        if (row >= core_indexer_batch_visible_rows(args, token)) {
            if (lane == 0) *dst = -INFINITY;
            continue;
        }
        device const float *w = (device const float *)(weights +
            (uint64_t)token * args.weights_token_stride);
        float mine = 0.0f;
        for (uint head = 0; head < 32u; head++) {
            device const float4 *q4 = (device const float4 *)(q +
                (uint64_t)token * args.q_token_stride +
                (uint64_t)head * args.q_head_stride);
            const float s = simd_sum(dot(q4[lane], k));
            if ((uint)lane == head) mine = max(s * args.scale, 0.0f) * w[head];
        }
        float acc = 0.0f;
        for (ushort head = 0; head < 32; head++) acc += simd_shuffle(mine, head);
        if (lane == 0) *dst = acc;
    }
}

kernel void kernel_core_indexer_scores_rows_heads(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *weights,
        device const char *indexer_key_cache,
        device char *scores,
        uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint rows_per_group = 4u;
    constexpr uint heads_per_simdgroup = 8u;
    threadgroup float weighted[rows_per_group * 32u];
    const uint row0 = tg.x * rows_per_group;
    const uint token = tg.y;
    if (row0 >= args.n_rows || token >= args.n_tokens) return;
    const uint visible = core_indexer_batch_visible_rows(args, token);
    device float *dst = (device float *)(scores + (uint64_t)token * args.score_token_stride);
    if (row0 >= visible) {
        if (sg == 0 && lane < rows_per_group && row0 + lane < args.n_rows) dst[row0 + lane] = -INFINITY;
        return;
    }
    float4 k[rows_per_group];
    for (uint i = 0; i < rows_per_group; i++) {
        const uint64_t kbase = (uint64_t)min(row0 + i, args.n_rows - 1u) * 128u + (uint64_t)lane * 4u;
        k[i] = core_index_key_load4(indexer_key_cache, kbase, args.key_format);
    }
    device const float *w = (device const float *)(weights + (uint64_t)token * args.weights_token_stride);
    device const char *qt = q + (uint64_t)token * args.q_token_stride;
    for (uint j = 0; j < heads_per_simdgroup; j++) {
        const uint head = (uint)sg * heads_per_simdgroup + j;
        const float4 qh = ((device const float4 *)(qt + (uint64_t)head * args.q_head_stride))[lane];
        for (uint i = 0; i < rows_per_group; i++) {
            const float s = simd_sum(dot(qh, k[i]));
            if ((uint)lane == head) weighted[i * 32u + head] = max(s * args.scale, 0.0f) * w[head];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = row0 + (uint)sg;
    if (row >= args.n_rows) return;
    if (row >= visible) {
        if (lane == 0) dst[row] = -INFINITY;
        return;
    }
    const float mine = weighted[(uint)sg * 32u + lane];
    float acc = 0.0f;
    for (ushort head = 0; head < 32; head++) acc += simd_shuffle(mine, head);
    if (lane == 0) dst[row] = acc;
}

kernel void kernel_core_indexer_scores_rows_heads_tok(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *weights,
        device const char *indexer_key_cache,
        device char *scores,
        uint tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint rows_per_group = 4u;
    constexpr uint heads_per_simdgroup = 8u;
    threadgroup float weighted[rows_per_group * 32u];
    const uint row0 = tg * rows_per_group;
    if (row0 >= args.n_rows || args.n_tokens == 0u) return;
    const uint max_visible = core_indexer_batch_visible_rows(args, args.n_tokens - 1u);
    if (row0 >= max_visible) {
        if (sg == 0 && lane < rows_per_group && row0 + lane < args.n_rows) {
            for (uint token = 0u; token < args.n_tokens; token++) {
                device float *dst = (device float *)(scores + (uint64_t)token * args.score_token_stride);
                dst[row0 + lane] = -INFINITY;
            }
        }
        return;
    }
    float4 k[rows_per_group];
    for (uint i = 0; i < rows_per_group; i++) {
        const uint64_t kbase = (uint64_t)min(row0 + i, args.n_rows - 1u) * 128u + (uint64_t)lane * 4u;
        k[i] = core_index_key_load4(indexer_key_cache, kbase, args.key_format);
    }
    const uint row = row0 + (uint)sg;
    for (uint token = 0u; token < args.n_tokens; token++) {
        const uint visible = core_indexer_batch_visible_rows(args, token);
        device float *dst = (device float *)(scores + (uint64_t)token * args.score_token_stride);
        if (row0 >= visible) {
            if (sg == 0 && lane < rows_per_group && row0 + lane < args.n_rows) dst[row0 + lane] = -INFINITY;
            continue;
        }
        device const float *w = (device const float *)(weights + (uint64_t)token * args.weights_token_stride);
        device const char *qt = q + (uint64_t)token * args.q_token_stride;
        for (uint j = 0; j < heads_per_simdgroup; j++) {
            const uint head = (uint)sg * heads_per_simdgroup + j;
            const float4 qh = ((device const float4 *)(qt + (uint64_t)head * args.q_head_stride))[lane];
            for (uint i = 0; i < rows_per_group; i++) {
                const float s = simd_sum(dot(qh, k[i]));
                if ((uint)lane == head) weighted[i * 32u + head] = max(s * args.scale, 0.0f) * w[head];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row < args.n_rows) {
            if (row >= visible) {
                if (lane == 0) dst[row] = -INFINITY;
            } else {
                const float mine = weighted[(uint)sg * 32u + lane];
                float acc = 0.0f;
                for (ushort head = 0; head < 32; head++) acc += simd_shuffle(mine, head);
                if (lane == 0) dst[row] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <bool MASKED>
kernel void kernel_core_indexer_score_one_rows4_t(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *weights,
        device const char *indexer_key_cache,
        device char *scores,
        device const float *block_mask,
        uint tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tg * 4u + (uint)sg) * 4u;
    if (row0 >= args.n_rows) return;
    device float *dst = (device float *)scores;
    if (MASKED && block_mask[row0 / args.mask_rows] != 0.0f) {
        if (lane < 4u && row0 + lane < args.n_rows) dst[row0 + lane] = -INFINITY;
        return;
    }
    float4 k[4];
    for (uint i = 0; i < 4u; i++) {
        const uint64_t kbase = (uint64_t)min(row0 + i, args.n_rows - 1u) * 128u + (uint64_t)lane * 4u;
        k[i] = core_index_key_load4(indexer_key_cache, kbase, args.key_format);
    }
    device const float *w = (device const float *)weights;
    float mine[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint head = 0; head < 32u; head++) {
        const float4 qh = ((device const float4 *)(q + (uint64_t)head * args.q_head_stride))[lane];
        for (uint i = 0; i < 4u; i++) {
            const float s = simd_sum(dot(qh, k[i]));
            if ((uint)lane == head) mine[i] = max(s * args.scale, 0.0f) * w[head];
        }
    }
    for (uint i = 0; i < 4u; i++) {
        float acc = 0.0f;
        for (ushort head = 0; head < 32; head++) acc += simd_shuffle(mine[i], head);
        if (lane == 0 && row0 + i < args.n_rows) dst[row0 + i] = acc;
    }
}

typedef decltype(kernel_core_indexer_score_one_rows4_t<false>) core_indexer_score_one_rows4_t;
template [[host_name("kernel_core_indexer_score_one_rows4")]] kernel core_indexer_score_one_rows4_t
    kernel_core_indexer_score_one_rows4_t<false>;
template [[host_name("kernel_core_indexer_score_one_rows4_masked")]] kernel core_indexer_score_one_rows4_t
    kernel_core_indexer_score_one_rows4_t<true>;

template <bool MASKED>
kernel void kernel_core_indexer_score_rows_q_t(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *weights,
        device const char *indexer_key_cache,
        device char *scores,
        device const float *block_mask,
        uint tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tg * 4u + (uint)sg) * 4u;
    if (row0 >= args.n_rows) return;
    bool needed = false;
    for (uint qr = 0; qr < args.n_tokens; qr++) {
        if (row0 < core_indexer_batch_visible_rows(args, qr) &&
            !(MASKED && block_mask[(uint64_t)qr * args.mask_stride + row0 / args.mask_rows] != 0.0f)) {
            needed = true;
            break;
        }
    }
    if (!needed) {
        if (lane < 4u && row0 + lane < args.n_rows)
            for (uint qr = 0; qr < args.n_tokens; qr++)
                ((device float *)(scores + (uint64_t)qr * args.score_token_stride))[row0 + lane] =
                    -INFINITY;
        return;
    }
    float4 k[4];
    for (uint i = 0; i < 4u; i++) {
        const uint64_t kbase = (uint64_t)min(row0 + i, args.n_rows - 1u) * 128u + (uint64_t)lane * 4u;
        k[i] = core_index_key_load4(indexer_key_cache, kbase, args.key_format);
    }
    for (uint qr = 0; qr < args.n_tokens; qr++) {
        device float *dst = (device float *)(scores + (uint64_t)qr * args.score_token_stride);
        const uint visible = core_indexer_batch_visible_rows(args, qr);
        const bool live = row0 < visible &&
            !(MASKED && block_mask[(uint64_t)qr * args.mask_stride + row0 / args.mask_rows] != 0.0f);
        if (!live) {
            if (lane < 4u && row0 + lane < args.n_rows) dst[row0 + lane] = -INFINITY;
            continue;
        }
        device const float *w = (device const float *)(weights +
            (uint64_t)qr * args.weights_token_stride);
        device const char *qt = q + (uint64_t)qr * args.q_token_stride;
        float mine[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint head = 0; head < 32u; head++) {
            const float4 qh = ((device const float4 *)(qt + (uint64_t)head * args.q_head_stride))[lane];
            for (uint i = 0; i < 4u; i++) {
                const float s = simd_sum(dot(qh, k[i]));
                if ((uint)lane == head) mine[i] = max(s * args.scale, 0.0f) * w[head];
            }
        }
        for (uint i = 0; i < 4u; i++) {
            float acc = 0.0f;
            for (ushort head = 0; head < 32; head++) acc += simd_shuffle(mine[i], head);
            if (lane == 0 && row0 + i < args.n_rows)
                dst[row0 + i] = row0 + i < visible ? acc : -INFINITY;
        }
    }
}

typedef decltype(kernel_core_indexer_score_rows_q_t<false>) core_indexer_score_rows_q_t;
template [[host_name("kernel_core_indexer_score_rows_q")]] kernel core_indexer_score_rows_q_t
    kernel_core_indexer_score_rows_q_t<false>;
template [[host_name("kernel_core_indexer_score_rows_q_masked")]] kernel core_indexer_score_rows_q_t
    kernel_core_indexer_score_rows_q_t<true>;

kernel void kernel_core_indexer_scores_batch(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *weights,
        device const char *indexer_key_cache,
        device char *scores,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint row = tgpig.x;
    const uint token = tgpig.y;
    if (row >= args.n_rows || token >= args.n_tokens) return;

    device float *dst = (device float *)(scores +
        (uint64_t)token * args.score_token_stride) + row;
    const uint visible = core_indexer_batch_visible_rows(args, token);
    if (row >= visible) {
        if (tid == 0) *dst = -INFINITY;
        return;
    }

    const uint nth = ntg_u.x;
    float score = 0.0f;
    for (uint h = 0; h < args.n_head; h++) {
        float partial = 0.0f;
        device const float *qh = (device const float *)(q +
            (uint64_t)token * args.q_token_stride +
            (uint64_t)h     * args.q_head_stride);
        for (uint d = tid; d < args.head_dim; d += nth) {
            const float k = core_index_key_load(indexer_key_cache,
                                                      (uint64_t)row * args.head_dim + d,
                                                      args.key_format);
            partial += qh[d] * k;
        }
        scratch[tid] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = nth >> 1; step > 0; step >>= 1) {
            if (tid < step) scratch[tid] += scratch[tid + step];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            device const float *w = (device const float *)(weights +
                (uint64_t)token * args.weights_token_stride);
            score += max(scratch[0] * args.scale, 0.0f) * w[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) *dst = score;
}

kernel void kernel_core_indexer_scores_tiled_f32(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *weights,
        device const char *indexer_key_cache,
        device char *scores,
        threadgroup float *shared [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TM = 8;
    constexpr uint TN = 32;
    constexpr uint TS = 8;
    constexpr uint D  = 128;

    const uint row_base = tgpig.x * TN;
    const uint token_base = tgpig.y * TM;

    threadgroup float *qtg = shared;
    threadgroup float *ktg = qtg + TM*D;
    threadgroup float *dot = ktg + TN*D;

    const uint last_token = min(token_base + TM, args.n_tokens);
    const uint max_visible = last_token > token_base ?
        core_indexer_batch_visible_rows(args, last_token - 1u) : 0u;

    if (row_base >= max_visible) {
        for (uint i = tid; i < TM*TN; i += 128) {
            const uint tr = i / TN;
            const uint rc = i - tr*TN;
            const uint token = token_base + tr;
            const uint row = row_base + rc;
            if (token < args.n_tokens && row < args.n_rows) {
                device float *dst = (device float *)(scores +
                    (uint64_t)token * args.score_token_stride) + row;
                *dst = -INFINITY;
            }
        }
        return;
    }

    for (uint i = tid; i < TN*D; i += 128) {
        const uint rc = i / D;
        const uint d = i - rc*D;
        const uint row = row_base + rc;
        float v = 0.0f;
        if (row < args.n_rows) {
            v = core_index_key_load(indexer_key_cache,
                                          (uint64_t)row * args.head_dim + d,
                                          args.key_format);
        }
        ktg[i] = v;
    }

    const uint cell0 = lane;
    const uint cell1 = lane + 32u;
    const uint token_row0 = cell0 >> 3;
    const uint token_row1 = cell1 >> 3;
    const uint sub0 = cell0 & 7u;
    const uint sub1 = cell1 & 7u;
    const uint col0 = (uint)sg * TS + sub0;
    const uint col1 = (uint)sg * TS + sub1;
    const uint token0 = token_base + token_row0;
    const uint token1 = token_base + token_row1;
    const uint row0 = row_base + col0;
    const uint row1 = row_base + col1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint head = 0; head < args.n_head; head++) {
        for (uint i = tid; i < TM*D; i += 128) {
            const uint tr = i / D;
            const uint d = i - tr*D;
            const uint token = token_base + tr;
            float v = 0.0f;
            if (token < args.n_tokens) {
                device const float *qrow = (device const float *)(q +
                    (uint64_t)token * args.q_token_stride +
                    (uint64_t)head  * args.q_head_stride);
                v = qrow[d];
            }
            qtg[i] = v;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 mdot = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint db = 0; db < D/TS; db++) {
            simdgroup_float8x8 mq;
            simdgroup_float8x8 mk;
            simdgroup_load(mq, qtg + db*TS, D, 0, false);
            simdgroup_load(mk, ktg + ((uint)sg * TS) * D + db*TS, D, 0, true);
            simdgroup_multiply_accumulate(mdot, mq, mk, mdot);
        }

        simdgroup_store(mdot, dot + (uint)sg * TS, TN, 0, false);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (token0 < args.n_tokens && row0 < args.n_rows) {
            device const float *w = (device const float *)(weights +
                (uint64_t)token0 * args.weights_token_stride);
            const float s = dot[token_row0*TN + col0];
            acc0 += max(s * args.scale, 0.0f) * w[head];
        }
        if (token1 < args.n_tokens && row1 < args.n_rows) {
            device const float *w = (device const float *)(weights +
                (uint64_t)token1 * args.weights_token_stride);
            const float s = dot[token_row1*TN + col1];
            acc1 += max(s * args.scale, 0.0f) * w[head];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (token0 < args.n_tokens && row0 < args.n_rows) {
        const uint visible = core_indexer_batch_visible_rows(args, token0);
        device float *dst = (device float *)(scores +
            (uint64_t)token0 * args.score_token_stride) + row0;
        *dst = row0 < visible ? acc0 : -INFINITY;
    }
    if (token1 < args.n_tokens && row1 < args.n_rows) {
        const uint visible = core_indexer_batch_visible_rows(args, token1);
        device float *dst = (device float *)(scores +
            (uint64_t)token1 * args.score_token_stride) + row1;
        *dst = row1 < visible ? acc1 : -INFINITY;
    }
}

kernel void kernel_core_indexer_scores_tiled(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *weights,
        device const char *indexer_key_cache,
        device char *scores,
        threadgroup float *shared [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TM = 8;
    constexpr uint TN = 32;
    constexpr uint TS = 8;
    constexpr uint D  = 128;

    const uint row_base = tgpig.x * TN;
    const uint token_base = tgpig.y * TM;

    threadgroup half *qtg = (threadgroup half *)shared;
    threadgroup half *ktg = qtg + TM*D;
    threadgroup float *dot = (threadgroup float *)(ktg + TN*D);

    const uint last_token = min(token_base + TM, args.n_tokens);
    const uint max_visible = last_token > token_base ?
        core_indexer_batch_visible_rows(args, last_token - 1u) : 0u;

    if (row_base >= max_visible) {
        for (uint i = tid; i < TM*TN; i += 128) {
            const uint tr = i / TN;
            const uint rc = i - tr*TN;
            const uint token = token_base + tr;
            const uint row = row_base + rc;
            if (token < args.n_tokens && row < args.n_rows) {
                device float *dst = (device float *)(scores +
                    (uint64_t)token * args.score_token_stride) + row;
                *dst = -INFINITY;
            }
        }
        return;
    }

    for (uint i = tid; i < TN*D; i += 128) {
        const uint rc = i / D;
        const uint d = i - rc*D;
        const uint row = row_base + rc;
        half v = half(0.0f);
        if (row < args.n_rows) {
            v = half(core_index_key_load(indexer_key_cache,
                                               (uint64_t)row * args.head_dim + d,
                                               args.key_format));
        }
        ktg[i] = v;
    }

    const uint cell0 = lane;
    const uint cell1 = lane + 32u;
    const uint token_row0 = cell0 >> 3;
    const uint token_row1 = cell1 >> 3;
    const uint sub0 = cell0 & 7u;
    const uint sub1 = cell1 & 7u;
    const uint col0 = (uint)sg * TS + sub0;
    const uint col1 = (uint)sg * TS + sub1;
    const uint token0 = token_base + token_row0;
    const uint token1 = token_base + token_row1;
    const uint row0 = row_base + col0;
    const uint row1 = row_base + col1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint head = 0; head < args.n_head; head++) {
        for (uint i = tid; i < TM*D; i += 128) {
            const uint tr = i / D;
            const uint d = i - tr*D;
            const uint token = token_base + tr;
            half v = half(0.0f);
            if (token < args.n_tokens) {
                device const float *qrow = (device const float *)(q +
                    (uint64_t)token * args.q_token_stride +
                    (uint64_t)head  * args.q_head_stride);
                v = half(qrow[d]);
            }
            qtg[i] = v;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 mdot = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint db = 0; db < D/TS; db++) {
            simdgroup_half8x8 mq;
            simdgroup_half8x8 mk;
            simdgroup_load(mq, qtg + db*TS, D, 0, false);
            simdgroup_load(mk, ktg + ((uint)sg * TS) * D + db*TS, D, 0, true);
            simdgroup_multiply_accumulate(mdot, mq, mk, mdot);
        }

        simdgroup_store(mdot, dot + (uint)sg * TS, TN, 0, false);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (token0 < args.n_tokens && row0 < args.n_rows) {
            device const float *w = (device const float *)(weights +
                (uint64_t)token0 * args.weights_token_stride);
            const float s = dot[token_row0*TN + col0];
            acc0 += max(s * args.scale, 0.0f) * w[head];
        }
        if (token1 < args.n_tokens && row1 < args.n_rows) {
            device const float *w = (device const float *)(weights +
                (uint64_t)token1 * args.weights_token_stride);
            const float s = dot[token_row1*TN + col1];
            acc1 += max(s * args.scale, 0.0f) * w[head];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (token0 < args.n_tokens && row0 < args.n_rows) {
        const uint visible = core_indexer_batch_visible_rows(args, token0);
        device float *dst = (device float *)(scores +
            (uint64_t)token0 * args.score_token_stride) + row0;
        *dst = row0 < visible ? acc0 : -INFINITY;
    }
    if (token1 < args.n_tokens && row1 < args.n_rows) {
        const uint visible = core_indexer_batch_visible_rows(args, token1);
        device float *dst = (device float *)(scores +
            (uint64_t)token1 * args.score_token_stride) + row1;
        *dst = row1 < visible ? acc1 : -INFINITY;
    }
}

#ifdef DS4_METAL_HAS_TENSOR
template <bool SKIP_INVISIBLE>
kernel void kernel_core_indexer_scores_nax_impl(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *weights,
        device const char *indexer_key_cache,
        device char *scores,
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 64, BN = 64, D = 128, DP = D + 8;
    threadgroup half ktg[BN * DP];
    const uint row_base = tgpig.x * BN;
    const uint token_base = tgpig.y * BM;
    if (SKIP_INVISIBLE && token_base < args.n_tokens) {
        const uint token_end = min(token_base + BM, args.n_tokens);
        if (row_base >= core_indexer_batch_visible_rows(args, token_end - 1u)) {
            for (uint i = tid; i < BM * BN; i += 128) {
                const uint t = token_base + i / BN, row = row_base + i % BN;
                if (t < token_end && row < args.n_rows)
                    ((device float *)(scores + (uint64_t)t * args.score_token_stride))[row] = -INFINITY;
            }
            return;
        }
    }
    for (uint i = tid; i < BN * D; i += 128) {
        const uint rc = i / D, d = i - rc * D;
        const uint row = row_base + rc;
        ktg[rc * DP + d] = row < args.n_rows
            ? (half)core_index_key_load(indexer_key_cache, (uint64_t)row * args.head_dim + d, args.key_format)
            : (half)0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short2 fc = ds4_core_frag_coord(lane);
    const uint tm = 32u * (sg >> 1), tn = 32u * (sg & 1u);
    uint tok[2][2];
    FOR_UNROLL (short m = 0; m < 2; m++) {
        tok[m][0] = token_base + tm + 16u * m + (uint)fc.y;
        tok[m][1] = tok[m][0] + 8u;
    }
    vec<float, 8> acc[2][2];
    FOR_UNROLL (short m = 0; m < 2; m++) FOR_UNROLL (short n = 0; n < 2; n++) acc[m][n] = 0.0f;
    for (uint head = 0; head < args.n_head; head++) {
        vec<float, 8> s[2][2];
        FOR_UNROLL (short m = 0; m < 2; m++) FOR_UNROLL (short n = 0; n < 2; n++) s[m][n] = 0.0f;
        FOR_UNROLL (uint kk = 0; kk < D; kk += 16) {
            vec<half, 8> a[2], b[2];
            FOR_UNROLL (short m = 0; m < 2; m++) {
                FOR_UNROLL (short r = 0; r < 2; r++) {
                    const uint t = tok[m][r];
                    if (t < args.n_tokens) {
                        device const float *qr = (device const float *)(q + (uint64_t)t * args.q_token_stride +
                                                                         (uint64_t)head * args.q_head_stride) + kk + fc.x;
                        const float4 v = *(device const float4 *)qr;
                        a[m][4 * r + 0] = (half)v.x; a[m][4 * r + 1] = (half)v.y;
                        a[m][4 * r + 2] = (half)v.z; a[m][4 * r + 3] = (half)v.w;
                    } else {
                        FOR_UNROLL (short j = 0; j < 4; j++) a[m][4 * r + j] = (half)0.0h;
                    }
                }
            }
            FOR_UNROLL (short n = 0; n < 2; n++) {
                threadgroup const half *kb = ktg + (tn + 16u * n + (uint)fc.y) * DP + kk + fc.x;
                FOR_UNROLL (short j = 0; j < 4; j++) { b[n][j] = kb[j]; b[n][4 + j] = kb[8 * DP + j]; }
            }
            FOR_UNROLL (short m = 0; m < 2; m++) ds4_core_frag_mma(s[m][0], s[m][1], a[m], b[0], b[1]);
        }
        FOR_UNROLL (short m = 0; m < 2; m++) {
            FOR_UNROLL (short r = 0; r < 2; r++) {
                const uint t = tok[m][r];
                const float w = t < args.n_tokens
                    ? ((device const float *)(weights + (uint64_t)t * args.weights_token_stride))[head] : 0.0f;
                FOR_UNROLL (short n = 0; n < 2; n++) FOR_UNROLL (short j = 0; j < 4; j++)
                    acc[m][n][4 * r + j] += max(s[m][n][4 * r + j] * args.scale, 0.0f) * w;
            }
        }
    }
    FOR_UNROLL (short m = 0; m < 2; m++) {
        FOR_UNROLL (short r = 0; r < 2; r++) {
            const uint t = tok[m][r];
            if (t >= args.n_tokens) continue;
            const uint visible = core_indexer_batch_visible_rows(args, t);
            device float *dst = (device float *)(scores + (uint64_t)t * args.score_token_stride);
            FOR_UNROLL (short n = 0; n < 2; n++) FOR_UNROLL (short j = 0; j < 4; j++) {
                const uint row = row_base + tn + 16u * n + (uint)fc.x + j;
                if (row < args.n_rows) dst[row] = row < visible ? acc[m][n][4 * r + j] : -INFINITY;
            }
        }
    }
}

typedef decltype(kernel_core_indexer_scores_nax_impl<false>) kernel_core_indexer_scores_nax_t;
template [[host_name("kernel_core_indexer_scores_nax")]] kernel kernel_core_indexer_scores_nax_t
    kernel_core_indexer_scores_nax_impl<false>;
template [[host_name("kernel_core_indexer_scores_nax_skip")]] kernel kernel_core_indexer_scores_nax_t
    kernel_core_indexer_scores_nax_impl<true>;

kernel void kernel_core_indexer_pack_half(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const char *q,
        device const char *indexer_key_cache,
        device half *q_h,
        device half *k_h,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tgpig.x * 4u + (uint)sg;
    const uint t_pad = (args.n_tokens + 63u) & ~63u;
    const uint r_pad = (args.n_rows + 127u) & ~127u;
    const uint q_rows = args.n_head * t_pad;
    const uint d4 = (uint)lane * 4u;
    if (row < q_rows) {
        const uint h = row / t_pad;
        const uint t = row - h * t_pad;
        half4 v = half4(0.0h);
        if (t < args.n_tokens) {
            device const float *qr = (device const float *)(q + (uint64_t)t * args.q_token_stride +
                                                            (uint64_t)h * args.q_head_stride);
            v = half4(*(device const float4 *)(qr + d4));
        }
        *(device half4 *)(q_h + (uint64_t)row * 128u + d4) = v;
    } else {
        const uint k = row - q_rows;
        if (k < r_pad) {
            half4 v = half4(0.0h);
            if (k < args.n_rows) {
                const uint64_t base = (uint64_t)k * args.head_dim + d4;
                v = half4(core_index_key_load(indexer_key_cache, base + 0u, args.key_format),
                          core_index_key_load(indexer_key_cache, base + 1u, args.key_format),
                          core_index_key_load(indexer_key_cache, base + 2u, args.key_format),
                          core_index_key_load(indexer_key_cache, base + 3u, args.key_format));
            }
            *(device half4 *)(k_h + (uint64_t)k * 128u + d4) = v;
        }
    }
}

template <bool SKIP_INVISIBLE>
kernel void kernel_core_indexer_scores_nax_direct_impl(
        constant ds4_metal_args_core_indexer_scores_batch & args,
        device const half *q_h,
        device const char *weights,
        device const half *k_h,
        device char *scores,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr uint BM = 64u, BN = 128u;
    const uint row_base = tgpig.x * BN;
    const uint token_base = tgpig.y * BM;
    if (token_base >= args.n_tokens || row_base >= args.n_rows) return;
    const uint nt = min(BM, args.n_tokens - token_base);
    const uint nr = min(BN, args.n_rows - row_base);
    if (SKIP_INVISIBLE && row_base >= core_indexer_batch_visible_rows(args, token_base + nt - 1u)) {
        for (uint i = tid; i < nt * nr; i += 128u) {
            const uint dt = i / nr, dr = i - dt * nr;
            ((device float *)(scores + (uint64_t)(token_base + dt) * args.score_token_stride))[row_base + dr] = -INFINITY;
        }
        return;
    }
    const uint t_pad = (args.n_tokens + 63u) & ~63u;
    const uint H = args.n_head;
    threadgroup float w_tg[32u * 64u];
    const uint h_blk = min(H, 32u);
    for (uint i = tid; i < h_blk * 64u; i += 128u) {
        const uint h = i >> 6u, dt = i & 63u;
        w_tg[i] = dt < nt
            ? ((device const float *)(weights + (uint64_t)(token_base + dt) * args.weights_token_stride))[h] * args.scale
            : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto K_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(k_h + (uint64_t)row_base * 128u), dextents<int32_t, 2>(128, 128));
    auto Q0_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(q_h + (uint64_t)token_base * 128u), dextents<int32_t, 2>(128, 64));

    constexpr auto d_mul = matmul2d_descriptor(64, 128, 128, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
    matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    auto sT = op_mul.get_destination_cooperative_tensor<decltype(Q0_ten), decltype(K_ten), float>();
    auto dT = op_mul.get_destination_cooperative_tensor<decltype(Q0_ten), decltype(K_ten), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
        if (sT.is_valid_element(i)) sT[i] = 0.0f;
    }

    for (uint h = 0u; h < h_blk; h++) {
        auto Qh_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            (device half *)(q_h + ((uint64_t)h * t_pad + token_base) * 128u), dextents<int32_t, 2>(128, 64));
        op_mul.run(Qh_ten, K_ten, dT);
        const uint wbase = h * 64u;
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < dT.get_capacity(); ++i) {
            if (dT.is_valid_element(i)) {
                auto idx = dT.get_multidimensional_index(i);
                sT[i] = fma(max(dT[i], 0.0f), w_tg[wbase + (uint)idx[1]], sT[i]);
            }
        }
    }

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
        if (sT.is_valid_element(i)) {
            auto idx = sT.get_multidimensional_index(i);
            const uint dt = (uint)idx[1], dr = (uint)idx[0];
            if (dt < nt) {
                const uint vis = core_indexer_batch_visible_rows(args, token_base + dt);
                if (row_base + dr >= vis) sT[i] = -INFINITY;
            }
        }
    }
    const bool contig_stride = (args.score_token_stride & 3ull) == 0ull;
    if (nt == BM && nr == BN && contig_stride) {
        const int s_stride = (int)(args.score_token_stride >> 2u);
        auto S_ten = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            (device float *)(scores + (uint64_t)token_base * args.score_token_stride) + row_base,
            dextents<int32_t, 2>(128, 64), array<int, 2>({1, s_stride}));
        sT.store(S_ten);
    } else {
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto idx = sT.get_multidimensional_index(i);
                const uint dt = (uint)idx[1], dr = (uint)idx[0];
                if (dt < nt && dr < nr) {
                    ((device float *)(scores + (uint64_t)(token_base + dt) * args.score_token_stride))[row_base + dr] = sT[i];
                }
            }
        }
    }
}

typedef decltype(kernel_core_indexer_scores_nax_direct_impl<false>) kernel_core_indexer_scores_nax_direct_t;
template [[host_name("kernel_core_indexer_scores_nax_direct")]] kernel kernel_core_indexer_scores_nax_direct_t
    kernel_core_indexer_scores_nax_direct_impl<false>;
template [[host_name("kernel_core_indexer_scores_nax_direct_skip")]] kernel kernel_core_indexer_scores_nax_direct_t
    kernel_core_indexer_scores_nax_direct_impl<true>;
#endif

struct ds4_metal_args_core_kv_store {
    uint32_t n_tokens;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t cap;
    uint32_t pos0;
    uint32_t ring;
    uint32_t pos_from_base;
    uint32_t pad0;
};

kernel void kernel_core_kv_store_f16(
        constant ds4_metal_args_core_kv_store &args,
        device const float *k,
        device const float *v,
        device half *kc,
        device half *vc,
        device const uint *pos_base,
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x, h = tg.y;
    if (t >= args.n_tokens || h >= args.n_head_kv) return;
    const uint pos = (args.pos_from_base ? pos_base[0] : 0u) + args.pos0 + t;
    if (!args.ring && pos >= args.cap) return;
    const uint row = args.ring ? pos % args.cap : pos;
    const ulong src = ((ulong)t * args.n_head_kv + h) * args.head_dim;
    const ulong dst = ((ulong)h * args.cap + row) * args.head_dim;
    for (uint d = tid; d < args.head_dim; d += 64u) {
        kc[dst + d] = half(k[src + d]);
        vc[dst + d] = half(v[src + d]);
    }
}

struct ds4_metal_args_core_window_mask {
    uint32_t n_tokens;
    uint32_t cap;
    uint32_t window;
    uint32_t pos0;
    uint32_t n_keys;
};

kernel void kernel_core_window_mask(
        constant ds4_metal_args_core_window_mask &args,
        device half *mask,
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.y;
    const uint r = tg.x * 256u + tid;
    if (t >= args.n_tokens || r >= args.n_keys) return;
    const int qpos = (int)(args.pos0 + t);
    const int d = (int)(((uint)qpos % args.cap + args.cap - r) % args.cap);
    const int p = qpos - d;
    const bool valid = p >= 0 && (uint)(qpos - p) < args.window;
    mask[(ulong)t * args.n_keys + r] = valid ? half(0.0h) : half(-INFINITY);
}

struct ds4_metal_args_core_indexer_key_store {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t head_dim;
    uint32_t rot_dim;
    uint32_t n_ctx_orig;
    uint32_t cache_f16;
    uint32_t pad0;
    float    eps;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    float    pad1;
};

kernel void kernel_core_indexer_key_store(
        constant ds4_metal_args_core_indexer_key_store & args,
        device const char *raw_k,
        device const char *weight,
        device const char *bias,
        device       char *indexer_key_cache,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint token = tgpig.x;
    if (token >= args.n_tokens) return;

    const uint pos = args.pos0 + token;
    if (pos >= args.cache_cap) return;

    const uint nth = ntg_u.x;
    const uint head_dim = args.head_dim;
    const uint rot_dim = args.rot_dim;

    device const float *src =
        (device const float *)(raw_k + (uint64_t)token * head_dim * sizeof(float));
    device const float *w = (device const float *)weight;
    device const float *b = (device const float *)bias;

    float sum = 0.0f;
    for (uint i = tid; i < head_dim; i += nth) {
        sum += src[i];
    }
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0; step >>= 1) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = scratch[0] / (float)head_dim;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ss = 0.0f;
    for (uint i = tid; i < head_dim; i += nth) {
        const float d = src[i] - mean;
        ss += d * d;
    }
    scratch[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0; step >>= 1) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(scratch[0] / (float)head_dim + args.eps);

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)rot_dim,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }
    const float theta_base = (float)pos;
    const float inv_ndims = -1.0f / (float)rot_dim;

    if (args.cache_f16 != 0u) {
        device half *dst =
            (device half *)(indexer_key_cache +
                (uint64_t)pos * head_dim * sizeof(half));
        for (uint i = tid; i < head_dim; i += nth) {
            if (i < rot_dim) {
                if ((i & 1u) != 0u) continue;
                const uint rel_i0 = i;
#ifdef DS4_METAL_ROPE_EXP2_LOG2
                const float theta = theta_base * exp2(inv_ndims * (float)rel_i0 * log2(args.freq_base));
#else
                const float theta = theta_base * pow(args.freq_base, inv_ndims * (float)rel_i0);
#endif
                float cos_theta;
                float sin_theta;
                rope_yarn(theta,
                              args.freq_scale,
                              corr_dims,
                              (int)rel_i0,
                              args.ext_factor,
                              args.attn_factor,
                              &cos_theta,
                              &sin_theta);
                const float x0 = (src[i] - mean) * inv * w[i] + b[i];
                const uint j = i + 1u;
                const float x1 = (src[j] - mean) * inv * w[j] + b[j];
                dst[i] = (half)(x0 * cos_theta - x1 * sin_theta);
                dst[j] = (half)(x0 * sin_theta + x1 * cos_theta);
            } else if (i >= rot_dim) {
                const float x = (src[i] - mean) * inv * w[i] + b[i];
                dst[i] = (half)x;
            }
        }
    } else {
        device float *dst =
            (device float *)(indexer_key_cache +
                (uint64_t)pos * head_dim * sizeof(float));
        for (uint i = tid; i < head_dim; i += nth) {
            if (i < rot_dim) {
                if ((i & 1u) != 0u) continue;
                const uint rel_i0 = i;
#ifdef DS4_METAL_ROPE_EXP2_LOG2
                const float theta = theta_base * exp2(inv_ndims * (float)rel_i0 * log2(args.freq_base));
#else
                const float theta = theta_base * pow(args.freq_base, inv_ndims * (float)rel_i0);
#endif
                float cos_theta;
                float sin_theta;
                rope_yarn(theta,
                              args.freq_scale,
                              corr_dims,
                              (int)rel_i0,
                              args.ext_factor,
                              args.attn_factor,
                              &cos_theta,
                              &sin_theta);
                const float x0 = (src[i] - mean) * inv * w[i] + b[i];
                const uint j = i + 1u;
                const float x1 = (src[j] - mean) * inv * w[j] + b[j];
                dst[i] = x0 * cos_theta - x1 * sin_theta;
                dst[j] = x0 * sin_theta + x1 * cos_theta;
            } else if (i >= rot_dim) {
                const float x = (src[i] - mean) * inv * w[i] + b[i];
                dst[i] = x;
            }
        }
    }
}

struct ds4_metal_args_core_attention_full {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_len;
    uint32_t cache_cap;
    uint32_t n_head;
    uint32_t qk_dim;
    uint32_t value_dim;
    uint32_t pad0;
    uint32_t cache_f16;
    uint32_t pad1;
    uint32_t pad2;
    float    scale;
};

kernel void kernel_core_attention_full(
        constant ds4_metal_args_core_attention_full & args,
        device const char *q,
        device const char *key_cache,
        device const char *value_cache,
        device       char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint token = tgpig.x;
    const uint head = tgpig.y;
    if (token >= args.n_tokens || head >= args.n_head) return;

    const uint nth = ntg_u.x;
    const uint qk4 = args.qk_dim / 4u;
    const uint visible = min(args.cache_len, args.pos0 + token + 1u);
    threadgroup float *red = scratch;
    threadgroup float *scores = scratch + 256u;

    device const float4 *q4 = (device const float4 *)(q +
        ((uint64_t)token * args.n_head + head) * args.qk_dim * sizeof(float));

    if (args.pad0 == 2u) {
        for (uint s = tid; s < visible; s += nth) {
            const uint64_t kbase = ((uint64_t)s * args.n_head + head) * args.qk_dim;
            float dotv = 0.0f;
            for (uint i = 0; i < qk4; i++) {
                dotv += dot(q4[i],
                            core_cache_load4_f32_or_f16(key_cache,
                                                        kbase + 4u * (uint64_t)i,
                                                        args.cache_f16));
            }
            scores[s] = dotv * args.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float max_score = -INFINITY;
            for (uint s = 0; s < visible; s++) {
                max_score = max(max_score, scores[s]);
            }
            float sum = 0.0f;
            for (uint s = 0; s < visible; s++) {
                const float w = exp(scores[s] - max_score);
                scores[s] = w;
                sum += w;
            }
            red[0] = max(sum, 1.0e-20f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float denom = red[0];
        device float *out = (device float *)(heads +
            ((uint64_t)token * args.n_head + head) * args.value_dim * sizeof(float));
        for (uint d = tid; d < args.value_dim; d += nth) {
            float acc = 0.0f;
            for (uint s = 0; s < visible; s++) {
                const uint64_t vbase = ((uint64_t)s * args.n_head + head) * args.value_dim;
                acc += scores[s] *
                       core_cache_load_f32_or_f16(value_cache,
                                                       vbase + d,
                                                       args.cache_f16);
            }
            out[d] = acc / denom;
        }
        return;
    }

    if (args.pad0 == 1u) {
        if (tid == 0u) {
            float max_score = -INFINITY;
            for (uint s = 0; s < visible; s++) {
                const uint64_t kbase = ((uint64_t)s * args.n_head + head) * args.qk_dim;
                float dotv = 0.0f;
                for (uint i = 0; i < qk4; i++) {
                    dotv += dot(q4[i],
                                core_cache_load4_f32_or_f16(key_cache,
                                                            kbase + 4u * (uint64_t)i,
                                                            args.cache_f16));
                }
                const float score = dotv * args.scale;
                scores[s] = score;
                max_score = max(max_score, score);
            }
            float sum = 0.0f;
            for (uint s = 0; s < visible; s++) {
                const float w = exp(scores[s] - max_score);
                scores[s] = w;
                sum += w;
            }
            red[0] = max(sum, 1.0e-20f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float denom = red[0];
        device float *out = (device float *)(heads +
            ((uint64_t)token * args.n_head + head) * args.value_dim * sizeof(float));
        for (uint d = tid; d < args.value_dim; d += nth) {
            float acc = 0.0f;
            for (uint s = 0; s < visible; s++) {
                const uint64_t vbase = ((uint64_t)s * args.n_head + head) * args.value_dim;
                acc += scores[s] *
                       core_cache_load_f32_or_f16(value_cache,
                                                       vbase + d,
                                                       args.cache_f16);
            }
            out[d] = acc / denom;
        }
        return;
    }

    float local_max = -INFINITY;
    for (uint s = tid; s < visible; s += nth) {
        const uint64_t kbase = ((uint64_t)s * args.n_head + head) * args.qk_dim;
        float dotv = 0.0f;
        for (uint i = 0; i < qk4; i++) {
            dotv += dot(q4[i],
                        core_cache_load4_f32_or_f16(key_cache,
                                                    kbase + 4u * (uint64_t)i,
                                                    args.cache_f16));
        }
        const float score = dotv * args.scale;
        scores[s] = score;
        local_max = max(local_max, score);
    }
    red[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0; step >>= 1) {
        if (tid < step) red[tid] = max(red[tid], red[tid + step]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_score = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint s = tid; s < visible; s += nth) {
        const float w = exp(scores[s] - max_score);
        scores[s] = w;
        local_sum += w;
    }
    red[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float denom = max(red[0], 1.0e-20f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out = (device float *)(heads +
        ((uint64_t)token * args.n_head + head) * args.value_dim * sizeof(float));
    for (uint d = tid; d < args.value_dim; d += nth) {
        float acc = 0.0f;
        for (uint s = 0; s < visible; s++) {
            const uint64_t vbase = ((uint64_t)s * args.n_head + head) * args.value_dim;
            acc += scores[s] *
                   core_cache_load_f32_or_f16(value_cache,
                                                   vbase + d,
                                                   args.cache_f16);
        }
        out[d] = acc / denom;
    }
}

struct ds4_metal_args_core_attn_prep {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_rot;
    uint32_t n_idx_head;
    uint32_t idx_dim;
    uint32_t pos0;
    uint32_t cache_cap;
    float    rope_base;
    float    eps;
    uint32_t pad0;
    float    rope_mscale;
    float    rope_freq[32];
};

static inline void core_rope_neox_mrope(thread float *x, uint n_rot, uint4 p3, constant float *freq, float mscale) {
    const uint nh = n_rot / 2;
    for (uint i = 0; i < nh; i++) {
        const uint m = i % 3;
        const uint pos = m == 0 ? p3.x : (m == 1 ? p3.y : p3.z);
        const float theta = (float)pos * freq[i];
        const float c = cos(theta) * mscale, s = sin(theta) * mscale;
        const float x0 = x[i], x1 = x[i + nh];
        x[i] = x0 * c - x1 * s;
        x[i + nh] = x0 * s + x1 * c;
    }
}

static inline void core_attn_prep_slot(
        constant ds4_metal_args_core_attn_prep &args, uint slot, uint tok, uint pos, uint4 p3,
        device const float *qg, device const float *kproj, device const float *vproj,
        device const float *iq, device const float *ik,
        device const float *g_q, device const float *g_k, device const float *g_iq,
        device float *q_out, device float *gate_out, device half *k_cache, device half *v_cache,
        device float *iq_out, device float *ik_cache, threadgroup float *row, ushort tiisg) {
    const uint H = args.n_head, Hkv = args.n_head_kv, D = args.head_dim;
    const uint Hi = args.n_idx_head, Di = args.idx_dim;
    float v[8];
    float tmp[64];

    if (slot < H) {
        const uint npt = D / 32;
        device const float *src = qg + ((uint64_t)tok * H + slot) * 2 * D;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)D + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_q[tiisg * npt + i];
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            core_rope_neox_mrope(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float *dq = q_out + ((uint64_t)tok * H + slot) * D;
        device float *dg = gate_out + ((uint64_t)tok * H + slot) * D;
        for (uint i = 0; i < npt; i++) {
            dq[tiisg * npt + i] = row[tiisg * npt + i];
            dg[tiisg * npt + i] = src[D + tiisg * npt + i];
        }
        return;
    }
    if (slot < H + Hkv) {
        const uint h = slot - H;
        const uint npt = D / 32;
        device const float *src = kproj + ((uint64_t)tok * Hkv + h) * D;
        device const float *vs = vproj + ((uint64_t)tok * Hkv + h) * D;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)D + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_k[tiisg * npt + i];
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            core_rope_neox_mrope(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device half *dk = k_cache + ((uint64_t)pos * Hkv + h) * D;
        device half *dv = v_cache + ((uint64_t)pos * Hkv + h) * D;
        for (uint i = 0; i < npt; i++) {
            dk[tiisg * npt + i] = (half)row[tiisg * npt + i];
            dv[tiisg * npt + i] = (half)vs[tiisg * npt + i];
        }
        return;
    }
    if (slot < H + Hkv + Hi) {
        const uint h = slot - H - Hkv;
        const uint npt = Di / 32;
        device const float *src = iq + ((uint64_t)tok * Hi + h) * Di;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)Di + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_iq[tiisg * npt + i];
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            core_rope_neox_mrope(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float *dq = iq_out + ((uint64_t)tok * Hi + h) * Di;
        for (uint i = 0; i < npt; i++) dq[tiisg * npt + i] = row[tiisg * npt + i];
        return;
    }
    {
        const uint npt = Di / 32;
        device const float *src = ik + (uint64_t)tok * Di;
        device float *dst = ik_cache + (uint64_t)pos * Di;
        for (uint i = 0; i < npt; i++) dst[tiisg * npt + i] = src[tiisg * npt + i];
    }
}

kernel void kernel_core_attn_prep(
        constant ds4_metal_args_core_attn_prep & args,
        device const float *qg,
        device const float *kproj,
        device const float *vproj,
        device const float *iq,
        device const float *ik,
        device const float *g_q,
        device const float *g_k,
        device const float *g_iq,
        device float       *q_out,
        device float       *gate_out,
        device half        *k_cache,
        device half        *v_cache,
        device float       *iq_out,
        device float       *ik_cache,
        device const uint4 *pos3,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {

    const uint slot = tgpig.x;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    const uint pos = args.pos0 + tok;
    threadgroup float row[576];
    core_attn_prep_slot(args, slot, tok, pos, pos3[pos], qg, kproj, vproj, iq, ik, g_q, g_k, g_iq,
                        q_out, gate_out, k_cache, v_cache, iq_out, ik_cache, row, tiisg);
}

struct ds4_metal_args_core_indexer_block_scores {
    uint32_t n_tokens;
    uint32_t n_blocks;
    uint32_t n_idx_head;
    uint32_t idx_dim;
    uint32_t pos0;
    uint32_t ratio;
    uint32_t pad0;
    uint32_t pad1;
};

kernel void kernel_core_indexer_block_scores(
        constant ds4_metal_args_core_indexer_block_scores & args,
        device const float *iq,
        device const half  *block_key,
        device float       *score,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint b = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (b >= args.n_blocks || tok >= args.n_tokens) return;
    const uint Di = args.idx_dim;
    const uint visible = (args.pos0 + tok + 1) / args.ratio;
    if (b >= visible) {
        score[(uint64_t)tok * args.n_blocks + b] = -3.0e38f;
        return;
    }
    device const half *key = block_key + (uint64_t)b * Di;
    device const float *q = iq + (uint64_t)tok * args.n_idx_head * Di;
    float sum = 0.0f;
    for (uint h = 0; h < args.n_idx_head; h++) {
        float dot = 0.0f;
        for (uint d = 0; d < Di; d++) dot += q[h * Di + d] * (float)key[d];
        sum += max(dot, 0.0f);
    }
    score[(uint64_t)tok * args.n_blocks + b] = sum;
}

static inline void core_indexer_block_scores_vec_row(
        constant ds4_metal_args_core_indexer_block_scores &args, uint b, uint n_blocks, uint visible,
        device const float *q, device const half *block_key, device float *score, device uint *tile_max,
        threadgroup float *qs, ushort tid, ushort3 ntg, ushort tiisg) {
    const uint Di = args.idx_dim;
    const uint nq = args.n_idx_head * Di;
    for (uint i = tid; i < nq; i += ntg.x) qs[i] = q[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool live = b < n_blocks && b < visible;
    float sum = -3.0e38f;
    if (live) {
        device const half4 *key = (device const half4 *)(block_key + (uint64_t)b * Di);
        sum = 0.0f;
        for (uint h = 0; h < args.n_idx_head; h++) {
            const threadgroup float *qh = qs + h * Di;
            float dot = 0.0f;
            for (uint d = 0; d < Di; d += 4) {
                const half4 k = key[d >> 2];
                dot += qh[d] * (float)k.x;
                dot += qh[d + 1] * (float)k.y;
                dot += qh[d + 2] * (float)k.z;
                dot += qh[d + 3] * (float)k.w;
            }
            sum += max(dot, 0.0f);
        }
    }
    if (b < n_blocks) score[b] = sum;
    uint key = live ? as_type<uint>(max(sum, 0.0f)) : 0u;
    key = max(key, simd_shuffle_xor(key, 1));
    key = max(key, simd_shuffle_xor(key, 2));
    key = max(key, simd_shuffle_xor(key, 4));
    const uint n_tiles = (n_blocks + 7u) / 8u;
    if ((tiisg & 7u) == 0u && (b >> 3) < n_tiles) tile_max[b >> 3] = key;
}

kernel void kernel_core_indexer_block_scores_vec(
        constant ds4_metal_args_core_indexer_block_scores & args,
        device const float *iq,
        device const half  *block_key,
        device float       *score,
        device uint        *tile_max,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float qs[4 * 128];
    const uint tok = tgpig.y;
    const uint nq = args.n_idx_head * args.idx_dim;
    if (tok >= args.n_tokens || nq > 4u * 128u || (args.idx_dim & 3u) != 0u) return;
    const uint n_tiles = (args.n_blocks + 7u) / 8u;
    core_indexer_block_scores_vec_row(args, tgpig.x * ntg.x + tid, args.n_blocks,
                                      (args.pos0 + tok + 1) / args.ratio, iq + (uint64_t)tok * nq, block_key,
                                      score + (uint64_t)tok * args.n_blocks, tile_max + (uint64_t)tok * n_tiles,
                                      qs, tid, ntg, tiisg);
}

kernel void kernel_core_indexer_block_scores_mm(
        constant ds4_metal_args_core_indexer_block_scores & args,
        device const float *iq,
        device const half  *block_key,
        device float       *score,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint b0 = tgpig.x * 64, t0 = tgpig.y * 16;
    if (b0 >= args.n_blocks || t0 >= args.n_tokens) return;
    threadgroup uint4 buf[1040];
    threadgroup half *Bk = (threadgroup half *)buf;
    threadgroup half *Qt = Bk + 64 * 64;
    threadgroup float *C = (threadgroup float *)buf;
    const uint sb = (sgitg >> 1) * 32, sr = (sgitg & 1) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < 128; k0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 64 * 8; i += 128) {
            const uint blk = i >> 3, seg = i & 7, gb = b0 + blk;
            const uint4 v = gb < args.n_blocks ? ((device const uint4 *)(block_key + (uint64_t)gb * 128 + k0))[seg] : uint4(0u);
            ((threadgroup uint4 *)(Bk + blk * 64))[seg] = v;
        }
        for (uint i = tid; i < 64 * 64; i += 128) {
            const uint kx = i >> 6, r = i & 63, tok = t0 + (r >> 2), h = r & 3;
            Qt[kx * 66 + r] = tok < args.n_tokens ? (half)iq[(uint64_t)tok * 512 + h * 128 + k0 + kx] : (half)0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 a[4], b[4];
            for (uint i = 0; i < 4; i++) simdgroup_load(a[i], Bk + (sb + i * 8) * 64 + kk, 64, 0, false);
            for (uint j = 0; j < 4; j++) simdgroup_load(b[j], Qt + kk * 66 + sr + j * 8, 66, 0, false);
            for (uint i = 0; i < 4; i++) {
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], C + (sr + j * 8) * 64 + sb + i * 8, 64, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * 64; i += 128) {
        const uint lt = i >> 6, lb = i & 63, tok = t0 + lt, gb = b0 + lb;
        if (tok >= args.n_tokens || gb >= args.n_blocks) continue;
        const uint visible = (args.pos0 + tok + 1) / args.ratio;
        float sum = -3.0e38f;
        if (gb < visible) {
            sum = 0.0f;
            for (uint h = 0; h < 4; h++) sum += max(C[(lt * 4 + h) * 64 + lb], 0.0f);
        }
        score[(uint64_t)tok * args.n_blocks + gb] = sum;
    }
}

#ifdef DS4_METAL_HAS_TENSOR
kernel void kernel_core_indexer_block_scores_nax(
        constant ds4_metal_args_core_indexer_block_scores & args,
        device const float *iq,
        device const half  *block_key,
        device float       *score,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint b0 = tgpig.x * 128u, t0 = tgpig.y * 64u;
    if (b0 >= args.n_blocks || t0 >= args.n_tokens) return;
    const uint nt = min(64u, args.n_tokens - t0);
    const uint nb = min(128u, args.n_blocks - b0);
    const uint max_vis = (args.pos0 + t0 + nt) / args.ratio;
    if (b0 >= max_vis) {
        for (uint idx = (uint)tid; idx < nt * nb; idx += 128u) {
            const uint dt = idx / nb, db = idx % nb;
            score[(uint64_t)(t0 + dt) * args.n_blocks + (b0 + db)] = -3.0e38f;
        }
        return;
    }
    threadgroup half Q_tg[64u * 128u];
    auto Q_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Q_tg, dextents<int32_t, 2>(128, 64));
    auto K_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(block_key + (uint64_t)b0 * 128u), dextents<int32_t, 2>(128, (int32_t)nb));
    constexpr auto d_mul = matmul2d_descriptor(64, 128, 128, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
    matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    auto sT = op_mul.get_destination_cooperative_tensor<decltype(Q_ten), decltype(K_ten), float>();
    auto dT = op_mul.get_destination_cooperative_tensor<decltype(Q_ten), decltype(K_ten), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
        if (sT.is_valid_element(i)) sT[i] = 0.0f;
    }
    for (uint h = 0u; h < 4u; h++) {
        for (uint idx = (uint)tid; idx < 64u * 32u; idx += 128u) {
            const uint dt = idx >> 5u, d4 = (idx & 31u) * 4u;
            const half4 qv = dt < nt
                ? half4(*(device const float4 *)(iq + (uint64_t)(t0 + dt) * 512u + h * 128u + d4))
                : half4(0.0h);
            *(threadgroup half4 *)(Q_tg + dt * 128u + d4) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_mul.run(Q_ten, K_ten, dT);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < dT.get_capacity(); ++i) {
            if (dT.is_valid_element(i)) sT[i] += max(dT[i], 0.0f);
        }
        if (h < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
        if (sT.is_valid_element(i)) {
            auto idx = sT.get_multidimensional_index(i);
            const uint dt = (uint)idx[1], db = (uint)idx[0];
            const uint vis = (args.pos0 + t0 + dt + 1u) / args.ratio;
            sT[i] = (b0 + db) < vis ? sT[i] : -3.0e38f;
        }
    }
    if (nt == 64u && nb == 128u) {
        auto S_ten = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            score + (uint64_t)t0 * args.n_blocks + b0, dextents<int32_t, 2>(128, 64),
            array<int, 2>({1, (int)args.n_blocks}));
        sT.store(S_ten);
    } else {
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto idx = sT.get_multidimensional_index(i);
                const uint dt = (uint)idx[1], db = (uint)idx[0];
                if (dt < nt && db < nb) score[(uint64_t)(t0 + dt) * args.n_blocks + (b0 + db)] = sT[i];
            }
        }
    }
}
#endif

struct ds4_metal_args_core_indexer_topk_radix {
    uint32_t n_tokens;
    uint32_t n_blocks;
    uint32_t top_k;
    uint32_t pad0;
};

kernel void kernel_core_indexer_topk_radix(
        constant ds4_metal_args_core_indexer_topk_radix & args,
        device const float *score,
        device int32_t     *sel,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint nth = ntg.x;
    device const float *row = score + (uint64_t)tok * args.n_blocks;
    device int32_t *out = sel + (uint64_t)tok * args.top_k;
    const uint n = args.n_blocks;
    threadgroup atomic_uint hist[256];
    threadgroup uint scan[32];
    threadgroup uint found[2];
    uint prefix = 0, need = args.top_k;
    for (uint pass = 0; pass < 4; pass++) {
        const uint shift = 24 - 8 * pass;
        const uint mask_hi = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (uint i = tid; i < 256; i += nth) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < n; b += 16u * nth) {
            float v[16];
            for (uint u = 0; u < 16; u++) { const uint i = b + u * nth; v[u] = i < n ? row[i] : -1.0f; }
            for (uint u = 0; u < 16; u++) {
                if (b + u * nth >= n) break;
                const uint key = as_type<uint>(max(v[u], 0.0f));
                if ((key & mask_hi) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = tid < 256 ? atomic_load_explicit(&hist[255 - tid], memory_order_relaxed) : 0u;
        const uint p = simd_prefix_inclusive_sum(c);
        if (tiisg == 31 && sgitg < 8) scan[sgitg] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint above = p - c;
            for (uint g = 0; g < sgitg; g++) above += scan[g];
            if (above < need && above + c >= need) {
                found[0] = prefix | ((255u - tid) << shift);
                found[1] = need - above;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = found[0]; need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint chunk = (n + nth - 1) / nth;
    const uint b0 = min((uint)tid * chunk, n), b1 = min(b0 + chunk, n);
    uint n_gt = 0, n_eq = 0;
    for (uint b = b0; b < b1; b += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = b + u < b1 ? row[b + u] : -1.0f;
        for (uint u = 0; u < 8 && b + u < b1; u++) {
            const uint key = as_type<uint>(max(v[u], 0.0f));
            n_gt += key > prefix; n_eq += key == prefix;
        }
    }
    uint r_gt, r_eq;
    for (uint which = 0; which < 2; which++) {
        const uint v = which == 0 ? n_gt : n_eq;
        const uint p = simd_prefix_exclusive_sum(v);
        if (tiisg == 31) scan[sgitg] = p + v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint nsg = (nth + 31) / 32;
            const uint sv = tiisg < nsg ? scan[tiisg] : 0u;
            const uint sp = simd_prefix_exclusive_sum(sv);
            if (tiisg < nsg) scan[tiisg] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (which == 0) r_gt = p + scan[sgitg]; else r_eq = p + scan[sgitg];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint eq_base = args.top_k - need;
    for (uint b = b0; b < b1; b += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = b + u < b1 ? row[b + u] : -1.0f;
        for (uint u = 0; u < 8 && b + u < b1; u++) {
            const uint key = as_type<uint>(max(v[u], 0.0f));
            if (key > prefix) out[r_gt++] = (int32_t)(b + u);
            else if (key == prefix) { if (r_eq < need) out[eq_base + r_eq] = (int32_t)(b + u); r_eq++; }
        }
    }
}

#define CORE_TOPK_RADIX_PRE_TILES 512
#define CORE_TOPK_RADIX_PRE_MAX_TILES 8192

static inline uint core_indexer_topk_radix_pre_block(threadgroup const ushort *tiles, uint e) {
    return (uint)tiles[e >> 3] * 8u + (e & 7u);
}

template <int MODE>
static inline void core_indexer_topk_radix_pass(device const uint *tm, threadgroup const uint *keys,
                                   threadgroup const ushort *tiles, device const float *row,
                                   uint n_blocks, uint n, uint k, uint nth, ushort tid, ushort sgitg, ushort tiisg,
                                   threadgroup atomic_uint *hist, threadgroup uint *scan, threadgroup uint *found,
                                   thread uint &prefix_out, thread uint &need_out) {
    uint prefix = 0, need = k;
    for (uint pass = 0; pass < 4; pass++) {
        const uint shift = 24 - 8 * pass;
        const uint mask_hi = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (uint i = tid; i < 256; i += nth) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < n; e += nth) {
            uint key;
            if (MODE == 0) key = tm[e];
            else if (MODE == 1) { if (core_indexer_topk_radix_pre_block(tiles, e) >= n_blocks) continue; key = keys[e]; }
            else key = as_type<uint>(max(row[e], 0.0f));
            if ((key & mask_hi) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = tid < 256 ? atomic_load_explicit(&hist[255 - tid], memory_order_relaxed) : 0u;
        const uint p = simd_prefix_inclusive_sum(c);
        if (tiisg == 31 && sgitg < 8) scan[sgitg] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint above = p - c;
            for (uint g = 0; g < sgitg; g++) above += scan[g];
            if (above < need && above + c >= need) {
                found[0] = prefix | ((255u - tid) << shift);
                found[1] = need - above;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = found[0]; need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    prefix_out = prefix;
    need_out = need;
}

static inline void core_indexer_topk_radix_pre_row(
        uint n, uint top_k, device const float *row, device const uint *tm, device int32_t *out,
        uint nth, ushort tid, ushort sgitg, ushort tiisg,
        threadgroup atomic_uint *hist, threadgroup uint *scan, threadgroup uint *found,
        threadgroup uint *keys, threadgroup ushort *tiles, threadgroup uint &total_surv) {
    const uint n_tiles = (n + 7u) / 8u;
    uint tau = 0, tau_need = 0;
    bool compact = n_tiles <= CORE_TOPK_RADIX_PRE_MAX_TILES;
    if (compact && n_tiles > top_k) {
        core_indexer_topk_radix_pass<0>(tm, keys, tiles, row, n, n_tiles, top_k, nth, tid, sgitg, tiisg,
                                        hist, scan, found, tau, tau_need);
    }
    uint n_surv = 0;
    const uint tchunk = (n_tiles + nth - 1) / nth;
    const uint t0 = min((uint)tid * tchunk, n_tiles), t1 = min(t0 + tchunk, n_tiles);
    if (compact) {
        for (uint t = t0; t < t1; t++) n_surv += tm[t] >= tau;
    }
    uint rank = simd_prefix_exclusive_sum(n_surv);
    if (tiisg == 31) scan[sgitg] = rank + n_surv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        const uint nsg = (nth + 31) / 32;
        const uint sv = tiisg < nsg ? scan[tiisg] : 0u;
        const uint sp = simd_prefix_exclusive_sum(sv);
        if (tiisg < nsg) scan[tiisg] = sp;
        if (tiisg == nsg - 1) total_surv = sp + sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rank += scan[sgitg];
    compact = compact && total_surv <= CORE_TOPK_RADIX_PRE_TILES;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (compact) {
        for (uint t = t0; t < t1; t++) {
            if (tm[t] < tau) continue;
            tiles[rank] = (ushort)t;
            for (uint j = 0; j < 8; j++) {
                const uint b = t * 8u + j;
                keys[rank * 8u + j] = b < n ? as_type<uint>(max(row[b], 0.0f)) : 0u;
            }
            rank++;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_c = compact ? total_surv * 8u : n;

    uint prefix, need;
    if (compact) {
        core_indexer_topk_radix_pass<1>(tm, keys, tiles, row, n, n_c, top_k, nth, tid, sgitg, tiisg,
                                        hist, scan, found, prefix, need);
    } else {
        core_indexer_topk_radix_pass<2>(tm, keys, tiles, row, n, n, top_k, nth, tid, sgitg, tiisg,
                                        hist, scan, found, prefix, need);
    }

    const uint chunk = (n_c + nth - 1) / nth;
    const uint e0 = min((uint)tid * chunk, n_c), e1 = min(e0 + chunk, n_c);
    uint n_gt = 0, n_eq = 0;
    for (uint e = e0; e < e1; e++) {
        const uint b = compact ? core_indexer_topk_radix_pre_block(tiles, e) : e;
        if (b >= n) continue;
        const uint key = compact ? keys[e] : as_type<uint>(max(row[e], 0.0f));
        n_gt += key > prefix; n_eq += key == prefix;
    }
    uint r_gt, r_eq;
    for (uint which = 0; which < 2; which++) {
        const uint v = which == 0 ? n_gt : n_eq;
        const uint p = simd_prefix_exclusive_sum(v);
        if (tiisg == 31) scan[sgitg] = p + v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint nsg = (nth + 31) / 32;
            const uint sv = tiisg < nsg ? scan[tiisg] : 0u;
            const uint sp = simd_prefix_exclusive_sum(sv);
            if (tiisg < nsg) scan[tiisg] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (which == 0) r_gt = p + scan[sgitg]; else r_eq = p + scan[sgitg];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint eq_base = top_k - need;
    for (uint e = e0; e < e1; e++) {
        const uint b = compact ? core_indexer_topk_radix_pre_block(tiles, e) : e;
        if (b >= n) continue;
        const uint key = compact ? keys[e] : as_type<uint>(max(row[e], 0.0f));
        if (key > prefix) out[r_gt++] = (int32_t)b;
        else if (key == prefix) { if (r_eq < need) out[eq_base + r_eq] = (int32_t)b; r_eq++; }
    }
}

kernel void kernel_core_indexer_topk_radix_pre(
        constant ds4_metal_args_core_indexer_topk_radix & args,
        device const float *score,
        device const uint  *tile_max,
        device int32_t     *sel,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint n = args.n_blocks;
    const uint n_tiles = (n + 7u) / 8u;
    threadgroup atomic_uint hist[256];
    threadgroup uint scan[32];
    threadgroup uint found[2];
    threadgroup uint keys[CORE_TOPK_RADIX_PRE_TILES * 8];
    threadgroup ushort tiles[CORE_TOPK_RADIX_PRE_TILES];
    threadgroup uint total_surv;
    core_indexer_topk_radix_pre_row(n, args.top_k, score + (uint64_t)tok * n, tile_max + (uint64_t)tok * n_tiles,
                                    sel + (uint64_t)tok * args.top_k, ntg.x, tid, sgitg, tiisg,
                                    hist, scan, found, keys, tiles, total_surv);
}

struct ds4_metal_args_core_expand_block_selection {
    uint32_t n_tokens;
    uint32_t n_sel_blocks;
    uint32_t ratio;
    uint32_t pos0;
    uint32_t sel_stride;
    uint32_t tail_at;
    uint32_t fill_to;
    uint32_t no_count;
};

static inline void core_expand_block_selection_row(
        constant ds4_metal_args_core_expand_block_selection &args, uint pos,
        device const int32_t *blk, device int32_t *dst, device uint32_t *n_sel, ushort tid, ushort3 ntg) {
    const uint ratio = args.ratio;
    const uint n_blk_rows = args.n_sel_blocks * ratio;
    const uint tail_at = args.tail_at ? args.tail_at : n_blk_rows;
    const uint tail_start = ((pos + 1) / ratio) * ratio;
    const uint row_end = tail_at + (pos + 1 - tail_start);
    for (uint i = tid; i < n_blk_rows; i += ntg.x) {
        dst[i] = blk[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    for (uint i = n_blk_rows + tid; i < tail_at; i += ntg.x) dst[i] = -1;
    for (uint t = tail_start + tid; t <= pos; t += ntg.x) {
        dst[tail_at + (t - tail_start)] = (int32_t)t;
    }
    for (uint i = row_end + tid; i < args.fill_to; i += ntg.x) dst[i] = -1;
    if (tid == 0 && !args.no_count) *n_sel = row_end;
}

kernel void kernel_core_expand_block_selection(
        constant ds4_metal_args_core_expand_block_selection & args,
        device const int32_t *sel_blocks,
        device int32_t       *sel_tokens,
        device uint32_t      *n_sel,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    core_expand_block_selection_row(args, args.pos0 + tok,
                                    sel_blocks + (uint64_t)tok * args.n_sel_blocks,
                                    sel_tokens + (uint64_t)tok * args.sel_stride, n_sel + tok, tid, ntg);
}

#define DS4_METAL_GGUF_Q8_0 8u

struct ds4_metal_args_core_head_rowdot {
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_dim;
    uint32_t row_bytes;
    uint32_t weight_type;
    uint32_t q_row_floats;
    uint32_t out_row_floats;
};

static inline float core_q8_0_dot_row_dev_f32(
        device const char *row,
        device const float *x,
        uint n_cols) {
    float acc = 0.0f;
    const uint n_blocks = (n_cols + 31u) >> 5;
    for (uint block = 0; block < n_blocks; block++) {
        device const char *block_base = row + (uint64_t)block * 34u;
        const float d = (float)(*((device const half *)block_base));
        device const int8_t *qs = (device const int8_t *)(block_base + 2u);
        const uint base = block << 5;
        const uint count = min(32u, n_cols - base);
        for (uint qi = 0; qi < count; qi++) {
            acc += d * (float)qs[qi] * x[base + qi];
        }
    }
    return acc;
}

static inline float core_quant_dot_row_dev_f32(
        uint weight_type,
        device const char *row,
        device const float *x,
        uint n_cols) {
    if (weight_type == DS4_METAL_GGUF_Q8_0) return core_q8_0_dot_row_dev_f32(row, x, n_cols);
    float acc = 0.0f;
    for (uint col = 0; col < n_cols; col++) {
        acc += core_quant_weight_at(weight_type, row, col) * x[col];
    }
    return acc;
}

template <typename T>
static inline float core_dense_dot_row_dev_f32(
        device const T *w,
        device const float *x,
        uint n_cols) {
    float acc = 0.0f;
    for (uint col = 0; col < n_cols; col++) {
        acc += (float)w[col] * x[col];
    }
    return acc;
}

enum {
    DS4_METAL_GGUF_F32 = 0,
    DS4_METAL_GGUF_F16 = 1,
    DS4_METAL_GGUF_Q5_K = 13,
    DS4_METAL_GGUF_Q6_K = 14,
    DS4_METAL_GGUF_BF16 = 30,
};

static inline float core_head_dot_row_dev_f32(
        uint weight_type,
        device const char *row,
        device const float *x,
        uint n_cols) {
    switch (weight_type) {
        case DS4_METAL_GGUF_F32: return core_dense_dot_row_dev_f32((device const float *)row, x, n_cols);
        case DS4_METAL_GGUF_F16: return core_dense_dot_row_dev_f32((device const half *)row, x, n_cols);
        case DS4_METAL_GGUF_BF16: return core_dense_dot_row_dev_f32((device const ds4_bf16w *)row, x, n_cols);
        case DS4_METAL_GGUF_Q5_K: {
            float acc = 0.0f;
            for (uint col = 0; col < n_cols; col++) {
                acc += ds4_core_q5_K_value((device const block_q5_K *)row, col) * x[col];
            }
            return acc;
        }
        case DS4_METAL_GGUF_Q6_K: {
            float acc = 0.0f;
            for (uint col = 0; col < n_cols; col++) {
                acc += ds4_core_q6_K_value((device const block_q6_K *)row, col) * x[col];
            }
            return acc;
        }
        default: return core_quant_dot_row_dev_f32(weight_type, row, x, n_cols);
    }
}

template <bool TYPED = false>
static inline void core_head_rowdot(
        constant ds4_metal_args_core_head_rowdot & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        uint head,
        uint tid,
        uint nth) {
    device const float *qh =
        (device const float *)(q + (uint64_t)head * args.qk_dim * sizeof(float));
    device float *out =
        (device float *)(qk_low + (uint64_t)head * args.kv_lora_dim * sizeof(float));

    for (uint j = tid; j < args.kv_lora_dim; j += nth) {
        device const char *row =
            weight + ((uint64_t)head * args.kv_lora_dim + j) * args.row_bytes;
        out[j] = TYPED ? core_head_dot_row_dev_f32(args.weight_type, row, qh, args.qk_nope)
                       : core_quant_dot_row_dev_f32(args.weight_type, row, qh, args.qk_nope);
    }
}

kernel void kernel_core_head_rowdot_rows(
        constant ds4_metal_args_core_head_rowdot & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint row = tgpig.x;
    const uint head = tgpig.y;
    if (head >= args.n_head) return;
    core_head_rowdot<true>(args, weight,
                           q + (uint64_t)row * args.q_row_floats * sizeof(float),
                           qk_low + (uint64_t)row * args.out_row_floats * sizeof(float),
                           head, tid, ntg_u.x);
}

static inline void core_head_rowdot_sg_q8_0_at(
        constant ds4_metal_args_core_head_rowdot & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        uint head,
        uint group,
        uint row,
        uint sgs,
        ushort lane,
        ushort sg,
        device const float *gate = nullptr) {
    const uint j0 = (group * sgs + sg) * 2u;
    if (head >= args.n_head || j0 >= args.kv_lora_dim) return;
    device const float *qh = (device const float *)(q +
        ((uint64_t)row * args.q_row_floats + (uint64_t)head * args.qk_dim) * sizeof(float));
    device float *out = (device float *)(qk_low +
        ((uint64_t)row * args.out_row_floats + (uint64_t)head * args.kv_lora_dim) * sizeof(float));
    device const float *gh = gate == nullptr ? nullptr :
        gate + (uint64_t)row * args.out_row_floats + (uint64_t)head * args.kv_lora_dim;
    const uint blocks = args.qk_nope / 32u, ix = lane / 8u, il = lane % 8u;
    for (uint r = 0; r < 2u && j0 + r < args.kv_lora_dim; r++) {
        device const char *w = weight + ((uint64_t)head * args.kv_lora_dim + j0 + r) * args.row_bytes;
        float acc = 0.0f;
        for (uint b = ix; b < blocks; b += 4u) {
            device const char *blk = w + (uint64_t)b * 34u;
            const float d = (float)(*((device const half *)blk));
            const float4 qv = float4(char4(*((device const packed_char4 *)(blk + 2u + il * 4u))));
            const float4 xv = float4(*((device const packed_float4 *)(qh + b * 32u + il * 4u)));
            acc += d * dot(qv, xv);
        }
        const float sum = simd_sum(acc);
        if (lane == 0) {
            if (gh == nullptr) {
                out[j0 + r] = sum;
            } else {
                float h = sum;
                h *= 1.0f / (1.0f + exp(-gh[j0 + r]));
                out[j0 + r] = h;
            }
        }
    }
}

template <uint R>
static inline void core_head_rowdot_sg_q8_0_rows_at(
        constant ds4_metal_args_core_head_rowdot & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        uint head,
        uint group,
        uint row0,
        uint sgs,
        ushort lane,
        ushort sg,
        device const float *gate = nullptr) {
    const uint j0 = (group * sgs + sg) * 2u;
    if (head >= args.n_head || j0 >= args.kv_lora_dim) return;
    const uint64_t q_head = (uint64_t)head * args.qk_dim;
    const uint64_t out_head = (uint64_t)head * args.kv_lora_dim;
    device const float *q_base = (device const float *)q + (uint64_t)row0 * args.q_row_floats + q_head;
    device float *out_base = (device float *)qk_low + (uint64_t)row0 * args.out_row_floats + out_head;
    device const float *g_base = gate == nullptr ? nullptr :
        gate + (uint64_t)row0 * args.out_row_floats + out_head;
    const uint blocks = args.qk_nope / 32u, ix = lane / 8u, il = lane % 8u;
    for (uint r = 0; r < 2u && j0 + r < args.kv_lora_dim; r++) {
        device const char *w = weight + ((uint64_t)head * args.kv_lora_dim + j0 + r) * args.row_bytes;
        float acc[R];
        for (uint t = 0; t < R; t++) acc[t] = 0.0f;
        for (uint b = ix; b < blocks; b += 4u) {
            device const char *blk = w + (uint64_t)b * 34u;
            const float d = (float)(*((device const half *)blk));
            const float4 qv = float4(char4(*((device const packed_char4 *)(blk + 2u + il * 4u))));
            const uint64_t xoff = (uint64_t)b * 32u + il * 4u;
            for (uint t = 0; t < R; t++) {
                const float4 xv = float4(*((device const packed_float4 *)(
                    q_base + (uint64_t)t * args.q_row_floats + xoff)));
                acc[t] += d * dot(qv, xv);
            }
        }
        for (uint t = 0; t < R; t++) {
            const float sum = simd_sum(acc[t]);
            if (lane == 0) {
                const uint64_t ooff = (uint64_t)t * args.out_row_floats + j0 + r;
                if (g_base == nullptr) {
                    out_base[ooff] = sum;
                } else {
                    float h = sum;
                    h *= 1.0f / (1.0f + exp(-g_base[ooff]));
                    out_base[ooff] = h;
                }
            }
        }
    }
}

kernel void kernel_core_head_rowdot_sg_q8_0(
        constant ds4_metal_args_core_head_rowdot & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    core_head_rowdot_sg_q8_0_at(args, weight, q, qk_low, tgpig.x, tgpig.y, tgpig.z, ntg_u.y, lane, sg);
}

template <uint R>
kernel void kernel_core_head_rowdot_sg_q8_0_rows_impl(
        constant ds4_metal_args_core_head_rowdot & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    core_head_rowdot_sg_q8_0_rows_at<R>(args, weight, q, qk_low, tgpig.x, tgpig.y, tgpig.z * R, ntg_u.y, lane, sg);
}

typedef decltype(kernel_core_head_rowdot_sg_q8_0_rows_impl<2u>) kernel_core_head_rowdot_sg_q8_0_rows_t;
template [[host_name("kernel_core_head_rowdot_sg_q8_0_t2")]] kernel kernel_core_head_rowdot_sg_q8_0_rows_t kernel_core_head_rowdot_sg_q8_0_rows_impl<2u>;
template [[host_name("kernel_core_head_rowdot_sg_q8_0_t3")]] kernel kernel_core_head_rowdot_sg_q8_0_rows_t kernel_core_head_rowdot_sg_q8_0_rows_impl<3u>;
template [[host_name("kernel_core_head_rowdot_sg_q8_0_t4")]] kernel kernel_core_head_rowdot_sg_q8_0_rows_t kernel_core_head_rowdot_sg_q8_0_rows_impl<4u>;
template [[host_name("kernel_core_head_rowdot_sg_q8_0_t5")]] kernel kernel_core_head_rowdot_sg_q8_0_rows_t kernel_core_head_rowdot_sg_q8_0_rows_impl<5u>;
template [[host_name("kernel_core_head_rowdot_sg_q8_0_t6")]] kernel kernel_core_head_rowdot_sg_q8_0_rows_t kernel_core_head_rowdot_sg_q8_0_rows_impl<6u>;
template [[host_name("kernel_core_head_rowdot_sg_q8_0_t7")]] kernel kernel_core_head_rowdot_sg_q8_0_rows_t kernel_core_head_rowdot_sg_q8_0_rows_impl<7u>;
template [[host_name("kernel_core_head_rowdot_sg_q8_0_t8")]] kernel kernel_core_head_rowdot_sg_q8_0_rows_t kernel_core_head_rowdot_sg_q8_0_rows_impl<8u>;
