struct ds4_metal_args_glm_kv_lora_rms_norm {
    uint32_t n_tokens;
    uint32_t kv_raw_dim;
    uint32_t kv_lora_dim;
    float    eps;
};

struct ds4_metal_args_glm_k_b_project {
    uint32_t n_tokens;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t n_head;
    uint32_t row_bytes;
    uint32_t weight_type;
    uint32_t pad1;
    uint32_t pad2;
};

struct ds4_metal_args_glm_build_kv_cache {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t n_head;
    uint32_t kv_raw_dim;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t cache_f16;
    uint32_t pad0;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
};

struct ds4_metal_args_glm_store_compact_kv {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t kv_raw_dim;
    uint32_t kv_lora_dim;
    uint32_t qk_rope;
    uint32_t cache_f16;
    uint32_t pad1;
};

struct ds4_metal_args_glm_qkv_norm_store_compact_kv {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t q_n;
    uint32_t q_n4;
    uint32_t kv_raw_dim;
    uint32_t kv_lora_dim;
    uint32_t kv_lora_n4;
    uint32_t qk_rope;
    uint32_t cache_f16;
    float    eps;
    uint32_t pad0;
};

struct ds4_metal_args_glm53_indexer_pool_update {
    uint32_t pos0;
    uint32_t n_tokens;
    uint32_t cache_cap;
    uint32_t head_dim;
    uint32_t pool_size;
    uint32_t cache_f16;
    float    eps;
    uint32_t pad0;
};

struct ds4_metal_args_glm_fill_selected_range {
    uint32_t first;
    uint32_t n_selected;
};

struct ds4_metal_args_glm_qk_lowrank_batch {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_dim;
    uint32_t row_bytes;
    uint32_t weight_type;
    uint32_t head_base;
};

struct ds4_metal_args_glm_attention_indexed_decode {
    uint32_t n_selected;
    uint32_t cache_cap;
    uint32_t cache_f16;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t value_row_bytes;
    float    scale;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    uint32_t value_type;
    uint32_t row_selected_step;
    uint32_t q_row_floats;
    uint32_t low_row_floats;
    uint32_t heads_row_floats;
};

struct ds4_metal_args_glm_attention_indexed_decode_split {
    uint32_t n_selected;
    uint32_t cache_cap;
    uint32_t cache_f16;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t value_row_bytes;
    uint32_t block_rows;
    uint32_t n_blocks;
    float    scale;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    uint32_t value_type;
    uint32_t n_tokens;
    uint32_t sel_stride;
    uint32_t row_selected_step;
    uint32_t head_base;
};

struct ds4_metal_args_glm_attention_indexed_batch {
    uint32_t n_tokens;
    uint32_t n_selected;
    uint32_t cache_cap;
    uint32_t cache_f16;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t value_row_bytes;
    uint32_t value_type;
    uint32_t pos0;
    float    scale;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    uint32_t head_base;
};

kernel void kernel_glm_kv_lora_rms_norm(
        constant ds4_metal_args_glm_kv_lora_rms_norm & args,
        device const char *src,
        device const char *weight,
        device       char *dst,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]]) {
    const uint row = tgpig.x;
    if (row >= args.n_tokens) return;

    const uint tid = tid_u;
    const uint nth = ntg_u.x;
    device const float *x = (device const float *)(src + (uint64_t)row * args.kv_raw_dim * sizeof(float));
    device const float *w = (device const float *)weight;
    device float *out = (device float *)(dst + (uint64_t)row * args.kv_lora_dim * sizeof(float));

    float ss = 0.0f;
    for (uint i = tid; i < args.kv_lora_dim; i += nth) {
        const float v = x[i];
        ss += v * v;
    }
    scratch[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0; step >>= 1) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv = rsqrt(scratch[0] / (float)args.kv_lora_dim + args.eps);
    for (uint i = tid; i < args.kv_lora_dim; i += nth) {
        out[i] = x[i] * inv * w[i];
    }
}

kernel void kernel_glm_k_b_project_q8_0(
        constant ds4_metal_args_glm_k_b_project & args,
        device const char *weight,
        device const char *kv_norm,
        device       char *dst,
        threadgroup float *kv_scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint token = tgpig.x;
    const uint head = tgpig.y;
    if (token >= args.n_tokens || head >= args.n_head) return;

    const uint nth = (uint)ntg_u.x * (uint)ntg_u.y;
    device const float *kv =
        (device const float *)(kv_norm + (uint64_t)token * args.kv_lora_dim * sizeof(float));
    device float *out =
        (device float *)(dst +
            ((uint64_t)token * args.n_head + head) * args.qk_nope * sizeof(float));

    for (uint j = tid; j < args.kv_lora_dim; j += nth) {
        kv_scratch[j] = kv[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint block = (uint)sgitg;
    const uint q = (block << 5) + (uint)tiisg;
    if (q < args.qk_nope) {
        float acc = 0.0f;
        for (uint j = 0; j < args.kv_lora_dim; j++) {
            device const char *row =
                weight + ((uint64_t)head * args.kv_lora_dim + j) * args.row_bytes;
            acc += core_quant_weight_at(args.weight_type, row, q) * kv_scratch[j];
        }
        out[q] = acc;
    }
}

/* layer: own: GLM's compact latent KV cache format */
kernel void kernel_glm_store_compact_kv(
        constant ds4_metal_args_glm_store_compact_kv & args,
        device const char *kv_norm,
        device const char *kv_raw,
        device       char *kv_lora_cache,
        device       char *k_rope_cache,
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint token = tgpig.x;
    const uint part = tgpig.y;
    if (token >= args.n_tokens || part > 1u) return;

    const uint pos = args.pos0 + token;
    if (pos >= args.cache_cap) return;

    const uint nth = ntg_u.x;
    if (part == 0) {
        device const float *src =
            (device const float *)(kv_norm +
                (uint64_t)token * args.kv_lora_dim * sizeof(float));
        if (args.cache_f16 != 0u) {
            device half *dst =
                (device half *)(kv_lora_cache +
                    (uint64_t)pos * args.kv_lora_dim * sizeof(half));
            for (uint i = tid; i < args.kv_lora_dim; i += nth) {
                dst[i] = (half)src[i];
            }
        } else {
            device float *dst =
                (device float *)(kv_lora_cache +
                    (uint64_t)pos * args.kv_lora_dim * sizeof(float));
            for (uint i = tid; i < args.kv_lora_dim; i += nth) {
                dst[i] = src[i];
            }
        }
    } else {
        device const float *src =
            (device const float *)(kv_raw +
                ((uint64_t)token * args.kv_raw_dim + args.kv_lora_dim) * sizeof(float));
        if (args.cache_f16 != 0u) {
            device half *dst =
                (device half *)(k_rope_cache +
                    (uint64_t)pos * args.qk_rope * sizeof(half));
            for (uint i = tid; i < args.qk_rope; i += nth) {
                dst[i] = (half)src[i];
            }
        } else {
            device float *dst =
                (device float *)(k_rope_cache +
                    (uint64_t)pos * args.qk_rope * sizeof(float));
            for (uint i = tid; i < args.qk_rope; i += nth) {
                dst[i] = src[i];
            }
        }
    }
}

static __attribute__((noinline)) void glm_qkv_norm_store_compact_kv_token(
        constant ds4_metal_args_glm_qkv_norm_store_compact_kv & args,
        device const char *q_src,
        device const char *q_weight,
        device       char *q_dst,
        device const char *kv_raw,
        device const char *kv_weight,
        device       char *kv_lora_cache,
        device       char *k_rope_cache,
        threadgroup float *shmem_f32,
        uint tid,
        ushort sgitg,
        ushort tiisg,
        uint nth,
        uint token,
        uint part,
        uint pos) {
    if (part == 2u) {
        if (pos >= args.cache_cap) return;
        device const float *src =
            (device const float *)(kv_raw +
                ((uint64_t)token * args.kv_raw_dim + args.kv_lora_dim) * sizeof(float));
        if (args.cache_f16 != 0u) {
            device half *dst =
                (device half *)(k_rope_cache +
                    (uint64_t)pos * args.qk_rope * sizeof(half));
            for (uint i = tid; i < args.qk_rope; i += nth) {
                dst[i] = (half)src[i];
            }
        } else {
            device float *dst =
                (device float *)(k_rope_cache +
                    (uint64_t)pos * args.qk_rope * sizeof(float));
            for (uint i = tid; i < args.qk_rope; i += nth) {
                dst[i] = src[i];
            }
        }
        return;
    }

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const bool kv_task = part != 0u;
    const uint n = kv_task ? args.kv_lora_dim : args.q_n;
    const uint n4 = kv_task ? args.kv_lora_n4 : args.q_n4;
    device const float4 *x =
        kv_task
            ? (device const float4 *)(kv_raw +
                (uint64_t)token * args.kv_raw_dim * sizeof(float))
            : (device const float4 *)(q_src +
                (uint64_t)token * args.q_n * sizeof(float));
    device const float4 *w =
        kv_task ? (device const float4 *)kv_weight
                : (device const float4 *)q_weight;

    float sumf = 0.0f;
    for (uint i = tid; i < n4; i += nth) {
        const float4 v = x[i];
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

#ifdef DS4_METAL_NORM_RSQRT_DISABLE
    const float scale = 1.0f / sqrt(sumf / float(n) + args.eps);
#else
    const float scale = rsqrt(sumf / float(n) + args.eps);
#endif

    if (!kv_task) {
        device float4 *y =
            (device float4 *)(q_dst +
                (uint64_t)token * args.q_n * sizeof(float));
        for (uint i = tid; i < n4; i += nth) {
            y[i] = (x[i] * scale) * w[i];
        }
        return;
    }
    if (pos >= args.cache_cap) return;
    device const float *x1 =
        (device const float *)(kv_raw +
            (uint64_t)token * args.kv_raw_dim * sizeof(float));
    device const float *w1 = (device const float *)kv_weight;
    if (args.cache_f16 != 0u) {
        device half *dst =
            (device half *)(kv_lora_cache +
                (uint64_t)pos * args.kv_lora_dim * sizeof(half));
        for (uint i = tid; i < args.kv_lora_dim; i += nth) {
            dst[i] = (half)((x1[i] * scale) * w1[i]);
        }
    } else {
        device float *dst =
            (device float *)(kv_lora_cache +
                (uint64_t)pos * args.kv_lora_dim * sizeof(float));
        for (uint i = tid; i < args.kv_lora_dim; i += nth) {
            dst[i] = (x1[i] * scale) * w1[i];
        }
    }
}

/* layer: own: GLM's compact latent KV cache format */
kernel void kernel_glm_qkv_norm_store_compact_kv(
        constant ds4_metal_args_glm_qkv_norm_store_compact_kv & args,
        device const char *q_src,
        device const char *q_weight,
        device       char *q_dst,
        device const char *kv_raw,
        device const char *kv_weight,
        device       char *kv_lora_cache,
        device       char *k_rope_cache,
        threadgroup float *shmem_f32 [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint token = tgpig.x;
    const uint part = tgpig.y;
    if (token >= args.n_tokens || part > 2u) return;
    glm_qkv_norm_store_compact_kv_token(args, q_src, q_weight, q_dst, kv_raw, kv_weight, kv_lora_cache,
                                        k_rope_cache, shmem_f32, tid, sgitg, tiisg, ntg_u.x, token, part,
                                        args.pos0 + token);
}

/* layer: own: GLM's compact latent KV cache format, each row its own session's caches at its own position */
kernel void kernel_glm_qkv_norm_store_compact_kv_sessions(
        constant ds4_metal_args_glm_qkv_norm_store_compact_kv *rows,
        device const char *q_src,
        device const char *q_weight,
        device       char *q_dst,
        device const char *kv_raw,
        device const char *kv_weight,
        constant ulong    *kv_lora_rows,
        constant ulong    *k_rope_rows,
        threadgroup float *shmem_f32 [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint row = tgpig.x;
    const uint part = tgpig.y;
    if (part > 2u) return;
    constant ds4_metal_args_glm_qkv_norm_store_compact_kv &args = rows[row];
    glm_qkv_norm_store_compact_kv_token(args, q_src, q_weight, q_dst, kv_raw, kv_weight,
                                        core_row_bytes(kv_lora_rows, row), core_row_bytes(k_rope_rows, row),
                                        shmem_f32, tid, sgitg, tiisg, ntg_u.x, row, part, args.pos0);
}

static inline float glm53_pool_bf16_to_f32(ushort value) {
    return as_type<float>((uint)value << 16);
}

static __attribute__((noinline)) void glm53_indexer_pool_update_group(
        constant ds4_metal_args_glm53_indexer_pool_update &args,
        device const char   *raw_k,
        device const char   *gate,
        device const float  *norm_weight,
        device const float  *norm_bias,
        device const ushort *ape,
        device       char   *pool_cache,
        device       float  *tail_k,
        device       float  *tail_gate,
        threadgroup  float  *shared,
        uint tid,
        uint group) {
    if (args.head_dim == 0u || args.pool_size == 0u ||
        tid >= args.head_dim || args.n_tokens == 0u) return;

    const uint pool = args.pos0 / args.pool_size + group;
    const uint pool_start = pool * args.pool_size;
    const uint input_end = args.pos0 + args.n_tokens;
    if (pool_start >= input_end || pool_start + args.pool_size <= args.pos0) return;

    threadgroup float *rows = shared;
    threadgroup float *mean = rows + args.pool_size * args.head_dim;
    threadgroup float *inv = mean + args.pool_size;
    const bool complete = pool_start + args.pool_size <= input_end;

    for (uint r = 0; r < args.pool_size; r++) {
        const uint pos = pool_start + r;
        float k_value = 0.0f;
        float gate_value = 0.0f;
        if (pos >= args.pos0 && pos < input_end) {
            const uint src_row = pos - args.pos0;
            k_value = ((device const float *)raw_k)[
                (uint64_t)src_row * args.head_dim + tid];
            gate_value = ((device const float *)gate)[
                (uint64_t)src_row * args.head_dim + tid];
            if (!complete) {
                tail_k[(uint64_t)r * args.head_dim + tid] = k_value;
                tail_gate[(uint64_t)r * args.head_dim + tid] = gate_value;
            }
        } else {
            k_value = tail_k[(uint64_t)r * args.head_dim + tid];
            gate_value = tail_gate[(uint64_t)r * args.head_dim + tid];
        }
        rows[(uint64_t)r * args.head_dim + tid] = k_value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!complete || pool >= (args.cache_cap + args.pool_size - 1u) / args.pool_size) {
        return;
    }

    if (tid < args.pool_size) {
        const uint r = tid;
        float sum = 0.0f;
        for (uint d = 0; d < args.head_dim; d++) {
            sum += rows[(uint64_t)r * args.head_dim + d];
        }
        const float m = sum / (float)args.head_dim;
        float ss = 0.0f;
        for (uint d = 0; d < args.head_dim; d++) {
            const float delta = rows[(uint64_t)r * args.head_dim + d] - m;
            ss += delta * delta;
        }
        mean[r] = m;
        inv[r] = rsqrt(ss / (float)args.head_dim + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_logit = -INFINITY;
    float logits[4];
    for (uint r = 0; r < args.pool_size; r++) {
        const uint pos = pool_start + r;
        float gate_value;
        if (pos >= args.pos0) {
            const uint src_row = pos - args.pos0;
            gate_value = ((device const float *)gate)[
                (uint64_t)src_row * args.head_dim + tid];
        } else {
            gate_value = tail_gate[(uint64_t)r * args.head_dim + tid];
        }
        logits[r] = gate_value +
            glm53_pool_bf16_to_f32(ape[(uint64_t)r * args.head_dim + tid]);
        max_logit = max(max_logit, logits[r]);
    }

    float denom = 0.0f;
    for (uint r = 0; r < args.pool_size; r++) {
        logits[r] = exp(logits[r] - max_logit);
        denom += logits[r];
    }
    float pooled = 0.0f;
    for (uint r = 0; r < args.pool_size; r++) {
        const float normalized =
            (rows[(uint64_t)r * args.head_dim + tid] - mean[r]) * inv[r] *
            norm_weight[tid] + norm_bias[tid];
        pooled += (logits[r] / denom) * normalized;
    }

    const uint64_t dst_index = (uint64_t)pool * args.head_dim + tid;
    if (args.cache_f16 != 0u) {
        ((device half *)pool_cache)[dst_index] = (half)pooled;
    } else {
        ((device float *)pool_cache)[dst_index] = pooled;
    }
}

/* layer: own: GLM-5.3's pooled indexer keys, at its compressor's positions */
kernel void kernel_glm53_indexer_pool_update(
        constant ds4_metal_args_glm53_indexer_pool_update &args,
        device const char   *raw_k,
        device const char   *gate,
        device const float  *norm_weight,
        device const float  *norm_bias,
        device const ushort *ape,
        device       char   *pool_cache,
        device       float  *tail_k,
        device       float  *tail_gate,
        threadgroup  float  *shared [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    glm53_indexer_pool_update_group(args, raw_k, gate, norm_weight, norm_bias, ape, pool_cache, tail_k, tail_gate,
                                    shared, tid, tgpig.x);
}

/* layer: own: GLM-5.3's pooled indexer keys, each row its own session's pool cache and tail at its own position */
kernel void kernel_glm53_indexer_pool_update_sessions(
        constant ds4_metal_args_glm53_indexer_pool_update *pools,
        device const char   *raw_k,
        device const char   *gate,
        device const float  *norm_weight,
        device const float  *norm_bias,
        device const ushort *ape,
        constant ulong      *pool_rows,
        constant ulong      *tail_k_rows,
        constant ulong      *tail_gate_rows,
        threadgroup  float  *shared [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint row = tgpig.y;
    constant ds4_metal_args_glm53_indexer_pool_update &args = pools[row];
    const ulong at = (ulong)row * args.head_dim * sizeof(float);
    glm53_indexer_pool_update_group(args, raw_k + at, gate + at, norm_weight, norm_bias, ape,
                                    core_row_bytes(pool_rows, row), core_row_floats(tail_k_rows, row),
                                    core_row_floats(tail_gate_rows, row), shared, tid, tgpig.x);
}

/* layer: own: GLM's dense cache built from its compact latent cache */
kernel void kernel_glm_build_kv_cache(
        constant ds4_metal_args_glm_build_kv_cache & args,
        device const char *kv_raw,
        device const char *k_nope,
        device const char *value,
        device       char *key_cache,
        device       char *value_cache,
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint token = tgpig.x;
    const uint head = tgpig.y;
    if (token >= args.n_tokens || head >= args.n_head) return;

    const uint nth = ntg_u.x;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint pos = args.pos0 + token;
    device const float *raw =
        (device const float *)(kv_raw + (uint64_t)token * args.kv_raw_dim * sizeof(float));
    device const float *kn =
        (device const float *)(k_nope +
            ((uint64_t)token * args.n_head + head) * args.qk_nope * sizeof(float));
    device const float *val =
        (device const float *)(value +
            ((uint64_t)token * args.n_head + head) * args.value_dim * sizeof(float));
    const uint64_t kbase = ((uint64_t)pos * args.n_head + head) * qk_dim;
    const uint64_t vbase = ((uint64_t)pos * args.n_head + head) * args.value_dim;

    for (uint i = tid; i < args.qk_nope; i += nth) {
        core_cache_store_f32_or_f16(key_cache, kbase + i, args.cache_f16, kn[i]);
    }

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }
    const float theta_base = (float)pos;
    const float inv_ndims = args.qk_rope != 0u ?
        -1.0f / (float)args.qk_rope : 0.0f;
    for (uint r = tid * 2u; r < args.qk_rope; r += nth * 2u) {
#ifdef DS4_METAL_ROPE_EXP2_LOG2
        const float theta = theta_base * exp2(inv_ndims * (float)r * log2(args.freq_base));
#else
        const float theta = theta_base * pow(args.freq_base, inv_ndims * (float)r);
#endif
        float cos_theta;
        float sin_theta;
        rope_yarn(theta,
                      args.freq_scale,
                      corr_dims,
                      (int)r,
                      args.ext_factor,
                      args.attn_factor,
                      &cos_theta,
                      &sin_theta);
        const uint src0 = args.kv_lora_dim + r;
        const float x0 = raw[src0];
        const float x1 = raw[src0 + 1u];
        const uint dst0 = args.qk_nope + r;
        core_cache_store_f32_or_f16(key_cache,
                                    kbase + dst0,
                                    args.cache_f16,
                                    x0 * cos_theta - x1 * sin_theta);
        core_cache_store_f32_or_f16(key_cache,
                                    kbase + dst0 + 1u,
                                    args.cache_f16,
                                    x0 * sin_theta + x1 * cos_theta);
    }

    for (uint i = tid; i < args.value_dim; i += nth) {
        core_cache_store_f32_or_f16(value_cache, vbase + i, args.cache_f16, val[i]);
    }
}

/* layer: own: GLM's dense cache built from its compact latent cache */
kernel void kernel_glm_build_kv_cache_decode_group4(
        constant ds4_metal_args_glm_build_kv_cache & args,
        device const char *kv_raw,
        device const char *k_nope,
        device const char *value,
        device       char *key_cache,
        device       char *value_cache,
        uint tid [[thread_index_in_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint token = tgpig.x;
    const uint group_head0 = tgpig.y * 4u;
    if (token >= args.n_tokens || group_head0 >= args.n_head) return;

    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint pos = args.pos0 + token;
    const uint lane = tid & 63u;
    const uint slot = tid >> 6;
    device const float *raw =
        (device const float *)(kv_raw + (uint64_t)token * args.kv_raw_dim * sizeof(float));

    const uint head = group_head0 + slot;
    if (slot < 4u && head < args.n_head) {
        device const float *kn =
            (device const float *)(k_nope +
                ((uint64_t)token * args.n_head + head) * args.qk_nope * sizeof(float));
        device const float *val =
            (device const float *)(value +
                ((uint64_t)token * args.n_head + head) * args.value_dim * sizeof(float));
        const uint64_t kbase = ((uint64_t)pos * args.n_head + head) * qk_dim;
        const uint64_t vbase = ((uint64_t)pos * args.n_head + head) * args.value_dim;

        for (uint i = lane; i < args.qk_nope; i += 64u) {
            core_cache_store_f32_or_f16(key_cache, kbase + i, args.cache_f16, kn[i]);
        }
        for (uint i = lane; i < args.value_dim; i += 64u) {
            core_cache_store_f32_or_f16(value_cache, vbase + i, args.cache_f16, val[i]);
        }
    }

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }
    const float theta_base = (float)pos;
    const float inv_ndims = args.qk_rope != 0u ?
        -1.0f / (float)args.qk_rope : 0.0f;
    for (uint r = tid * 2u; r < args.qk_rope; r += 512u) {
#ifdef DS4_METAL_ROPE_EXP2_LOG2
        const float theta = theta_base * exp2(inv_ndims * (float)r * log2(args.freq_base));
#else
        const float theta = theta_base * pow(args.freq_base, inv_ndims * (float)r);
#endif
        float cos_theta;
        float sin_theta;
        rope_yarn(theta,
                      args.freq_scale,
                      corr_dims,
                      (int)r,
                      args.ext_factor,
                      args.attn_factor,
                      &cos_theta,
                      &sin_theta);
        const uint src0 = args.kv_lora_dim + r;
        const float x0 = raw[src0];
        const float x1 = raw[src0 + 1u];
        const uint dst0 = args.qk_nope + r;
        const float y0 = x0 * cos_theta - x1 * sin_theta;
        const float y1 = x0 * sin_theta + x1 * cos_theta;
        for (uint h = group_head0; h < min(group_head0 + 4u, args.n_head); h++) {
            const uint64_t kbase = ((uint64_t)pos * args.n_head + h) * qk_dim;
            core_cache_store_f32_or_f16(key_cache, kbase + dst0, args.cache_f16, y0);
            core_cache_store_f32_or_f16(key_cache, kbase + dst0 + 1u, args.cache_f16, y1);
        }
    }
}

/* layer: own: GLM's dense cache built from its compact latent cache */
kernel void kernel_glm_build_kv_cache_flash(
        constant ds4_metal_args_glm_build_kv_cache & args,
        device const char *kv_raw,
        device const char *k_nope,
        device const char *value,
        device       char *key_cache,
        device       char *value_cache,
        device       char *key_f16,
        device       char *value_f16,
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint token = tgpig.x;
    const uint head = tgpig.y;
    if (token >= args.n_tokens || head >= args.n_head) return;

    const uint nth = ntg_u.x;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint pos = args.pos0 + token;
    device const float *raw =
        (device const float *)(kv_raw + (uint64_t)token * args.kv_raw_dim * sizeof(float));
    device const float *kn =
        (device const float *)(k_nope +
            ((uint64_t)token * args.n_head + head) * args.qk_nope * sizeof(float));
    device const float *val =
        (device const float *)(value +
            ((uint64_t)token * args.n_head + head) * args.value_dim * sizeof(float));
    const uint64_t kbase = ((uint64_t)pos * args.n_head + head) * qk_dim;
    const uint64_t vbase = ((uint64_t)pos * args.n_head + head) * args.value_dim;
    device half *kdst_f16 =
        (device half *)(key_f16 +
            ((uint64_t)head * args.n_tokens + token) * qk_dim * sizeof(half));
    device half *vdst_f16 =
        (device half *)(value_f16 +
            ((uint64_t)head * args.n_tokens + token) * args.value_dim * sizeof(half));

    for (uint i = tid; i < args.qk_nope; i += nth) {
        const float x = kn[i];
        core_cache_store_f32_or_f16(key_cache, kbase + i, args.cache_f16, x);
        kdst_f16[i] = (half)x;
    }

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }
    const float theta_base = (float)pos;
    const float inv_ndims = args.qk_rope != 0u ?
        -1.0f / (float)args.qk_rope : 0.0f;
    for (uint r = tid * 2u; r < args.qk_rope; r += nth * 2u) {
#ifdef DS4_METAL_ROPE_EXP2_LOG2
        const float theta = theta_base * exp2(inv_ndims * (float)r * log2(args.freq_base));
#else
        const float theta = theta_base * pow(args.freq_base, inv_ndims * (float)r);
#endif
        float cos_theta;
        float sin_theta;
        rope_yarn(theta,
                      args.freq_scale,
                      corr_dims,
                      (int)r,
                      args.ext_factor,
                      args.attn_factor,
                      &cos_theta,
                      &sin_theta);
        const uint src0 = args.kv_lora_dim + r;
        const float x0 = raw[src0];
        const float x1 = raw[src0 + 1u];
        const uint dst0 = args.qk_nope + r;
        const float y0 = x0 * cos_theta - x1 * sin_theta;
        const float y1 = x0 * sin_theta + x1 * cos_theta;
        core_cache_store_f32_or_f16(key_cache, kbase + dst0, args.cache_f16, y0);
        core_cache_store_f32_or_f16(key_cache, kbase + dst0 + 1u, args.cache_f16, y1);
        kdst_f16[dst0] = (half)y0;
        kdst_f16[dst0 + 1u] = (half)y1;
    }

    for (uint i = tid; i < args.value_dim; i += nth) {
        const float x = val[i];
        core_cache_store_f32_or_f16(value_cache, vbase + i, args.cache_f16, x);
        vdst_f16[i] = (half)x;
    }
}

static inline void glm_fill_selected_range_at(
        constant ds4_metal_args_glm_fill_selected_range & args,
        device uint32_t *selected,
        uint gid) {
    if (gid < args.n_selected) selected[gid] = args.first + gid;
}

/* layer: own: GLM's selected latent rows when attention reads every visible row */
kernel void kernel_glm_fill_selected_range(
        constant ds4_metal_args_glm_fill_selected_range & args,
        device uint32_t *selected,
        uint gid [[thread_position_in_grid]]) {
    glm_fill_selected_range_at(args, selected, gid);
}

/* layer: own: GLM's selected latent rows when attention reads every visible row, each row its own session's list */
kernel void kernel_glm_fill_selected_range_sessions(
        constant ds4_metal_args_glm_fill_selected_range *ranges,
        constant ulong *selected_rows,
        uint2 gid [[thread_position_in_grid]]) {
    glm_fill_selected_range_at(ranges[gid.y],
                               reinterpret_cast<device uint32_t *>(core_row_bytes(selected_rows, gid.y)), gid.x);
}

static inline float glm_cache_load_f16_only(
        device const char *base,
        uint64_t index) {
    return (float)((device const half *)base)[index];
}

static inline float2 glm_cache_load_rotated_rope_pair(
        device const char *base,
        uint64_t           rope_base,
        uint               r,
        uint               row,
        uint               qk_rope,
        uint               cache_f16,
        float              freq_base,
        float              freq_scale,
        float              ext_factor,
        float              attn_factor,
        float              corr0,
        float              corr1) {
    const float theta_base = (float)row;
    const float inv_ndims = -1.0f / (float)qk_rope;
#ifdef DS4_METAL_ROPE_EXP2_LOG2
    const float theta = theta_base * exp2(inv_ndims * (float)r * log2(freq_base));
#else
    const float theta = theta_base * pow(freq_base, inv_ndims * (float)r);
#endif
    float corr_dims[2] = {corr0, corr1};
    float cos_theta;
    float sin_theta;
    rope_yarn(theta,
                  freq_scale,
                  corr_dims,
                  (int)r,
                  ext_factor,
                  attn_factor,
                  &cos_theta,
                  &sin_theta);
    const float x0 = core_cache_load_f32_or_f16(base, rope_base + r, cache_f16);
    const float x1 = core_cache_load_f32_or_f16(base, rope_base + r + 1u, cache_f16);
    return float2(x0 * cos_theta - x1 * sin_theta,
                  x0 * sin_theta + x1 * cos_theta);
}

static inline float2 glm_cache_load_rotated_rope_pair_f16_only(
        device const char *base,
        uint64_t           rope_base,
        uint               r,
        uint               row,
        uint               qk_rope,
        float              freq_base,
        float              freq_scale,
        float              ext_factor,
        float              attn_factor,
        float              corr0,
        float              corr1) {
    const float theta_base = (float)row;
    const float inv_ndims = -1.0f / (float)qk_rope;
#ifdef DS4_METAL_ROPE_EXP2_LOG2
    const float theta = theta_base * exp2(inv_ndims * (float)r * log2(freq_base));
#else
    const float theta = theta_base * pow(freq_base, inv_ndims * (float)r);
#endif
    float corr_dims[2] = {corr0, corr1};
    float cos_theta;
    float sin_theta;
    rope_yarn(theta,
                  freq_scale,
                  corr_dims,
                  (int)r,
                  ext_factor,
                  attn_factor,
                  &cos_theta,
                  &sin_theta);
    const float x0 = glm_cache_load_f16_only(base, rope_base + r);
    const float x1 = glm_cache_load_f16_only(base, rope_base + r + 1u);
    return float2(x0 * cos_theta - x1 * sin_theta,
                  x0 * sin_theta + x1 * cos_theta);
}

static inline float glm_q8_0_dot_row_tg_f32(
        device const char *row,
        threadgroup const float *x,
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

static inline float glm_q8_0_dot_row_tg_f32_512(
        device const char *row,
        threadgroup const float *x) {
    float acc = 0.0f;
    for (uint block = 0; block < 16u; block++) {
        device const char *block_base = row + (uint64_t)block * 34u;
        const float d = (float)(*((device const half *)block_base));
        device const int8_t *qs = (device const int8_t *)(block_base + 2u);
        const uint base = block << 5;
        FOR_UNROLL (uint qi = 0; qi < 32u; qi++) {
            acc += d * (float)qs[qi] * x[base + qi];
        }
    }
    return acc;
}

static inline float glm_q8_0_dot_row_tg_f32_fast(
        device const char *row,
        threadgroup const float *x,
        uint n_cols) {
    if (n_cols == 512u) {
        return glm_q8_0_dot_row_tg_f32_512(row, x);
    }
    return glm_q8_0_dot_row_tg_f32(row, x, n_cols);
}

static inline float glm_q4_0_dot_row_tg_f32(
        device const char *row,
        threadgroup const float *x,
        uint n_cols) {
    float acc = 0.0f;
    for (uint col = 0; col < n_cols; col++) {
        acc += core_q4_0_weight_at(row, col) * x[col];
    }
    return acc;
}

static inline float glm_q4_K_dot_row_tg_f32(
        device const char *row,
        threadgroup const float *x,
        uint n_cols) {
    float acc = 0.0f;
    for (uint col = 0; col < n_cols; col++) {
        acc += core_q4_K_weight_at(row, col) * x[col];
    }
    return acc;
}

static inline float glm_quant_dot_row_tg_f32(
        uint weight_type,
        device const char *row,
        threadgroup const float *x,
        uint n_cols) {
    if (weight_type == DS4_METAL_GGUF_Q4_0) return glm_q4_0_dot_row_tg_f32(row, x, n_cols);
    if (weight_type == DS4_METAL_GGUF_Q4_K) return glm_q4_K_dot_row_tg_f32(row, x, n_cols);
    return glm_q8_0_dot_row_tg_f32_fast(row, x, n_cols);
}

static inline float glm_q8_0_lane_halfblock_dot_f32(
        float4 q0,
        float4 q1,
        float d,
        float4 x0,
        float4 x1) {
    return (dot(q0, x0) + dot(q1, x1)) * d;
}

static inline void glm_q8_0_lane_load_halfblock(
        device const block_q8_0 *blk,
        uint il,
        thread float4 &q0,
        thread float4 &q1,
        thread float &d) {
    d = (float)blk->d;
    device const char2 *qs2 = (device const char2 *)(blk->qs + (il << 3u));
    const char2 c0 = qs2[0];
    const char2 c1 = qs2[1];
    const char2 c2 = qs2[2];
    const char2 c3 = qs2[3];
    q0 = float4((float)c0.x, (float)c0.y, (float)c1.x, (float)c1.y);
    q1 = float4((float)c2.x, (float)c2.y, (float)c3.x, (float)c3.y);
}

static inline float glm_q8_0_dot_row_lane_f32(
        device const char *row,
        threadgroup const float *x,
        uint n_cols,
        ushort lane) {
    const uint ix = (uint)lane >> 2u;
    const uint il = (uint)lane & 3u;
    const uint nb = n_cols >> 5u;
    device const block_q8_0 *xb = (device const block_q8_0 *)row;
    float acc = 0.0f;
    for (uint b = ix; b < nb; b += 8u) {
        float4 q0, q1;
        float d;
        glm_q8_0_lane_load_halfblock(xb + b, il, q0, q1, d);
        threadgroup const float4 *x4 = (threadgroup const float4 *)(x + (b << 5u) + (il << 3u));
        acc += glm_q8_0_lane_halfblock_dot_f32(q0, q1, d, x4[0], x4[1]);
    }
    return acc;
}

static inline float glm_q4_K_dot_row_lane_f32(
        device const char *row,
        threadgroup const float *x,
        uint n_cols,
        ushort lane) {
    float acc = 0.0f;
    const uint nblocks = n_cols >> 8u;
    for (uint b = 0; b < nblocks; b++) {
        device const char *block_base = row + (uint64_t)b * 144u;
        const float d = (float)(*((device const half *)(block_base + 0u)));
        const float dmin = (float)(*((device const half *)(block_base + 2u)));
        device const uchar *scales = (device const uchar *)(block_base + 4u);
        device const uchar *qs = (device const uchar *)(block_base + 16u);
        threadgroup const float *xb = x + (b << 8u);
        FOR_UNROLL (uint g = 0; g < 8u; g++) {
            const uchar2 sm = ds4_dense_q4_K_scale_min((int)g, 0, scales);
            const uint byte_off = (g >> 1u) * 32u + lane;
            const uint shift = (g & 1u) * 4u;
            const uint q = ((uint)qs[byte_off] >> shift) & 0x0fu;
            const float xv = xb[(g << 5u) + lane];
            acc += (d * (float)sm.x * (float)q - dmin * (float)sm.y) * xv;
        }
    }
    return acc;
}

#ifdef DS4_METAL_HAS_TENSOR
#endif

/* layer: own: GLM's absorbed MLA query against its latent cache */
kernel void kernel_glm_qk_lowrank_q8_0(
        constant ds4_metal_args_core_head_rowdot & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint head = tgpig.x;
    if (head >= args.n_head) return;
    core_head_rowdot(args, weight, q, qk_low, head, tid, ntg_u.x);
}

kernel void kernel_glm_qk_lowrank_q8_0_glm52(
        constant ds4_metal_args_core_head_rowdot & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        threadgroup float *x [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    constexpr uint n_head = 64u;
    constexpr uint kv_lora_dim = 512u;
    constexpr uint qk_nope = 192u;
    constexpr uint qk_dim = 256u;
    constexpr uint row_bytes = 204u;

    const uint head = tgpig.x;
    if (head >= n_head ||
        args.n_head != n_head ||
        args.kv_lora_dim != kv_lora_dim ||
        args.qk_nope != qk_nope ||
        args.qk_dim != qk_dim ||
        args.row_bytes != row_bytes ||
        args.weight_type != DS4_METAL_GGUF_Q8_0) {
        return;
    }
    const uint nth = ntg_u.x;
    device const float *qh =
        (device const float *)(q + (uint64_t)head * qk_dim * sizeof(float));
    for (uint d = tid; d < qk_nope; d += nth) {
        x[d] = qh[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out =
        (device float *)(qk_low + (uint64_t)head * kv_lora_dim * sizeof(float));
    for (uint j = tid; j < kv_lora_dim; j += nth) {
        device const char *row =
            weight + ((uint64_t)head * kv_lora_dim + j) * row_bytes;
        float acc = 0.0f;
        for (uint block = 0; block < 6u; block++) {
            device const char *block_base = row + (uint64_t)block * 34u;
            const float d = (float)(*((device const half *)block_base));
            device const int8_t *qs = (device const int8_t *)(block_base + 2u);
            const uint base = block << 5;
            FOR_UNROLL (uint qi = 0; qi < 32u; qi++) {
                const uint col = base + qi;
                acc += d * (float)qs[qi] * x[col];
            }
        }
        out[j] = acc;
    }
}

kernel void kernel_glm_qk_lowrank_q8_0_glm52_sg(
        constant ds4_metal_args_core_head_rowdot & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kv_lora_dim = 512u;
    constexpr uint qk_nope = 192u;
    constexpr uint qk_dim = 256u;
    constexpr uint NR = 2u;

    const uint head = tgpig.x;
    const uint wt = args.weight_type;
    if (head >= args.n_head ||
        (args.n_head != 32u && args.n_head != 64u) ||
        args.kv_lora_dim != kv_lora_dim ||
        args.qk_nope != qk_nope ||
        args.qk_dim != qk_dim ||
        !((wt == DS4_METAL_GGUF_Q8_0 && args.row_bytes == 204u) ||
          (wt == DS4_METAL_GGUF_Q4_0 && args.row_bytes == 108u))) {
        return;
    }
    const uint row_bytes = args.row_bytes;

    const uint nsg = ntg_u.y;
    const uint row0 = (tgpig.y * nsg + (uint)sgitg) * NR;
    if (row0 >= kv_lora_dim) return;
    const uint qrow = tgpig.z;

    device const float *qh =
        (device const float *)(q + ((uint64_t)qrow * args.q_row_floats + (uint64_t)head * qk_dim) * sizeof(float));
    float qv[6];
    FOR_UNROLL (uint b = 0; b < 6u; b++) {
        qv[b] = qh[(b << 5) + tiisg];
    }

    device float *out =
        (device float *)(qk_low + ((uint64_t)qrow * args.out_row_floats + (uint64_t)head * kv_lora_dim) * sizeof(float));
    for (uint r = 0; r < NR; r++) {
        const uint j = row0 + r;
        device const char *row =
            weight + ((uint64_t)head * kv_lora_dim + j) * row_bytes;
        float acc = 0.0f;
        if (wt == DS4_METAL_GGUF_Q8_0) {
            FOR_UNROLL (uint b = 0; b < 6u; b++) {
                device const char *block_base = row + (uint64_t)b * 34u;
                const float d = (float)(*((device const half *)block_base));
                device const int8_t *qs = (device const int8_t *)(block_base + 2u);
                acc += d * (float)qs[tiisg] * qv[b];
            }
        } else {
            FOR_UNROLL (uint b = 0; b < 6u; b++) {
                device const char *block_base = row + (uint64_t)b * 18u;
                const float d = (float)(*((device const half *)block_base));
                device const uint8_t *qs = (device const uint8_t *)(block_base + 2u);
                const uint byte = qs[tiisg & 15u];
                const float v = (float)((tiisg < 16u) ? (byte & 0xFu) : (byte >> 4)) - 8.0f;
                acc += d * v * qv[b];
            }
        }
        const float sum = simd_sum(acc);
        if (tiisg == 0) {
            out[j] = sum;
        }
    }
}

kernel void kernel_glm_qk_lowrank_q8_0_batch(
        constant ds4_metal_args_glm_qk_lowrank_batch & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint head = tgpig.x + args.head_base;
    const uint token = tgpig.y;
    if (head >= args.n_head || token >= args.n_tokens) return;
    const uint nth = ntg_u.x;
    const uint qk_dim = args.qk_dim;
    const uint64_t q_token_stride = (uint64_t)args.n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride = (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);
    device const float *qh =
        (device const float *)(q +
            (uint64_t)token * q_token_stride +
            (uint64_t)head * qk_dim * sizeof(float));
    device float *out =
        (device float *)(qk_low +
            (uint64_t)token * low_token_stride +
            (uint64_t)head * args.kv_lora_dim * sizeof(float));

    for (uint j = tid; j < args.kv_lora_dim; j += nth) {
        device const char *row =
            weight + ((uint64_t)head * args.kv_lora_dim + j) * args.row_bytes;
        out[j] = core_quant_dot_row_dev_f32(args.weight_type, row, qh, args.qk_nope);
    }
}

kernel void kernel_glm_qk_lowrank_q8_0_batch_glm52_t4(
        constant ds4_metal_args_glm_qk_lowrank_batch & args,
        device const char *weight,
        device const char *q,
        device char *qk_low,
        threadgroup float *x [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    constexpr uint n_head = 64u;
    constexpr uint kv_lora_dim = 512u;
    constexpr uint qk_nope = 192u;
    constexpr uint qk_dim = 256u;
    constexpr uint tile_tokens = 4u;
    constexpr uint row_bytes = 204u;

    const uint head = tgpig.x + args.head_base;
    const uint token0 = tgpig.y * tile_tokens;
    const uint nth = ntg_u.x;
    const uint64_t q_token_stride = (uint64_t)n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride = (uint64_t)n_head * kv_lora_dim * sizeof(float);

    for (uint t = 0; t < tile_tokens; t++) {
        const uint token = token0 + t;
        threadgroup float *xt = x + t * qk_nope;
        if (token < args.n_tokens) {
            device const float *qh =
                (device const float *)(q +
                    (uint64_t)token * q_token_stride +
                    (uint64_t)head * qk_dim * sizeof(float));
            for (uint d = tid; d < qk_nope; d += nth) {
                xt[d] = qh[d];
            }
        } else {
            for (uint d = tid; d < qk_nope; d += nth) {
                xt[d] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < kv_lora_dim; j += nth) {
        device const char *row =
            weight + ((uint64_t)head * kv_lora_dim + j) * row_bytes;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        for (uint block = 0; block < 6u; block++) {
            device const char *block_base = row + (uint64_t)block * 34u;
            const float d = (float)(*((device const half *)block_base));
            device const int8_t *qs = (device const int8_t *)(block_base + 2u);
            const uint base = block << 5;
            FOR_UNROLL (uint qi = 0; qi < 32u; qi++) {
                const uint col = base + qi;
                const float wq = d * (float)qs[qi];
                acc0 += wq * x[col];
                acc1 += wq * x[qk_nope + col];
                acc2 += wq * x[2u * qk_nope + col];
                acc3 += wq * x[3u * qk_nope + col];
            }
        }

        if (token0 < args.n_tokens) {
            device float *out0 =
                (device float *)(qk_low +
                    (uint64_t)token0 * low_token_stride +
                    (uint64_t)head * kv_lora_dim * sizeof(float));
            out0[j] = acc0;
        }
        if (token0 + 1u < args.n_tokens) {
            device float *out1 =
                (device float *)(qk_low +
                    (uint64_t)(token0 + 1u) * low_token_stride +
                    (uint64_t)head * kv_lora_dim * sizeof(float));
            out1[j] = acc1;
        }
        if (token0 + 2u < args.n_tokens) {
            device float *out2 =
                (device float *)(qk_low +
                    (uint64_t)(token0 + 2u) * low_token_stride +
                    (uint64_t)head * kv_lora_dim * sizeof(float));
            out2[j] = acc2;
        }
        if (token0 + 3u < args.n_tokens) {
            device float *out3 =
                (device float *)(qk_low +
                    (uint64_t)(token0 + 3u) * low_token_stride +
                    (uint64_t)head * kv_lora_dim * sizeof(float));
            out3[j] = acc3;
        }
    }
}

kernel void kernel_glm_value_project_q8_0_batch_heads(
        constant ds4_metal_args_glm_qk_lowrank_batch & args,
        device const char *weight,
        device const char *lora,
        device char *heads,
        threadgroup float *x [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint head = tgpig.x + args.head_base;
    const uint token = tgpig.y;
    if (head >= args.n_head || token >= args.n_tokens) return;
    const uint nth = ntg_u.x;
    const uint value_dim = args.qk_dim;
    const uint64_t lora_token_stride =
        (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);
    const uint64_t heads_token_stride =
        (uint64_t)args.n_head * value_dim * sizeof(float);
    device const float *src =
        (device const float *)(lora +
            (uint64_t)token * lora_token_stride +
            (uint64_t)head * args.kv_lora_dim * sizeof(float));
    device float *out =
        (device float *)(heads +
            (uint64_t)token * heads_token_stride +
            (uint64_t)head * value_dim * sizeof(float));

    for (uint j = tid; j < args.kv_lora_dim; j += nth) {
        x[j] = src[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = tid; d < value_dim; d += nth) {
        device const char *row =
            weight + ((uint64_t)head * value_dim + d) * args.row_bytes;
        out[d] = glm_quant_dot_row_tg_f32(args.weight_type, row, x, args.kv_lora_dim);
    }
}

/* layer: own: GLM's absorbed-MLA value projection, with the half rows its output projection reads */
template <bool HALF>
kernel void kernel_glm_value_project_q8_0_batch_heads_mma_impl(
        constant ds4_metal_args_glm_qk_lowrank_batch & args,
        device const char *weight,
        device const char *lora,
        device char *heads,
        device half *heads_half,
        threadgroup char *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint NR0 = 64u;
    constexpr uint NR1 = 32u;
    constexpr uint NK = 32u;
    constexpr uint NL0 = 2u;
    constexpr uint NL1 = 4u;

    const uint token0 = tgpig.x * NR1;
    const uint value0 = tgpig.y * NR0;
    const uint head = tgpig.z + args.head_base;
    if (head >= args.n_head || token0 >= args.n_tokens || value0 >= args.qk_dim) {
        return;
    }

    threadgroup half *sa = (threadgroup half *)shmem;
    threadgroup half *sb = (threadgroup half *)(shmem + 4096u);

    const uint nr0 = min(NR0, args.qk_dim - value0);
    const uint nr1 = min(NR1, args.n_tokens - token0);

    const uint lr0 = min((uint)tid / NL0, nr0 - 1u);
    const uint lr1 = min((uint)tid / NL1, nr1 - 1u);
    const uint il0 = (uint)tid & 1u;
    const uint iy = 8u * ((uint)tid & (NL1 - 1u));

    const uint64_t lora_token_stride =
        (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);
    const uint64_t heads_token_stride =
        (uint64_t)args.n_head * args.qk_dim * sizeof(float);
    const uint64_t head_lora_base =
        (uint64_t)head * args.kv_lora_dim * sizeof(float);
    const uint64_t head_out_base =
        (uint64_t)head * args.qk_dim * sizeof(float);

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (uint i = 0; i < 8u; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint loop_k = 0; loop_k < args.kv_lora_dim; loop_k += NK) {
        const uint value = value0 + lr0;
        const uint block = loop_k >> 5;
        device const char *row =
            weight + ((uint64_t)head * args.qk_dim + value) * args.row_bytes;
        device const char *block_base = row + (uint64_t)block * 34u;
        const float d = (float)(*((device const half *)block_base));
        device const int8_t *qs = (device const int8_t *)(block_base + 2u);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < 16u; i++) {
            const uint k = loop_k + 16u * il0 + i;
            const uint sx = 2u * il0 + i / 8u;
            const uint sy = ((uint)tid / NL0) / 8u;
            const uint lx = ((uint)tid / NL0) & 7u;
            const uint ly = i & 7u;
            const uint ib = 8u * sx + sy;
            const half v = (value < args.qk_dim && k < args.kv_lora_dim) ?
                half(d * (float)qs[16u * il0 + i]) :
                half(0.0f);
            *(sa + 64u * ib + 8u * ly + lx) = v;
        }

        const uint token = token0 + lr1;
        device const float *y =
            (device const float *)(lora +
                (uint64_t)token * lora_token_stride +
                head_lora_base +
                (uint64_t)loop_k * sizeof(float) +
                (uint64_t)iy * sizeof(float));
        for (uint i = 0; i < 8u; i++) {
            const uint k = loop_k + iy + i;
            const uint sx = ((uint)tid) & (NL1 - 1u);
            const uint sy = ((uint)tid / NL1) / 8u;
            const uint lx = i;
            const uint ly = ((uint)tid / NL1) & 7u;
            const uint ib = 4u * sx + sy;
            const half v = (token < args.n_tokens && k < args.kv_lora_dim) ?
                half(y[i]) :
                half(0.0f);
            *(sb + 64u * ib + 8u * ly + lx) = v;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + 4u * 64u * ((uint)sg & 1u);
        threadgroup const half *lsmb = sb + 2u * 64u * ((uint)sg >> 1);

        for (uint ik = 0; ik < NK / 8u; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            for (uint i = 0; i < 4u; i++) {
                simdgroup_load(ma[i], lsma + 64u * i, 8u, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            for (uint i = 0; i < 2u; i++) {
                simdgroup_load(mb[i], lsmb + 64u * i, 8u, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            for (uint i = 0; i < 8u; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4u], ma[i & 3u], mc[i]);
            }

            lsma += 8u * 64u;
            lsmb += 4u * 64u;
        }
    }

    if (HALF) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float *tmp = (threadgroup float *)shmem;
        for (uint i = 0; i < 8u; i++) {
            simdgroup_store(mc[i],
                            tmp + 32u * ((uint)sg & 1u) +
                                  16u * ((uint)sg >> 1) * NR0 +
                                  8u * (i & 3u) + 8u * NR0 * (i / 4u),
                            NR0,
                            0,
                            false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint64_t heads_token_values = heads_token_stride / sizeof(float);
        for (uint e = tid; e < nr1 * NR0; e += 128u) {
            const uint t = e / NR0, v = e - t * NR0;
            if (v >= nr0) continue;
            const uint64_t at = (uint64_t)(token0 + t) * heads_token_values +
                                head_out_base / sizeof(float) + value0 + v;
            ((device float *)heads)[at] = tmp[t * NR0 + v];
            heads_half[at] = (half)tmp[t * NR0 + v];
        }
    } else if (nr0 == NR0 && nr1 == NR1) {
        device float *dst =
            (device float *)(heads +
                (uint64_t)(token0 + 16u * ((uint)sg >> 1)) * heads_token_stride +
                head_out_base +
                (uint64_t)(value0 + 32u * ((uint)sg & 1u)) * sizeof(float));
        for (uint i = 0; i < 8u; i++) {
            simdgroup_store(mc[i],
                            dst + 8u * (i & 3u) + 8u * (heads_token_stride / sizeof(float)) * (i / 4u),
                            heads_token_stride / sizeof(float),
                            0,
                            false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float *tmp = (threadgroup float *)shmem;
        for (uint i = 0; i < 8u; i++) {
            simdgroup_store(mc[i],
                            tmp + 32u * ((uint)sg & 1u) +
                                  16u * ((uint)sg >> 1) * NR0 +
                                  8u * (i & 3u) + 8u * NR0 * (i / 4u),
                            NR0,
                            0,
                            false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            for (uint t = tid; t < nr1; t += 128u) {
                device float *dst =
                    (device float *)(heads +
                        (uint64_t)(token0 + t) * heads_token_stride +
                        head_out_base +
                        (uint64_t)value0 * sizeof(float));
                threadgroup const float *src = tmp + t * NR0;
                for (uint v = 0; v < nr0; v++) {
                    dst[v] = src[v];
                }
            }
        }
    }
}

typedef decltype(kernel_glm_value_project_q8_0_batch_heads_mma_impl<false>) glm_value_project_q8_0_batch_heads_mma_t;
template [[host_name("kernel_glm_value_project_q8_0_batch_heads_mma")]] kernel glm_value_project_q8_0_batch_heads_mma_t
    kernel_glm_value_project_q8_0_batch_heads_mma_impl<false>;
template [[host_name("kernel_glm_value_project_q8_0_batch_heads_mma_half")]] kernel
    glm_value_project_q8_0_batch_heads_mma_t kernel_glm_value_project_q8_0_batch_heads_mma_impl<true>;

#ifdef DS4_METAL_HAS_TENSOR
/* layer: faster than core: GLM's 64-head absorbed-MLA Q8_0 value projection runs MPP NAX GEMM and emits F32 + F16 rows in one register pass */
template <uint BM, bool HALF>
kernel void kernel_glm_value_project_q8_0_batch_heads_nax_impl(
        constant ds4_metal_args_glm_qk_lowrank_batch & args,
        device const char *weight,
        device const char *lora,
        device char *heads,
        device half *heads_half,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint BKP = BK + 8u;
    constexpr uint NT = 128u;
    constexpr uint SM = BM / 2u;
    constexpr uint SN = 32u;
    constexpr uint M_TILES = SM / 16u;

    const uint token0 = tgpig.x * BM;
    const uint value0 = tgpig.y * BN;
    const uint head = tgpig.z + args.head_base;
    if (head >= args.n_head || token0 >= args.n_tokens || value0 >= args.qk_dim) {
        return;
    }

    threadgroup half Ws[BN * BKP];
    threadgroup half Xs[BM * BKP];

    device const char *w_head = weight + (ulong)head * args.qk_dim * args.row_bytes;
    const ulong lora_tok_floats = (ulong)args.n_head * args.kv_lora_dim;
    device const float *lora_head = (device const float *)lora + (ulong)head * args.kv_lora_dim;

    const uint tm = SM * ((uint)sg >> 1);
    const uint tn = SN * ((uint)sg & 1u);
    const short2 fc = ds4_core_frag_coord(lane);

    vec<float, 8> acc[M_TILES][2];
    FOR_UNROLL (uint m = 0; m < M_TILES; m++) {
        acc[m][0] = 0.0f;
        acc[m][1] = 0.0f;
    }

    for (uint k = 0; k < args.kv_lora_dim; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (uint work = tid; work < BN * (BK / 16u); work += NT) {
            const uint row = work >> 2;
            const uint c16 = work & 3u;
            const uint k_pos = k + (c16 << 4);
            threadgroup half4 *dst4 = (threadgroup half4 *)(Ws + row * BKP + (c16 << 4));
            if (value0 + row < args.qk_dim && k_pos < args.kv_lora_dim) {
                device const block_q8_0 *row_ptr =
                    (device const block_q8_0 *)(w_head + (ulong)(value0 + row) * args.row_bytes);
                ds4_core_stage_q8_0 st;
                st.fetch(row_ptr + (k_pos >> 5), (short)((k_pos >> 4) & 1u));
                st.store(dst4);
            } else {
                dst4[0] = half4(0.0h);
                dst4[1] = half4(0.0h);
                dst4[2] = half4(0.0h);
                dst4[3] = half4(0.0h);
            }
        }

        for (uint work = tid; work < BM * (BK / 4u); work += NT) {
            const uint t = work >> 4;
            const uint c4 = (work & 15u) << 2;
            const half4 hv = (token0 + t < args.n_tokens && k + c4 < args.kv_lora_dim)
                ? half4(float4(*(device const packed_float4 *)(lora_head + (ulong)(token0 + t) * lora_tok_floats + k + c4)))
                : half4(0.0h);
            *(threadgroup half4 *)(Xs + t * BKP + c4) = hv;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (uint kk = 0; kk < BK; kk += 16u) {
            vec<half, 8> a[M_TILES], b[2];
            FOR_UNROLL (uint m = 0; m < M_TILES; m++) {
                threadgroup const half *xa = Xs + (tm + m * 16u + (uint)fc.y) * BKP + kk + (uint)fc.x;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    a[m][j]     = xa[j];
                    a[m][4 + j] = xa[8u * BKP + (uint)j];
                }
            }
            FOR_UNROLL (uint n = 0; n < 2u; n++) {
                threadgroup const half *wb = Ws + (tn + n * 16u + (uint)fc.y) * BKP + kk + (uint)fc.x;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    b[n][j]     = wb[j];
                    b[n][4 + j] = wb[8u * BKP + (uint)j];
                }
            }
            FOR_UNROLL (uint m = 0; m < M_TILES; m++) {
                ds4_core_frag_mma(acc[m][0], acc[m][1], a[m], b[0], b[1]);
            }
        }
    }

    const ulong heads_tok_values = (ulong)args.n_head * args.qk_dim;
    const ulong head_out_values = (ulong)head * args.qk_dim;
    device float *heads_f = (device float *)heads;
    FOR_UNROLL (uint m = 0; m < M_TILES; m++) {
        const uint r0 = token0 + tm + m * 16u + (uint)fc.y;
        const uint r1 = r0 + 8u;
        FOR_UNROLL (uint n = 0; n < 2u; n++) {
            const uint cv = value0 + tn + n * 16u + (uint)fc.x;
            if (cv + 4u <= args.qk_dim) {
                if (r0 < args.n_tokens) {
                    const float4 v0 = float4(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
                    const ulong at0 = (ulong)r0 * heads_tok_values + head_out_values + cv;
                    *(device packed_float4 *)(heads_f + at0) = v0;
                    if (HALF) *(device packed_half4 *)(heads_half + at0) = half4(v0);
                }
                if (r1 < args.n_tokens) {
                    const float4 v1 = float4(acc[m][n][4], acc[m][n][5], acc[m][n][6], acc[m][n][7]);
                    const ulong at1 = (ulong)r1 * heads_tok_values + head_out_values + cv;
                    *(device packed_float4 *)(heads_f + at1) = v1;
                    if (HALF) *(device packed_half4 *)(heads_half + at1) = half4(v1);
                }
            } else {
                for (short j = 0; j < 4; j++) {
                    if (cv + (uint)j >= args.qk_dim) continue;
                    if (r0 < args.n_tokens) {
                        const float v0 = acc[m][n][j];
                        const ulong at0 = (ulong)r0 * heads_tok_values + head_out_values + cv + (uint)j;
                        heads_f[at0] = v0;
                        if (HALF) heads_half[at0] = half(v0);
                    }
                    if (r1 < args.n_tokens) {
                        const float v1 = acc[m][n][4 + j];
                        const ulong at1 = (ulong)r1 * heads_tok_values + head_out_values + cv + (uint)j;
                        heads_f[at1] = v1;
                        if (HALF) heads_half[at1] = half(v1);
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_glm_value_project_q8_0_batch_heads_nax_impl<32u, false>) glm_value_project_q8_0_batch_heads_nax_t;
template [[host_name("kernel_glm_value_project_q8_0_batch_heads_nax_bm32")]] kernel
    glm_value_project_q8_0_batch_heads_nax_t kernel_glm_value_project_q8_0_batch_heads_nax_impl<32u, false>;
template [[host_name("kernel_glm_value_project_q8_0_batch_heads_nax_bm32_half")]] kernel
    glm_value_project_q8_0_batch_heads_nax_t kernel_glm_value_project_q8_0_batch_heads_nax_impl<32u, true>;
template [[host_name("kernel_glm_value_project_q8_0_batch_heads_nax_bm64")]] kernel
    glm_value_project_q8_0_batch_heads_nax_t kernel_glm_value_project_q8_0_batch_heads_nax_impl<64u, false>;
template [[host_name("kernel_glm_value_project_q8_0_batch_heads_nax_bm64_half")]] kernel
    glm_value_project_q8_0_batch_heads_nax_t kernel_glm_value_project_q8_0_batch_heads_nax_impl<64u, true>;
#endif

struct ds4_metal_args_glm53_swiglu_f16 {
    uint32_t count;
    float    limit;
    float    alpha;
    uint32_t pad0;
};

/* layer: faster than core: GLM-5.3 prefill FFN fuses SwiGLU with FP16 output rows so ffn_down NAX GEMM skips repack */
kernel void kernel_glm53_swiglu_f32_f16(
        constant ds4_metal_args_glm53_swiglu_f16 &args,
        device const float *gate,
        device const float *up,
        device float *mid,
        device half *mid_half,
        uint gid [[thread_position_in_grid]]) {
    const uint base = gid * 4u;
    if (base >= args.count) return;
    if (base + 4u <= args.count) {
        const float4 g = *(device const packed_float4 *)(gate + base);
        const float4 u = *(device const packed_float4 *)(up + base);
        const float4 v = float4(
            core_swiglu_flat_value(g.x, u.x, args.limit, args.alpha),
            core_swiglu_flat_value(g.y, u.y, args.limit, args.alpha),
            core_swiglu_flat_value(g.z, u.z, args.limit, args.alpha),
            core_swiglu_flat_value(g.w, u.w, args.limit, args.alpha));
        *(device packed_float4 *)(mid + base) = v;
        *(device packed_half4 *)(mid_half + base) = half4(v);
        return;
    }
    for (uint i = base; i < args.count; i++) {
        const float v = core_swiglu_flat_value(gate[i], up[i], args.limit, args.alpha);
        mid[i] = v;
        mid_half[i] = half(v);
    }
}

template <bool assume_valid_rows, bool assume_valid_heads>
static __attribute__((noinline)) void glm_attention_indexed_decode_split_group8_partial_body(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const uint32_t *selected,
        device char *partial_lora,
        device char *partial_ms,
        threadgroup half4 *scratch,
        ushort tid_u,
        ushort lane_u,
        ushort sg_u,
        uint3 tgpig) {
    constexpr uint group_heads = 8u;
    constexpr uint stage_rows = 16u;
    const uint tid = (uint)tid_u;
    const uint lane = (uint)lane_u;
    const uint head_in_group = (uint)sg_u;
    const uint head = args.head_base + tgpig.x * group_heads + head_in_group;
    const uint block = tgpig.y;
    const uint tok = tgpig.z;
    if (tok >= max(args.n_tokens, 1u)) return;
    selected += (uint64_t)tok * args.sel_stride;
    if (args.n_selected == 0u ||
        args.cache_f16 == 0u ||
        args.kv_lora_dim != 512u ||
        (args.qk_rope != 64u && args.qk_rope != 0u) ||
        args.block_rows == 0u ||
        block >= args.n_blocks) {
        return;
    }
    const uint n_selected = args.n_selected + tok * args.row_selected_step;
    if (args.row_selected_step != 0u && block >= (n_selected + args.block_rows - 1u) / args.block_rows) return;

    const bool valid_head = assume_valid_heads || head < args.n_head;
    const uint safe_head = valid_head ? head : 0u;
    constexpr uint kv_vecs = 128u;
    const uint rope_vecs = args.qk_rope >> 2;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint block_start = block * args.block_rows;
    const uint block_end = min(n_selected, block_start + args.block_rows);

    threadgroup half4 *kv_shared = scratch;
    threadgroup float4 *rope_shared =
        (threadgroup float4 *)(kv_shared + stage_rows * kv_vecs);

    const uint64_t tok_head = (uint64_t)tok * args.n_head + safe_head;
    device const float *qh =
        (device const float *)(q + tok_head * qk_dim * sizeof(float));
    device const float4 *low4 =
        (device const float4 *)(qk_low +
            tok_head * args.kv_lora_dim * sizeof(float));

    float4 low0 = 0.0f;
    float4 low1 = 0.0f;
    float4 low2 = 0.0f;
    float4 low3 = 0.0f;
    float4 qrope = 0.0f;
    if (valid_head) {
        low0 = low4[lane + 0u];
        low1 = low4[lane + 32u];
        low2 = low4[lane + 64u];
        low3 = low4[lane + 96u];
        if (lane < rope_vecs) {
            qrope = *((device const float4 *)(qh + args.qk_nope + lane * 4u));
        }
    }

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f && args.qk_rope != 0u) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }

    float M = -FLT_MAX / 2.0f;
    float S = 0.0f;
    float4 o0 = 0.0f;
    float4 o1 = 0.0f;
    float4 o2 = 0.0f;
    float4 o3 = 0.0f;

    for (uint base = block_start; base < block_end; base += stage_rows) {
        const uint rows = min(stage_rows, block_end - base);
        for (uint off = tid; off < rows * kv_vecs; off += 256u) {
            const uint rr = off >> 7u;
            const uint vv = off & 127u;
            const uint row = selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            if (valid_row) {
                device const half4 *src =
                    (device const half4 *)((device const half *)kv_lora_cache +
                        ((uint64_t)row << 9u));
                kv_shared[off] = src[vv];
            } else {
                kv_shared[off] = half4(half(0.0f));
            }
        }
        if (rope_vecs != 0u) {
            for (uint off = tid; off < rows * rope_vecs; off += 256u) {
                const uint rr = off / rope_vecs;
                const uint vv = off - rr * rope_vecs;
                const uint r = vv * 4u;
                const uint row = selected[base + rr];
                const bool valid_row = assume_valid_rows || row < args.cache_cap;
                if (valid_row) {
                    const uint64_t rope_base = (uint64_t)row * args.qk_rope;
                    const float2 y0 =
                        glm_cache_load_rotated_rope_pair_f16_only(k_rope_cache,
                                                                  rope_base,
                                                                  r,
                                                                  row,
                                                                  args.qk_rope,
                                                                  args.freq_base,
                                                                  args.freq_scale,
                                                                  args.ext_factor,
                                                                  args.attn_factor,
                                                                  corr_dims[0],
                                                                  corr_dims[1]);
                    const float2 y1 =
                        glm_cache_load_rotated_rope_pair_f16_only(k_rope_cache,
                                                                  rope_base,
                                                                  r + 2u,
                                                                  row,
                                                                  args.qk_rope,
                                                                  args.freq_base,
                                                                  args.freq_scale,
                                                                  args.ext_factor,
                                                                  args.attn_factor,
                                                                  corr_dims[0],
                                                                  corr_dims[1]);
                    rope_shared[off] = float4(y0.x, y0.y, y1.x, y1.y);
                } else {
                    rope_shared[off] = float4(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0u; rr < rows; rr++) {
            const bool valid_row = assume_valid_rows ? true : (selected[base + rr] < args.cache_cap);
            threadgroup const half4 *kv_row = kv_shared + rr * kv_vecs;
            threadgroup const float4 *rope_row = rope_shared + rr * rope_vecs;
            float4 k0 = 0.0f;
            float4 k1 = 0.0f;
            float4 k2 = 0.0f;
            float4 k3 = 0.0f;
            float partial = 0.0f;
            if (valid_head && valid_row) {
                k0 = (float4)kv_row[lane + 0u];
                k1 = (float4)kv_row[lane + 32u];
                k2 = (float4)kv_row[lane + 64u];
                k3 = (float4)kv_row[lane + 96u];
                partial += dot(low0, k0);
                partial += dot(low1, k1);
                partial += dot(low2, k2);
                partial += dot(low3, k3);
                if (lane < rope_vecs) {
                    partial += dot(qrope, rope_row[lane]);
                }
            }
            const float sum = simd_sum(partial);
            const float score =
                (valid_head && valid_row) ? sum * args.scale : -FLT_MAX / 2.0f;
            if (valid_head && valid_row) {
                if (score > M) {
                    const float old_scale = exp(M - score);
                    o0 = o0 * old_scale + k0;
                    o1 = o1 * old_scale + k1;
                    o2 = o2 * old_scale + k2;
                    o3 = o3 * old_scale + k3;
                    S = S * old_scale + 1.0f;
                    M = score;
                } else {
                    const float row_scale = exp(score - M);
                    o0 += k0 * row_scale;
                    o1 += k1 * row_scale;
                    o2 += k2 * row_scale;
                    o3 += k3 * row_scale;
                    S += row_scale;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_head) {
        device float4 *out4 =
            (device float4 *)(partial_lora +
                (((uint64_t)tok * args.n_blocks + block) * args.n_head + head) *
                    args.kv_lora_dim * sizeof(float));
        out4[lane + 0u] = o0;
        out4[lane + 32u] = o1;
        out4[lane + 64u] = o2;
        out4[lane + 96u] = o3;
        if (lane == 0u) {
            device float *ms =
                (device float *)(partial_ms +
                    (((uint64_t)tok * args.n_blocks + block) * args.n_head + head) * 2u * sizeof(float));
            ms[0] = M;
            ms[1] = S;
        }
    }
}

/* layer: own: GLM's absorbed MLA attention over its latent cache */
template <bool assume_valid_rows, bool assume_valid_heads>
kernel void kernel_glm_attention_indexed_decode_split_group8_partial_impl(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const uint32_t *selected,
        device char *partial_lora,
        device char *partial_ms,
        threadgroup half4 *scratch [[threadgroup(0)]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    glm_attention_indexed_decode_split_group8_partial_body<assume_valid_rows, assume_valid_heads>(
            args, q, qk_low, kv_lora_cache, k_rope_cache, selected, partial_lora, partial_ms, scratch, tid_u, lane_u,
            sg_u, tgpig);
}

typedef decltype(kernel_glm_attention_indexed_decode_split_group8_partial_impl<false, false>)
        glm_attention_indexed_decode_split_group8_partial_t;

template [[host_name("kernel_glm_attention_indexed_decode_split_group8_partial")]]
kernel glm_attention_indexed_decode_split_group8_partial_t
kernel_glm_attention_indexed_decode_split_group8_partial_impl<false, false>;

template [[host_name("kernel_glm_attention_indexed_decode_split_group8_partial_valid_fullheads")]]
kernel glm_attention_indexed_decode_split_group8_partial_t
kernel_glm_attention_indexed_decode_split_group8_partial_impl<true, true>;

#ifdef DS4_METAL_HAS_TENSOR
static inline float4 glm_cache_load_rotated_rope_quad_f16_precomp(
        device const char *base,
        uint64_t           rope_base,
        uint               r,
        uint               row,
        float              inv_freq0,
        float              inv_freq1,
        float              freq_scale,
        float              ext_factor,
        float              attn_factor,
        float              corr0,
        float              corr1) {
    const half4 xh = *(device const half4 *)((device const half *)base + rope_base + r);
    const float4 xf = float4(xh);
    float c0, s0, c1, s1;
    if (ext_factor == 0.0f) {
        const float th0 = (float)row * inv_freq0 * freq_scale;
        const float th1 = (float)row * inv_freq1 * freq_scale;
        s0 = sincos(th0, c0);
        s1 = sincos(th1, c1);
        c0 *= attn_factor; s0 *= attn_factor;
        c1 *= attn_factor; s1 *= attn_factor;
    } else {
        float corr_dims[2] = {corr0, corr1};
        rope_yarn((float)row * inv_freq0, freq_scale, corr_dims, (int)r, ext_factor, attn_factor, &c0, &s0);
        rope_yarn((float)row * inv_freq1, freq_scale, corr_dims, (int)(r + 2u), ext_factor, attn_factor, &c1, &s1);
    }
    return float4(xf.x * c0 - xf.y * s0, xf.x * s0 + xf.y * c0,
                  xf.z * c1 - xf.w * s1, xf.z * s1 + xf.w * c1);
}

template <bool HALF_GROUP>
struct glm_split_nax_tg_t {
    float S_red[8][(HALF_GROUP ? 8u : 16u) * 32u];
    half  Kr[32 * 64];
    half  Qr[(HALF_GROUP ? 8u : 16u) * 64u];
    half  P_tg[(HALF_GROUP ? 8u : 16u) * 32u];
    float C_tg[16];
    uint  krow[32];
    float inv_freq[32];
};

template <bool HALF_GROUP>
static __attribute__((noinline)) void glm_attention_indexed_decode_split_partial_nax_body(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const uint32_t *selected,
        device char *partial_lora,
        device char *partial_ms,
        threadgroup glm_split_nax_tg_t<HALF_GROUP> &tg,
        ushort tid_u,
        ushort lane_u,
        ushort sg_u,
        uint3 tgpig) {
    const uint tid = (uint)tid_u;
    const uint lane = (uint)lane_u;
    const uint sg = (uint)sg_u;
    const uint head0 = args.head_base + tgpig.x * (HALF_GROUP ? 8u : 16u);
    const uint block = tgpig.y;
    const uint tok = tgpig.z;
    if (tok >= max(args.n_tokens, 1u) ||
        args.n_selected == 0u ||
        args.cache_f16 == 0u ||
        args.kv_lora_dim != 512u ||
        (args.qk_rope != 64u && args.qk_rope != 0u) ||
        args.block_rows == 0u ||
        block >= args.n_blocks) {
        return;
    }
    const uint n_selected = args.n_selected + tok * args.row_selected_step;
    if (args.row_selected_step != 0u && block >= (n_selected + args.block_rows - 1u) / args.block_rows) return;
    selected += (uint64_t)tok * args.sel_stride;

    const short2 fc = ds4_core_frag_coord(lane);
    const uint r0 = (uint)fc.y, r1 = r0 + 8u, fn = (uint)fc.x;
    const uint d_sg = sg * 64u;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint64_t th0 = (uint64_t)tok * args.n_head + head0 + r0;
    const uint64_t th1 = (uint64_t)tok * args.n_head + head0 + (HALF_GROUP ? r0 : r1);
    device const float *low_p0 = (device const float *)qk_low + th0 * 512u + d_sg + fn;
    device const float *low_p1 = (device const float *)qk_low + th1 * 512u + d_sg + fn;

    vec<half, 8> q_reg[4];
    FOR_UNROLL (uint u = 0u; u < 4u; u++) {
        const half4 qa0 = half4(*(device const float4 *)(low_p0 + u * 16u));
        const half4 qa1 = HALF_GROUP ? half4(0.0h) : half4(*(device const float4 *)(low_p1 + u * 16u));
        FOR_UNROLL (short j = 0; j < 4; j++) {
            q_reg[u][j] = qa0[j];
            q_reg[u][4 + j] = qa1[j];
        }
    }

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f && args.qk_rope != 0u) {
        rope_yarn_corr_dims((int)args.qk_rope, (int)args.n_ctx_orig,
                            args.freq_base, args.beta_fast, args.beta_slow, corr_dims);
    }

    constexpr uint H_ROWS = HALF_GROUP ? 8u : 16u;
    threadgroup float (*S_red)[H_ROWS * 32u] = tg.S_red;
    threadgroup half  *Kr = tg.Kr;
    threadgroup half  *Qr = tg.Qr;
    threadgroup half  *P_tg = tg.P_tg;
    threadgroup float *C_tg = tg.C_tg;
    threadgroup uint  *krow = tg.krow;
    threadgroup float *inv_freq = tg.inv_freq;

    if (args.qk_rope == 64u) {
        if (tid < 32u) {
            const float r = (float)(tid * 2u);
#ifdef DS4_METAL_ROPE_EXP2_LOG2
            inv_freq[tid] = exp2((-1.0f / 64.0f) * r * log2(args.freq_base));
#else
            inv_freq[tid] = pow(args.freq_base, (-1.0f / 64.0f) * r);
#endif
        }
        if (tid < H_ROWS * 16u) {
            const uint hh = tid >> 4u;
            const uint vv = (tid & 15u) * 4u;
            device const float *qp = (device const float *)q +
                ((uint64_t)tok * args.n_head + head0 + hh) * qk_dim + args.qk_nope + vv;
            *(threadgroup half4 *)(Qr + hh * 64u + vv) = half4(*(device const float4 *)qp);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    vec<float, 8> O[2][2];
    FOR_UNROLL (short nc = 0; nc < 2; nc++) { O[nc][0] = 0.0f; O[nc][1] = 0.0f; }
    float m0 = -FLT_MAX / 2.0f, m1 = -FLT_MAX / 2.0f;
    float s0 = 0.0f, s1 = 0.0f;

    device const half *kv_base = (device const half *)kv_lora_cache;
    const uint block_start = block * args.block_rows;
    const uint block_end = min(n_selected, block_start + args.block_rows);

    for (uint base = block_start; base < block_end; base += 32u) {
        const uint rows = min(32u, block_end - base);
        if (tid < 32u) {
            const uint row = tid < rows ? selected[base + tid] : 0xffffffffu;
            krow[tid] = row < args.cache_cap ? row : 0xffffffffu;
        }
        if (args.qk_rope == 64u) {
            for (uint off = tid; off < rows * 16u; off += 256u) {
                const uint rr = off >> 4u;
                const uint vv = off & 15u;
                const uint r = vv * 4u;
                const uint row = selected[base + rr];
                if (row < args.cache_cap) {
                    const float4 y = glm_cache_load_rotated_rope_quad_f16_precomp(
                        k_rope_cache, (uint64_t)row * 64u, r, row,
                        inv_freq[vv * 2u], inv_freq[vv * 2u + 1u],
                        args.freq_scale, args.ext_factor, args.attn_factor,
                        corr_dims[0], corr_dims[1]);
                    *(threadgroup half4 *)(Kr + rr * 64u + r) = half4(y);
                } else {
                    *(threadgroup half4 *)(Kr + rr * 64u + r) = half4(0.0h);
                }
            }
            for (uint off = rows * 16u + tid; off < 32u * 16u; off += 256u) {
                const uint rr = off >> 4u;
                const uint r = (off & 15u) * 4u;
                *(threadgroup half4 *)(Kr + rr * 64u + r) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> S0 = 0.0f, S1 = 0.0f;
        const uint pk00 = krow[r0], pk01 = krow[r1];
        const uint pk10 = krow[16u + r0], pk11 = krow[16u + r1];
        device const half *k00 = kv_base + (uint64_t)(pk00 < args.cache_cap ? pk00 : 0u) * 512u + d_sg + fn;
        device const half *k01 = kv_base + (uint64_t)(pk01 < args.cache_cap ? pk01 : 0u) * 512u + d_sg + fn;
        device const half *k10 = kv_base + (uint64_t)(pk10 < args.cache_cap ? pk10 : 0u) * 512u + d_sg + fn;
        device const half *k11 = kv_base + (uint64_t)(pk11 < args.cache_cap ? pk11 : 0u) * 512u + d_sg + fn;
        FOR_UNROLL (uint u = 0u; u < 4u; u++) {
            const uint d = u * 16u;
            const half4 kb00 = *(device const half4 *)(k00 + d);
            const half4 kb01 = *(device const half4 *)(k01 + d);
            const half4 kb10 = *(device const half4 *)(k10 + d);
            const half4 kb11 = *(device const half4 *)(k11 + d);
            vec<half, 8> b0, b1;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                b0[j] = kb00[j]; b0[4 + j] = kb01[j];
                b1[j] = kb10[j]; b1[4 + j] = kb11[j];
            }
            ds4_core_frag_mma_t<true>(S0, S1, q_reg[u], b0, b1);
        }
        if (args.qk_rope == 64u && sg == 0u) {
            FOR_UNROLL (uint u = 0u; u < 4u; u++) {
                const uint d = u * 16u;
                const half4 ra0 = *(threadgroup const half4 *)(Qr + r0 * 64u + d + fn);
                const half4 ra1 = HALF_GROUP ? half4(0.0h) : *(threadgroup const half4 *)(Qr + r1 * 64u + d + fn);
                const half4 kb00 = *(threadgroup const half4 *)(Kr + r0 * 64u + d + fn);
                const half4 kb01 = *(threadgroup const half4 *)(Kr + r1 * 64u + d + fn);
                const half4 kb10 = *(threadgroup const half4 *)(Kr + (16u + r0) * 64u + d + fn);
                const half4 kb11 = *(threadgroup const half4 *)(Kr + (16u + r1) * 64u + d + fn);
                vec<half, 8> qa, b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    qa[j] = ra0[j]; qa[4 + j] = ra1[j];
                    b0[j] = kb00[j]; b0[4 + j] = kb01[j];
                    b1[j] = kb10[j]; b1[4 + j] = kb11[j];
                }
                ds4_core_frag_mma_t<true>(S0, S1, qa, b0, b1);
            }
        }
        *(threadgroup float4 *)(&S_red[sg][r0 * 32u + fn]) = float4(S0[0], S0[1], S0[2], S0[3]);
        *(threadgroup float4 *)(&S_red[sg][r0 * 32u + 16u + fn]) = float4(S1[0], S1[1], S1[2], S1[3]);
        if (!HALF_GROUP) {
            *(threadgroup float4 *)(&S_red[sg][r1 * 32u + fn]) = float4(S0[4], S0[5], S0[6], S0[7]);
            *(threadgroup float4 *)(&S_red[sg][r1 * 32u + 16u + fn]) = float4(S1[4], S1[5], S1[6], S1[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float4 t00 = float4(0.0f), t10 = float4(0.0f);
            float4 t01 = float4(0.0f), t11 = float4(0.0f);
            FOR_UNROLL (uint ksg = 0u; ksg < 8u; ksg++) {
                t00 += *(threadgroup float4 *)(&S_red[ksg][r0 * 32u + fn]);
                t10 += *(threadgroup float4 *)(&S_red[ksg][r0 * 32u + 16u + fn]);
                if (!HALF_GROUP) {
                    t01 += *(threadgroup float4 *)(&S_red[ksg][r1 * 32u + fn]);
                    t11 += *(threadgroup float4 *)(&S_red[ksg][r1 * 32u + 16u + fn]);
                }
            }
            t00 *= args.scale; t10 *= args.scale;
            if (!HALF_GROUP) { t01 *= args.scale; t11 *= args.scale; }

            float mx0 = -FLT_MAX / 2.0f, mx1 = -FLT_MAX / 2.0f;
            bool v0_m[4], v1_m[4];
            FOR_UNROLL (short j = 0; j < 4; j++) {
                v0_m[j] = krow[fn + (uint)j] < args.cache_cap;
                v1_m[j] = krow[16u + fn + (uint)j] < args.cache_cap;
                if (!v0_m[j]) { t00[j] = -FLT_MAX / 2.0f; t01[j] = -FLT_MAX / 2.0f; }
                if (!v1_m[j]) { t10[j] = -FLT_MAX / 2.0f; t11[j] = -FLT_MAX / 2.0f; }
                mx0 = max(mx0, max(t00[j], t10[j]));
                if (!HALF_GROUP) mx1 = max(mx1, max(t01[j], t11[j]));
            }
            mx0 = max(mx0, simd_shuffle_xor(mx0, 1)); mx0 = max(mx0, simd_shuffle_xor(mx0, 8));
            const float n0 = max(m0, mx0);
            const float c0 = (s0 > 0.0f && n0 > -1.0e30f) ? exp(m0 - n0) : 0.0f;
            float n1 = m1, c1 = 0.0f;
            if (!HALF_GROUP) {
                mx1 = max(mx1, simd_shuffle_xor(mx1, 1)); mx1 = max(mx1, simd_shuffle_xor(mx1, 8));
                n1 = max(m1, mx1);
                c1 = (s1 > 0.0f && n1 > -1.0e30f) ? exp(m1 - n1) : 0.0f;
            }

            float ps0 = 0.0f, ps1 = 0.0f;
            half4 ph00, ph01, ph10, ph11;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const float p00 = v0_m[j] ? exp(t00[j] - n0) : 0.0f;
                const float p10 = v1_m[j] ? exp(t10[j] - n0) : 0.0f;
                ps0 += p00 + p10;
                ph00[j] = half(p00); ph10[j] = half(p10);
                if (!HALF_GROUP) {
                    const float p01 = v0_m[j] ? exp(t01[j] - n1) : 0.0f;
                    const float p11 = v1_m[j] ? exp(t11[j] - n1) : 0.0f;
                    ps1 += p01 + p11;
                    ph01[j] = half(p01); ph11[j] = half(p11);
                }
            }
            ps0 += simd_shuffle_xor(ps0, 1); ps0 += simd_shuffle_xor(ps0, 8);
            s0 = s0 * c0 + ps0;
            m0 = n0;
            *(threadgroup half4 *)(P_tg + r0 * 32u + fn) = ph00;
            *(threadgroup half4 *)(P_tg + r0 * 32u + 16u + fn) = ph10;
            if ((lane & 9u) == 0u) C_tg[r0] = c0;
            if (!HALF_GROUP) {
                ps1 += simd_shuffle_xor(ps1, 1); ps1 += simd_shuffle_xor(ps1, 8);
                s1 = s1 * c1 + ps1;
                m1 = n1;
                *(threadgroup half4 *)(P_tg + r1 * 32u + fn) = ph01;
                *(threadgroup half4 *)(P_tg + r1 * 32u + 16u + fn) = ph11;
                if ((lane & 9u) == 0u) C_tg[r1] = c1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float c0 = C_tg[r0];
        const float c1 = HALF_GROUP ? 0.0f : C_tg[r1];
        FOR_UNROLL (short nc = 0; nc < 2; nc++) {
            FOR_UNROLL (short f = 0; f < 2; f++) {
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    O[nc][f][j] *= c0;
                    if (!HALF_GROUP) O[nc][f][4 + j] *= c1;
                }
            }
        }

        FOR_UNROLL (uint kk = 0u; kk < 32u; kk += 16u) {
            const half4 pa0 = *(threadgroup const half4 *)(P_tg + r0 * 32u + kk + fn);
            const half4 pa1 = HALF_GROUP ? half4(0.0h) : *(threadgroup const half4 *)(P_tg + r1 * 32u + kk + fn);
            vec<half, 8> a;
            FOR_UNROLL (short j = 0; j < 4; j++) { a[j] = pa0[j]; a[4 + j] = pa1[j]; }
            const uint pv0 = krow[kk + r0], pv1 = krow[kk + r1];
            const bool v0_ok = pv0 < args.cache_cap, v1_ok = pv1 < args.cache_cap;
            device const half *v0 = kv_base + (uint64_t)(v0_ok ? pv0 : 0u) * 512u + d_sg + fn;
            device const half *v1 = kv_base + (uint64_t)(v1_ok ? pv1 : 0u) * 512u + d_sg + fn;
            FOR_UNROLL (uint nc = 0u; nc < 2u; nc++) {
                const half4 va0 = v0_ok ? *(device const half4 *)(v0 + nc * 32u) : half4(0.0h);
                const half4 vb0 = v1_ok ? *(device const half4 *)(v1 + nc * 32u) : half4(0.0h);
                const half4 va1 = v0_ok ? *(device const half4 *)(v0 + nc * 32u + 16u) : half4(0.0h);
                const half4 vb1 = v1_ok ? *(device const half4 *)(v1 + nc * 32u + 16u) : half4(0.0h);
                vec<half, 8> b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    b0[j] = va0[j]; b0[4 + j] = vb0[j];
                    b1[j] = va1[j]; b1[4 + j] = vb1[j];
                }
                ds4_core_frag_mma_t<false>(O[nc][0], O[nc][1], a, b0, b1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint64_t out_b0 = (((uint64_t)tok * args.n_blocks + block) * args.n_head + head0 + r0) * 512u + d_sg;
    const uint64_t out_b1 = (((uint64_t)tok * args.n_blocks + block) * args.n_head + head0 + r1) * 512u + d_sg;
    device float *pl = (device float *)partial_lora;
    FOR_UNROLL (uint nc = 0u; nc < 2u; nc++) {
        FOR_UNROLL (uint f = 0u; f < 2u; f++) {
            const uint col = nc * 32u + f * 16u + fn;
            *(device float4 *)(pl + out_b0 + col) = float4(O[nc][f][0], O[nc][f][1], O[nc][f][2], O[nc][f][3]);
            if (!HALF_GROUP) {
                *(device float4 *)(pl + out_b1 + col) = float4(O[nc][f][4], O[nc][f][5], O[nc][f][6], O[nc][f][7]);
            }
        }
    }
    if (sg == 0u && (lane & 9u) == 0u) {
        device float *ms0 = (device float *)partial_ms +
            (((uint64_t)tok * args.n_blocks + block) * args.n_head + head0 + r0) * 2u;
        ms0[0] = m0;
        ms0[1] = s0;
        if (!HALF_GROUP) {
            device float *ms1 = (device float *)partial_ms +
                (((uint64_t)tok * args.n_blocks + block) * args.n_head + head0 + r1) * 2u;
            ms1[0] = m1;
            ms1[1] = s1;
        }
    }
}

/* layer: own: GLM's absorbed MLA attention over its latent cache on NAX tensor units */
template <bool HALF_GROUP>
kernel void kernel_glm_attention_indexed_decode_split_partial_nax_impl(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const uint32_t *selected,
        device char *partial_lora,
        device char *partial_ms,
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    threadgroup glm_split_nax_tg_t<HALF_GROUP> tg;
    glm_attention_indexed_decode_split_partial_nax_body<HALF_GROUP>(
        args, q, qk_low, kv_lora_cache, k_rope_cache, selected, partial_lora, partial_ms,
        tg, tid_u, lane_u, sg_u, tgpig);
}

typedef decltype(kernel_glm_attention_indexed_decode_split_partial_nax_impl<false>)
        glm_attention_indexed_decode_split_partial_nax_t;

template [[host_name("kernel_glm_attention_indexed_decode_split_group16_partial_nax")]]
kernel glm_attention_indexed_decode_split_partial_nax_t
kernel_glm_attention_indexed_decode_split_partial_nax_impl<false>;

template [[host_name("kernel_glm_attention_indexed_decode_split_group8_partial_nax")]]
kernel glm_attention_indexed_decode_split_partial_nax_t
kernel_glm_attention_indexed_decode_split_partial_nax_impl<true>;

/* layer: own: GLM's absorbed MLA attention on NAX tensor units, each row its own session's cache */
template <bool HALF_GROUP>
kernel void kernel_glm_attention_indexed_decode_split_partial_nax_sessions_impl(
        constant ds4_metal_args_glm_attention_indexed_decode_split *rows,
        constant ulong *q_rows,
        constant ulong *low_rows,
        constant ulong *kv_rows,
        constant ulong *rope_rows,
        constant ulong *selected_rows,
        constant ulong *partial_lora_rows,
        constant ulong *partial_ms_rows,
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    threadgroup glm_split_nax_tg_t<HALF_GROUP> tg;
    const uint z = tgpig.z;
    glm_attention_indexed_decode_split_partial_nax_body<HALF_GROUP>(
        rows[z], core_row_bytes(q_rows, z), core_row_bytes(low_rows, z), core_row_bytes(kv_rows, z),
        core_row_bytes(rope_rows, z), reinterpret_cast<device const uint32_t *>(core_row_bytes(selected_rows, z)),
        core_row_bytes(partial_lora_rows, z), core_row_bytes(partial_ms_rows, z),
        tg, tid_u, lane_u, sg_u, uint3(tgpig.x, tgpig.y, 0u));
}

typedef decltype(kernel_glm_attention_indexed_decode_split_partial_nax_sessions_impl<false>)
        glm_attention_indexed_decode_split_partial_nax_sessions_t;

template [[host_name("kernel_glm_attention_indexed_decode_split_group16_partial_nax_sessions")]]
kernel glm_attention_indexed_decode_split_partial_nax_sessions_t
kernel_glm_attention_indexed_decode_split_partial_nax_sessions_impl<false>;

template [[host_name("kernel_glm_attention_indexed_decode_split_group8_partial_nax_sessions")]]
kernel glm_attention_indexed_decode_split_partial_nax_sessions_t
kernel_glm_attention_indexed_decode_split_partial_nax_sessions_impl<true>;
#endif

/* layer: own: GLM's absorbed MLA attention over its latent cache, each row its own session's cache and partial sums */
template <bool assume_valid_rows, bool assume_valid_heads>
kernel void kernel_glm_attention_indexed_decode_split_group8_partial_sessions_impl(
        constant ds4_metal_args_glm_attention_indexed_decode_split *rows,
        constant ulong *q_rows,
        constant ulong *low_rows,
        constant ulong *kv_rows,
        constant ulong *rope_rows,
        constant ulong *selected_rows,
        constant ulong *partial_lora_rows,
        constant ulong *partial_ms_rows,
        threadgroup half4 *scratch [[threadgroup(0)]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint z = tgpig.z;
    glm_attention_indexed_decode_split_group8_partial_body<assume_valid_rows, assume_valid_heads>(
            rows[z], core_row_bytes(q_rows, z), core_row_bytes(low_rows, z), core_row_bytes(kv_rows, z),
            core_row_bytes(rope_rows, z), reinterpret_cast<device const uint32_t *>(core_row_bytes(selected_rows, z)),
            core_row_bytes(partial_lora_rows, z), core_row_bytes(partial_ms_rows, z), scratch, tid_u, lane_u, sg_u,
            uint3(tgpig.x, tgpig.y, 0u));
}

typedef decltype(kernel_glm_attention_indexed_decode_split_group8_partial_sessions_impl<false, false>)
        glm_attention_indexed_decode_split_group8_partial_sessions_t;

template [[host_name("kernel_glm_attention_indexed_decode_split_group8_partial_sessions")]]
kernel glm_attention_indexed_decode_split_group8_partial_sessions_t
kernel_glm_attention_indexed_decode_split_group8_partial_sessions_impl<false, false>;

template [[host_name("kernel_glm_attention_indexed_decode_split_group8_partial_valid_fullheads_sessions")]]
kernel glm_attention_indexed_decode_split_group8_partial_sessions_t
kernel_glm_attention_indexed_decode_split_group8_partial_sessions_impl<true, true>;

static inline void glm_attention_store_lora(
        device char *dst,
        uint64_t float_offset,
        uint kv_lora_dim,
        threadgroup const float *lora_sum,
        uint tid,
        uint nth) {
    device float *out = (device float *)(dst + float_offset * sizeof(float));
    for (uint j = tid; j < kv_lora_dim; j += nth) out[j] = lora_sum[j];
}

static inline float glm_split_reduce_ms_sg(
        device const char *partial_ms,
        uint64_t part0,
        uint n_head,
        uint head,
        uint n_blocks,
        ushort lane,
        threadgroup float *block_scale) {
    float m0 = -FLT_MAX / 2.0f;
    float s0 = 0.0f;
    if ((uint)lane < n_blocks) {
        device const float *ms =
            (device const float *)(partial_ms +
                ((part0 + (uint)lane) * n_head + head) * 2u * sizeof(float));
        s0 = ms[1];
        m0 = s0 > 0.0f ? ms[0] : -FLT_MAX / 2.0f;
    }
    if (n_blocks <= 32u) {
        const float max_m = simd_max(m0);
        float d0 = 0.0f;
        if ((uint)lane < n_blocks) {
            const float e0 = s0 > 0.0f ? exp(m0 - max_m) : 0.0f;
            block_scale[lane] = e0;
            d0 = s0 * e0;
        }
        return max(simd_sum(d0), 1.0e-20f);
    }
    const uint b1 = (uint)lane + 32u;
    float m1 = -FLT_MAX / 2.0f;
    float s1 = 0.0f;
    if (b1 < n_blocks) {
        device const float *ms =
            (device const float *)(partial_ms +
                ((part0 + b1) * n_head + head) * 2u * sizeof(float));
        s1 = ms[1];
        m1 = s1 > 0.0f ? ms[0] : -FLT_MAX / 2.0f;
    }
    const float max_m = simd_max(max(m0, m1));
    const float e0 = s0 > 0.0f ? exp(m0 - max_m) : 0.0f;
    block_scale[lane] = e0;
    float d1 = 0.0f;
    if (b1 < n_blocks) {
        const float e1 = s1 > 0.0f ? exp(m1 - max_m) : 0.0f;
        block_scale[b1] = e1;
        d1 = s1 * e1;
    }
    return max(simd_sum(s0 * e0 + d1), 1.0e-20f);
}

template<uint FIXED_BLOCKS, bool LORA_OUT>
static __attribute__((noinline)) void kernel_glm_attention_indexed_decode_split_group8_reduce_impl(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *partial_lora,
        device const char *partial_ms,
        device const char *value_weight,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint d_tiles) {
    const uint head = args.head_base + tgpig.x;
    const uint tok = tgpig.y;
    const uint row_blocks = args.row_selected_step != 0u && args.block_rows != 0u ?
        (args.n_selected + tok * args.row_selected_step + args.block_rows - 1u) / args.block_rows : args.n_blocks;
    const uint n_blocks = FIXED_BLOCKS != 0u ? FIXED_BLOCKS : row_blocks;
    const uint64_t part0 = (uint64_t)tok * args.n_blocks;
    if (head >= args.n_head ||
        args.n_selected == 0u ||
        args.kv_lora_dim != 512u ||
        n_blocks == 0u ||
        n_blocks > 64u ||
        tok >= max(args.n_tokens, 1u) ||
        (FIXED_BLOCKS != 0u && args.n_blocks != FIXED_BLOCKS)) {
        return;
    }

    const uint nth = ntg_u.x;
    threadgroup float *red = scratch;
    threadgroup float *block_scale = scratch + 256u;
    threadgroup float *lora_sum = scratch + 320u;

    if (tid < 32u) {
        const float d = glm_split_reduce_ms_sg(
            partial_ms, part0, args.n_head, head, n_blocks, (ushort)tid, block_scale);
        if (tid == 0u) red[0] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float denom = red[0];

    constexpr uint kv_vecs = 128u;
    const uint64_t block_stride4 = (uint64_t)args.n_head * kv_vecs;
    device const float4 *src_base =
        (device const float4 *)partial_lora +
        (part0 * args.n_head + head) * kv_vecs;
    if (LORA_OUT) {
        device float4 *out4 =
            (device float4 *)(heads + ((uint64_t)tok * args.n_head + head) * args.kv_lora_dim * sizeof(float));
        for (uint j4 = tid; j4 < kv_vecs; j4 += nth) {
            float4 acc = float4(0.0f);
            device const float4 *src = src_base + j4;
            for (uint b = 0u; b < n_blocks; b++, src += block_stride4) {
                acc += (*src) * block_scale[b];
            }
            out4[j4] = acc / denom;
        }
        return;
    }

    threadgroup float4 *lora_sum4 = (threadgroup float4 *)lora_sum;
    for (uint j4 = tid; j4 < kv_vecs; j4 += nth) {
        float4 acc = float4(0.0f);
        device const float4 *src = src_base + j4;
        for (uint b = 0u; b < n_blocks; b++, src += block_stride4) {
            acc += (*src) * block_scale[b];
        }
        lora_sum4[j4] = acc / denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out =
        (device float *)(heads + ((uint64_t)tok * args.n_head + head) * args.value_dim * sizeof(float));
    const uint dt = max(d_tiles, 1u);
    const uint d_span = (args.value_dim + dt - 1u) / dt;
    const uint d_begin = tgpig.z * d_span;
    const uint d_end = min(args.value_dim, d_begin + d_span);
    if (d_begin >= d_end) return;
    if (args.value_type == DS4_METAL_GGUF_Q8_0) {
        const uint vp_sg = tid >> 5u;
        const uint vp_lane = tid & 31u;
        const uint vp_nsg = nth >> 5u;
        const uint ix = vp_lane >> 2u;
        const uint il = vp_lane & 3u;
        threadgroup const float4 *x0p = (threadgroup const float4 *)(lora_sum + (ix << 5u) + (il << 3u));
        threadgroup const float4 *x1p = (threadgroup const float4 *)(lora_sum + ((ix + 8u) << 5u) + (il << 3u));
        const float4 x00 = x0p[0], x01 = x0p[1];
        const float4 x10 = x1p[0], x11 = x1p[1];
        for (uint d = d_begin + vp_sg; d < d_end; d += vp_nsg) {
            device const block_q8_0 *xb =
                (device const block_q8_0 *)(value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes);
            float4 q0, q1;
            float s0, s1;
            float part = 0.0f;
            glm_q8_0_lane_load_halfblock(xb + ix, il, q0, q1, s0);
            part += glm_q8_0_lane_halfblock_dot_f32(q0, q1, s0, x00, x01);
            glm_q8_0_lane_load_halfblock(xb + (ix + 8u), il, q0, q1, s1);
            part += glm_q8_0_lane_halfblock_dot_f32(q0, q1, s1, x10, x11);
            const float sum = simd_sum(part);
            if (vp_lane == 0u) {
                out[d] = sum;
            }
        }
    } else if (args.value_type == DS4_METAL_GGUF_Q4_K &&
        (args.kv_lora_dim & 255u) == 0u) {
        const uint vp_sg = tid >> 5u;
        const uint vp_lane = tid & 31u;
        const uint vp_nsg = nth >> 5u;
        for (uint d = d_begin + vp_sg; d < d_end; d += vp_nsg) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            const float part = glm_q4_K_dot_row_lane_f32(row, lora_sum,
                                                         args.kv_lora_dim,
                                                         (ushort)vp_lane);
            const float sum = simd_sum(part);
            if (vp_lane == 0u) {
                out[d] = sum;
            }
        }
    } else {
        for (uint d = d_begin + tid; d < d_end; d += nth) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            out[d] = glm_quant_dot_row_tg_f32(args.value_type, row, lora_sum, args.kv_lora_dim);
        }
    }
}

template<uint FIXED_BLOCKS>
static __attribute__((noinline)) void kernel_glm_attention_indexed_decode_split_group8_reduce_mtok_impl(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *partial_lora,
        device const char *partial_ms,
        device const char *value_weight,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint d_tiles) {
    const uint head = args.head_base + tgpig.x;
    const uint n_tokens = max(args.n_tokens, 1u);
    if (head >= args.n_head ||
        args.n_selected == 0u ||
        args.kv_lora_dim != 512u ||
        args.n_blocks == 0u ||
        args.n_blocks > 64u ||
        n_tokens > 8u ||
        (FIXED_BLOCKS != 0u && args.n_blocks != FIXED_BLOCKS)) {
        return;
    }

    const uint nth = ntg_u.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint nsg = nth >> 5u;
    threadgroup float *denom_tg = scratch;
    threadgroup float *block_scale = scratch + 16u;
    threadgroup float *lora_sum = scratch + 16u + n_tokens * 64u;

    for (uint tok = sg; tok < n_tokens; tok += nsg) {
        const uint tok_blocks = FIXED_BLOCKS != 0u ? FIXED_BLOCKS :
            (args.row_selected_step != 0u && args.block_rows != 0u ?
                (args.n_selected + tok * args.row_selected_step + args.block_rows - 1u) / args.block_rows :
                args.n_blocks);
        if (tok_blocks > 0u && tok_blocks <= 64u) {
            const float d = glm_split_reduce_ms_sg(
                partial_ms, (uint64_t)tok * args.n_blocks, args.n_head, head,
                tok_blocks, (ushort)lane, block_scale + tok * 64u);
            if (lane == 0u) denom_tg[tok] = d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint kv_vecs = 128u;
    const uint64_t block_stride4 = (uint64_t)args.n_head * kv_vecs;
    const uint total_vecs = n_tokens * kv_vecs;
    threadgroup float4 *lora_sum4 = (threadgroup float4 *)lora_sum;
    for (uint idx = tid; idx < total_vecs; idx += nth) {
        const uint tok = idx >> 7u;
        const uint j4 = idx & 127u;
        const uint tok_blocks = FIXED_BLOCKS != 0u ? FIXED_BLOCKS :
            (args.row_selected_step != 0u && args.block_rows != 0u ?
                (args.n_selected + tok * args.row_selected_step + args.block_rows - 1u) / args.block_rows :
                args.n_blocks);
        const uint64_t part0 = (uint64_t)tok * args.n_blocks;
        device const float4 *src =
            (device const float4 *)partial_lora +
            (part0 * args.n_head + head) * kv_vecs + j4;
        threadgroup const float *bs = block_scale + tok * 64u;
        float4 acc = float4(0.0f);
        for (uint b = 0u; b < tok_blocks; b++, src += block_stride4) {
            acc += (*src) * bs[b];
        }
        lora_sum4[idx] = acc / denom_tg[tok];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t head_tok_stride = (uint64_t)args.n_head * args.value_dim;
    device float *out_base = (device float *)heads + (uint64_t)head * args.value_dim;
    const uint dt = max(d_tiles, 1u);
    const uint d_span = (args.value_dim + dt - 1u) / dt;
    const uint d_begin = tgpig.z * d_span;
    const uint d_end = min(args.value_dim, d_begin + d_span);
    if (d_begin >= d_end) return;
    if (args.value_type == DS4_METAL_GGUF_Q8_0) {
        const uint ix = lane >> 2u;
        const uint il = lane & 3u;
        const uint xoff0 = (ix << 5u) + (il << 3u);
        const uint xoff1 = ((ix + 8u) << 5u) + (il << 3u);
        for (uint d = d_begin + sg; d < d_end; d += nsg) {
            device const block_q8_0 *xb =
                (device const block_q8_0 *)(value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes);
            float4 qa0, qa1, qb0, qb1;
            float s0, s1;
            glm_q8_0_lane_load_halfblock(xb + ix, il, qa0, qa1, s0);
            glm_q8_0_lane_load_halfblock(xb + (ix + 8u), il, qb0, qb1, s1);
            for (uint tok = 0u; tok < n_tokens; tok++) {
                threadgroup const float *ls = lora_sum + tok * 512u;
                threadgroup const float4 *x0p = (threadgroup const float4 *)(ls + xoff0);
                threadgroup const float4 *x1p = (threadgroup const float4 *)(ls + xoff1);
                float part = 0.0f;
                part += glm_q8_0_lane_halfblock_dot_f32(qa0, qa1, s0, x0p[0], x0p[1]);
                part += glm_q8_0_lane_halfblock_dot_f32(qb0, qb1, s1, x1p[0], x1p[1]);
                const float sum = simd_sum(part);
                if (lane == 0u) {
                    out_base[(uint64_t)tok * head_tok_stride + d] = sum;
                }
            }
        }
    } else if (args.value_type == DS4_METAL_GGUF_Q4_K) {
        for (uint d = d_begin + sg; d < d_end; d += nsg) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            float wq[16];
            FOR_UNROLL (uint b = 0u; b < 2u; b++) {
                device const char *block_base = row + (uint64_t)b * 144u;
                const float sc = (float)(*((device const half *)(block_base + 0u)));
                const float dmin = (float)(*((device const half *)(block_base + 2u)));
                device const uchar *scales = (device const uchar *)(block_base + 4u);
                device const uchar *qs = (device const uchar *)(block_base + 16u);
                FOR_UNROLL (uint g = 0u; g < 8u; g++) {
                    const uchar2 sm = ds4_dense_q4_K_scale_min((int)g, 0, scales);
                    const uint byte_off = (g >> 1u) * 32u + lane;
                    const uint shift = (g & 1u) * 4u;
                    const uint q = ((uint)qs[byte_off] >> shift) & 0x0fu;
                    wq[(b << 3u) + g] = sc * (float)sm.x * (float)q - dmin * (float)sm.y;
                }
            }
            for (uint tok = 0u; tok < n_tokens; tok++) {
                threadgroup const float *ls = lora_sum + tok * 512u;
                float part = 0.0f;
                FOR_UNROLL (uint b = 0u; b < 2u; b++) {
                    threadgroup const float *xb = ls + (b << 8u);
                    FOR_UNROLL (uint g = 0u; g < 8u; g++) {
                        part += wq[(b << 3u) + g] * xb[(g << 5u) + lane];
                    }
                }
                const float sum = simd_sum(part);
                if (lane == 0u) {
                    out_base[(uint64_t)tok * head_tok_stride + d] = sum;
                }
            }
        }
    }
}

/* layer: own: GLM's absorbed MLA attention over its latent cache */
kernel void kernel_glm_attention_indexed_decode_split_group8_reduce_mtok(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *partial_lora,
        device const char *partial_ms,
        device const char *value_weight,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 ngrid [[threadgroups_per_grid]]) {
    kernel_glm_attention_indexed_decode_split_group8_reduce_mtok_impl<0>(
            args, partial_lora, partial_ms, value_weight, heads, scratch,
            tid, ntg_u, tgpig, ngrid.z);
}

/* layer: own: GLM's absorbed MLA attention over its latent cache */
kernel void kernel_glm_attention_indexed_decode_split_group8_reduce16_mtok(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *partial_lora,
        device const char *partial_ms,
        device const char *value_weight,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 ngrid [[threadgroups_per_grid]]) {
    kernel_glm_attention_indexed_decode_split_group8_reduce_mtok_impl<16>(
            args, partial_lora, partial_ms, value_weight, heads, scratch,
            tid, ntg_u, tgpig, ngrid.z);
}

kernel void kernel_glm_attention_indexed_decode_split_group8_reduce(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *partial_lora,
        device const char *partial_ms,
        device const char *value_weight,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 ngrid [[threadgroups_per_grid]]) {
    kernel_glm_attention_indexed_decode_split_group8_reduce_impl<0, false>(
            args, partial_lora, partial_ms, value_weight, heads, scratch,
            tid, ntg_u, tgpig, ngrid.z);
}

kernel void kernel_glm_attention_indexed_decode_split_group8_reduce16(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *partial_lora,
        device const char *partial_ms,
        device const char *value_weight,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 ngrid [[threadgroups_per_grid]]) {
    kernel_glm_attention_indexed_decode_split_group8_reduce_impl<16, false>(
            args, partial_lora, partial_ms, value_weight, heads, scratch,
            tid, ntg_u, tgpig, ngrid.z);
}

/* layer: own: GLM's absorbed MLA attention over its latent cache */
kernel void kernel_glm_attention_indexed_decode_split_group8_reduce_lora(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *partial_lora,
        device const char *partial_ms,
        device const char *value_weight,
        device char *lora,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    kernel_glm_attention_indexed_decode_split_group8_reduce_impl<0, true>(
            args, partial_lora, partial_ms, value_weight, lora, scratch,
            tid, ntg_u, tgpig, 1u);
}

/* layer: own: GLM's absorbed MLA attention over its latent cache */
kernel void kernel_glm_attention_indexed_decode_split_group8_reduce16_lora(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *partial_lora,
        device const char *partial_ms,
        device const char *value_weight,
        device char *lora,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    kernel_glm_attention_indexed_decode_split_group8_reduce_impl<16, true>(
            args, partial_lora, partial_ms, value_weight, lora, scratch,
            tid, ntg_u, tgpig, 1u);
}

/* layer: own: GLM's absorbed MLA attention over its latent cache, each row its own session's partial sums */
template <uint FIXED_BLOCKS>
kernel void kernel_glm_attention_indexed_decode_split_group8_reduce_lora_sessions_impl(
        constant ds4_metal_args_glm_attention_indexed_decode_split *rows,
        constant ulong *partial_lora_rows,
        constant ulong *partial_ms_rows,
        device const char *value_weight,
        constant ulong *lora_rows,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint z = tgpig.y;
    kernel_glm_attention_indexed_decode_split_group8_reduce_impl<FIXED_BLOCKS, true>(
            rows[z], core_row_bytes(partial_lora_rows, z), core_row_bytes(partial_ms_rows, z), value_weight,
            core_row_bytes(lora_rows, z), scratch, tid, ntg_u, uint3(tgpig.x, 0u, 0u), 1u);
}

typedef decltype(kernel_glm_attention_indexed_decode_split_group8_reduce_lora_sessions_impl<0>)
        glm_attention_indexed_decode_split_group8_reduce_lora_sessions_t;

template [[host_name("kernel_glm_attention_indexed_decode_split_group8_reduce_lora_sessions")]]
kernel glm_attention_indexed_decode_split_group8_reduce_lora_sessions_t
kernel_glm_attention_indexed_decode_split_group8_reduce_lora_sessions_impl<0>;

template [[host_name("kernel_glm_attention_indexed_decode_split_group8_reduce16_lora_sessions")]]
kernel glm_attention_indexed_decode_split_group8_reduce_lora_sessions_t
kernel_glm_attention_indexed_decode_split_group8_reduce_lora_sessions_impl<16>;

template <bool LORA_OUT>
static __attribute__((noinline)) void glm_attention_indexed_decode_body(
        constant ds4_metal_args_glm_attention_indexed_decode & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const char *value_weight,
        device const uint32_t *selected,
        device char *heads,
        threadgroup float *scratch,
        uint tid,
        ushort3 ntg_u,
        uint3 tgpig) {
    const uint head = tgpig.x;
    const uint qrow = tgpig.y;
    const uint n_selected = args.n_selected + qrow * args.row_selected_step;
    if (head >= args.n_head || n_selected == 0u) return;
    const uint nth = ntg_u.x;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    threadgroup float *red = scratch;
    threadgroup float *scores = scratch + 256u;
    threadgroup float *lora_sum = scores + n_selected;

    device const float *qh =
        (device const float *)(q + ((uint64_t)qrow * args.q_row_floats + (uint64_t)head * qk_dim) * sizeof(float));
    device const float *low =
        (device const float *)(qk_low + ((uint64_t)qrow * args.low_row_floats +
                                  (uint64_t)head * args.kv_lora_dim) * sizeof(float));

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }

    if (args.cache_f16 != 0u) {
        float local_max = -INFINITY;
        for (uint s = tid; s < n_selected; s += nth) {
            const uint row = selected[s];
            float score = -INFINITY;
            if (row < args.cache_cap) {
                float dotv = 0.0f;
                const uint64_t lora_base = (uint64_t)row * args.kv_lora_dim;
                uint j = 0;
                for (; j + 3u < args.kv_lora_dim; j += 4u) {
                    device const half4 *kv4 =
                        (device const half4 *)((device const half *)kv_lora_cache + lora_base + j);
                    device const float4 *low4 =
                        (device const float4 *)(low + j);
                    const float4 kv = (float4)(*kv4);
                    const float4 qv = *low4;
                    dotv += qv.x * kv.x + qv.y * kv.y +
                            qv.z * kv.z + qv.w * kv.w;
                }
                if (j < args.kv_lora_dim) {
                    for (; j < args.kv_lora_dim; j++) {
                        const float kv = glm_cache_load_f16_only(kv_lora_cache,
                                                                 lora_base + j);
                        dotv += low[j] * kv;
                    }
                }
                const uint64_t rope_base = (uint64_t)row * args.qk_rope;
                for (uint r = 0; r < args.qk_rope; r += 2u) {
                    const float2 y = glm_cache_load_rotated_rope_pair_f16_only(k_rope_cache,
                                                                                rope_base,
                                                                                r,
                                                                                row,
                                                                                args.qk_rope,
                                                                                args.freq_base,
                                                                                args.freq_scale,
                                                                                args.ext_factor,
                                                                                args.attn_factor,
                                                                                corr_dims[0],
                                                                                corr_dims[1]);
                    dotv += qh[args.qk_nope + r] * y.x +
                            qh[args.qk_nope + r + 1u] * y.y;
                }
                score = dotv * args.scale;
            }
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
        for (uint s = tid; s < n_selected; s += nth) {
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

        for (uint j0 = tid * 2u; j0 < args.kv_lora_dim; j0 += nth * 2u) {
            const uint j1 = j0 + 1u;
            const bool use_j1 = j1 < args.kv_lora_dim;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (uint s = 0; s < n_selected; s++) {
                const uint row = selected[s];
                if (row < args.cache_cap) {
                    const uint64_t row_base = (uint64_t)row * args.kv_lora_dim;
                    const float w = scores[s];
                    if (use_j1) {
                        device const half2 *kv2 =
                            (device const half2 *)((device const half *)kv_lora_cache + row_base + j0);
                        const float2 kv = (float2)(*kv2);
                        acc0 += w * kv.x;
                        acc1 += w * kv.y;
                    } else {
                        const float kv0 = glm_cache_load_f16_only(kv_lora_cache,
                                                                  row_base + j0);
                        acc0 += w * kv0;
                    }
                }
            }
            lora_sum[j0] = acc0 / denom;
            if (use_j1) lora_sum[j1] = acc1 / denom;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (LORA_OUT) {
            glm_attention_store_lora(heads, (uint64_t)qrow * args.low_row_floats +
                                         (uint64_t)head * args.kv_lora_dim,
                                     args.kv_lora_dim, lora_sum, tid, nth);
            return;
        }

        device float *out =
            (device float *)(heads + ((uint64_t)qrow * args.heads_row_floats +
                             (uint64_t)head * args.value_dim) * sizeof(float));
        for (uint d = tid; d < args.value_dim; d += nth) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            out[d] = glm_quant_dot_row_tg_f32(args.value_type, row, lora_sum, args.kv_lora_dim);
        }
        return;
    }

    float local_max = -INFINITY;
    for (uint s = tid; s < n_selected; s += nth) {
        const uint row = selected[s];
        float score = -INFINITY;
        if (row < args.cache_cap) {
            float dotv = 0.0f;
            const uint64_t lora_base = (uint64_t)row * args.kv_lora_dim;
            for (uint j = 0; j < args.kv_lora_dim; j++) {
                const float kv = core_cache_load_f32_or_f16(kv_lora_cache,
                                                           lora_base + j,
                                                           args.cache_f16);
                dotv += low[j] * kv;
            }
            const uint64_t rope_base = (uint64_t)row * args.qk_rope;
            for (uint r = 0; r < args.qk_rope; r += 2u) {
                const float2 y = glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                                   rope_base,
                                                                   r,
                                                                   row,
                                                                   args.qk_rope,
                                                                   args.cache_f16,
                                                                   args.freq_base,
                                                                   args.freq_scale,
                                                                   args.ext_factor,
                                                                   args.attn_factor,
                                                                   corr_dims[0],
                                                                   corr_dims[1]);
                dotv += qh[args.qk_nope + r] * y.x +
                        qh[args.qk_nope + r + 1u] * y.y;
            }
            score = dotv * args.scale;
        }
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
    for (uint s = tid; s < n_selected; s += nth) {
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

    for (uint j0 = tid; j0 < args.kv_lora_dim; j0 += nth * 2u) {
        const uint j1 = j0 + nth;
        const bool use_j1 = j1 < args.kv_lora_dim;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint s = 0; s < n_selected; s++) {
            const uint row = selected[s];
            if (row < args.cache_cap) {
                const uint64_t row_base = (uint64_t)row * args.kv_lora_dim;
                const float w = scores[s];
                const float kv0 = core_cache_load_f32_or_f16(kv_lora_cache,
                                                            row_base + j0,
                                                            args.cache_f16);
                acc0 += w * kv0;
                if (use_j1) {
                    const float kv1 = core_cache_load_f32_or_f16(kv_lora_cache,
                                                                row_base + j1,
                                                                args.cache_f16);
                    acc1 += w * kv1;
                }
            }
        }
        lora_sum[j0] = acc0 / denom;
        if (use_j1) lora_sum[j1] = acc1 / denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (LORA_OUT) {
        glm_attention_store_lora(heads, (uint64_t)qrow * args.low_row_floats +
                                     (uint64_t)head * args.kv_lora_dim,
                                 args.kv_lora_dim, lora_sum, tid, nth);
        return;
    }

    device float *out =
        (device float *)(heads + ((uint64_t)qrow * args.heads_row_floats +
                             (uint64_t)head * args.value_dim) * sizeof(float));
    if (args.value_type == DS4_METAL_GGUF_Q4_K &&
        (args.kv_lora_dim & 255u) == 0u) {
        const uint vp_sg = tid >> 5u;
        const uint vp_lane = tid & 31u;
        const uint vp_nsg = nth >> 5u;
        for (uint d = vp_sg; d < args.value_dim; d += vp_nsg) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            const float part = glm_q4_K_dot_row_lane_f32(row, lora_sum,
                                                         args.kv_lora_dim,
                                                         (ushort)vp_lane);
            const float sum = simd_sum(part);
            if (vp_lane == 0u) {
                out[d] = sum;
            }
        }
    } else {
        for (uint d = tid; d < args.value_dim; d += nth) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            out[d] = glm_quant_dot_row_tg_f32(args.value_type, row, lora_sum, args.kv_lora_dim);
        }
    }
}

/* layer: own: low-rank attention over GLM's compact latent cache */
template <bool LORA_OUT>
kernel void kernel_glm_attention_indexed_decode_impl(
        constant ds4_metal_args_glm_attention_indexed_decode & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const char *value_weight,
        device const uint32_t *selected,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    glm_attention_indexed_decode_body<LORA_OUT>(args, q, qk_low, kv_lora_cache, k_rope_cache, value_weight, selected,
                                                heads, scratch, tid, ntg_u, tgpig);
}

typedef decltype(kernel_glm_attention_indexed_decode_impl<false>) glm_attention_indexed_decode_t;

template [[host_name("kernel_glm_attention_indexed_decode")]]
kernel glm_attention_indexed_decode_t kernel_glm_attention_indexed_decode_impl<false>;

template [[host_name("kernel_glm_attention_indexed_decode_lora")]]
kernel glm_attention_indexed_decode_t kernel_glm_attention_indexed_decode_impl<true>;

/* layer: own: low-rank attention over GLM's compact latent cache, each row its own session's cache and selection */
kernel void kernel_glm_attention_indexed_decode_lora_sessions(
        constant ds4_metal_args_glm_attention_indexed_decode *rows,
        constant ulong *q_rows,
        constant ulong *low_rows,
        constant ulong *kv_rows,
        constant ulong *rope_rows,
        device const char *value_weight,
        constant ulong *selected_rows,
        constant ulong *lora_rows,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint z = tgpig.y;
    glm_attention_indexed_decode_body<true>(
            rows[z], core_row_bytes(q_rows, z), core_row_bytes(low_rows, z), core_row_bytes(kv_rows, z),
            core_row_bytes(rope_rows, z), value_weight,
            reinterpret_cast<device const uint32_t *>(core_row_bytes(selected_rows, z)), core_row_bytes(lora_rows, z),
            scratch, tid, ntg_u, uint3(tgpig.x, 0u, 0u));
}

struct ds4_metal_args_glm_attention_value_rows {
    uint32_t n_rows;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t value_dim;
    uint32_t value_row_bytes;
    uint32_t value_type;
    uint32_t lane_rows_lo;
    uint32_t lane_rows_hi;
};

/* layer: own: low-rank attention over GLM's compact latent cache */
kernel void kernel_glm_attention_value_rows(
        constant ds4_metal_args_glm_attention_value_rows & args,
        device const char *lora,
        device const char *value_weight,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint row = tgpig.x;
    const uint head = tgpig.y;
    if (row >= args.n_rows || head >= args.n_head) return;
    const uint nth = ntg_u.x;
    threadgroup float *lora_sum = scratch;
    device const float *src =
        (device const float *)(lora + ((uint64_t)row * args.n_head + head) * args.kv_lora_dim * sizeof(float));
    for (uint j = tid; j < args.kv_lora_dim; j += nth) lora_sum[j] = src[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out =
        (device float *)(heads + ((uint64_t)row * args.n_head + head) * args.value_dim * sizeof(float));
    const uint lane_bits = row < 32u ? args.lane_rows_lo : args.lane_rows_hi;
    if (((lane_bits >> (row & 31u)) & 1u) != 0u) {
        const uint vp_sg = tid >> 5u;
        const uint vp_lane = tid & 31u;
        const uint vp_nsg = nth >> 5u;
        if (args.value_type == DS4_METAL_GGUF_Q8_0) {
            for (uint d = vp_sg; d < args.value_dim; d += vp_nsg) {
                device const char *vrow =
                    value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
                const float part = glm_q8_0_dot_row_lane_f32(vrow, lora_sum,
                                                             args.kv_lora_dim,
                                                             (ushort)vp_lane);
                const float sum = simd_sum(part);
                if (vp_lane == 0u) {
                    out[d] = sum;
                }
            }
        } else {
            for (uint d = vp_sg; d < args.value_dim; d += vp_nsg) {
                device const char *vrow =
                    value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
                const float part = glm_q4_K_dot_row_lane_f32(vrow, lora_sum,
                                                             args.kv_lora_dim,
                                                             (ushort)vp_lane);
                const float sum = simd_sum(part);
                if (vp_lane == 0u) {
                    out[d] = sum;
                }
            }
        }
    } else {
        for (uint d = tid; d < args.value_dim; d += nth) {
            device const char *vrow =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            out[d] = glm_quant_dot_row_tg_f32(args.value_type, vrow, lora_sum, args.kv_lora_dim);
        }
    }
}

struct ds4_metal_args_glm_attention_value_tile {
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t value_dim;
    uint32_t value_row_bytes;
    uint32_t value_type;
    uint32_t mode;
    uint32_t d_per_tg;
    uint32_t pad0;
    uint32_t row_map[8];
};

/* layer: own: low-rank attention over GLM's compact latent cache */
template <uint TILE>
kernel void kernel_glm_attention_value_rows_tile_impl(
        constant ds4_metal_args_glm_attention_value_tile & args,
        device const char *lora,
        device const char *value_weight,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint head = tgpig.y;
    const uint d0 = tgpig.x * args.d_per_tg;
    if (head >= args.n_head || d0 >= args.value_dim) return;
    const uint d1 = min(d0 + args.d_per_tg, args.value_dim);
    const uint nth = ntg_u.x;
    const uint kv_dim = args.kv_lora_dim;
    FOR_UNROLL (uint t = 0; t < TILE; t++) {
        device const float *src = (device const float *)(lora +
            ((uint64_t)args.row_map[t] * args.n_head + head) * kv_dim * sizeof(float));
        threadgroup float *dst = scratch + t * kv_dim;
        for (uint j = tid; j < kv_dim; j += nth) dst[j] = src[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (args.mode == 1u) {
        const uint vp_sg = tid >> 5u;
        const uint vp_lane = tid & 31u;
        const uint vp_nsg = nth >> 5u;
        const uint ix = vp_lane >> 2u;
        const uint il = vp_lane & 3u;
        const uint nb = kv_dim >> 5u;
        for (uint d = d0 + vp_sg; d < d1; d += vp_nsg) {
            device const block_q8_0 *xb = (device const block_q8_0 *)(
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes);
            float acc[TILE];
            FOR_UNROLL (uint t = 0; t < TILE; t++) acc[t] = 0.0f;
            for (uint b = ix; b < nb; b += 8u) {
                float4 q0, q1;
                float sc;
                glm_q8_0_lane_load_halfblock(xb + b, il, q0, q1, sc);
                const uint col = (b << 5u) + (il << 3u);
                FOR_UNROLL (uint t = 0; t < TILE; t++) {
                    threadgroup const float4 *x4 = (threadgroup const float4 *)(scratch + t * kv_dim + col);
                    acc[t] += glm_q8_0_lane_halfblock_dot_f32(q0, q1, sc, x4[0], x4[1]);
                }
            }
            FOR_UNROLL (uint t = 0; t < TILE; t++) {
                const float sum = simd_sum(acc[t]);
                if (vp_lane == 0u) {
                    device float *out = (device float *)(heads +
                        ((uint64_t)args.row_map[t] * args.n_head + head) * args.value_dim * sizeof(float));
                    out[d] = sum;
                }
            }
        }
    } else if (args.mode == 2u) {
        const uint vp_sg = tid >> 5u;
        const uint vp_lane = tid & 31u;
        const uint vp_nsg = nth >> 5u;
        const uint nblocks = kv_dim >> 8u;
        for (uint d = d0 + vp_sg; d < d1; d += vp_nsg) {
            device const char *vrow =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            float acc[TILE];
            FOR_UNROLL (uint t = 0; t < TILE; t++) acc[t] = 0.0f;
            for (uint b = 0; b < nblocks; b++) {
                device const char *block_base = vrow + (uint64_t)b * 144u;
                const float sc = (float)(*((device const half *)(block_base + 0u)));
                const float dmin = (float)(*((device const half *)(block_base + 2u)));
                device const uchar *scales = (device const uchar *)(block_base + 4u);
                device const uchar *qs = (device const uchar *)(block_base + 16u);
                FOR_UNROLL (uint g = 0; g < 8u; g++) {
                    const uchar2 sm = ds4_dense_q4_K_scale_min((int)g, 0, scales);
                    const uint byte_off = (g >> 1u) * 32u + vp_lane;
                    const uint shift = (g & 1u) * 4u;
                    const uint q = ((uint)qs[byte_off] >> shift) & 0x0fu;
                    const float w = sc * (float)sm.x * (float)q - dmin * (float)sm.y;
                    const uint col = (b << 8u) + (g << 5u) + vp_lane;
                    FOR_UNROLL (uint t = 0; t < TILE; t++) {
                        acc[t] += w * scratch[t * kv_dim + col];
                    }
                }
            }
            FOR_UNROLL (uint t = 0; t < TILE; t++) {
                const float sum = simd_sum(acc[t]);
                if (vp_lane == 0u) {
                    device float *out = (device float *)(heads +
                        ((uint64_t)args.row_map[t] * args.n_head + head) * args.value_dim * sizeof(float));
                    out[d] = sum;
                }
            }
        }
    } else {
        for (uint d = d0 + tid; d < d1; d += nth) {
            device const char *vrow =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            FOR_UNROLL (uint t = 0; t < TILE; t++) {
                device float *out = (device float *)(heads +
                    ((uint64_t)args.row_map[t] * args.n_head + head) * args.value_dim * sizeof(float));
                out[d] = glm_quant_dot_row_tg_f32(args.value_type, vrow, scratch + t * kv_dim, kv_dim);
            }
        }
    }
}

#define GLM_ATTN_VAL_TILE_INSTANCE(NAME, TILE) \
template [[host_name(NAME)]] kernel void kernel_glm_attention_value_rows_tile_impl<TILE>( \
        constant ds4_metal_args_glm_attention_value_tile &, device const char *, device const char *, device char *, \
        threadgroup float *, uint, ushort3, uint3);
GLM_ATTN_VAL_TILE_INSTANCE("kernel_glm_attention_value_rows_t1", 1u)
GLM_ATTN_VAL_TILE_INSTANCE("kernel_glm_attention_value_rows_t2", 2u)
GLM_ATTN_VAL_TILE_INSTANCE("kernel_glm_attention_value_rows_t3", 3u)
GLM_ATTN_VAL_TILE_INSTANCE("kernel_glm_attention_value_rows_t4", 4u)
GLM_ATTN_VAL_TILE_INSTANCE("kernel_glm_attention_value_rows_t5", 5u)
GLM_ATTN_VAL_TILE_INSTANCE("kernel_glm_attention_value_rows_t6", 6u)
GLM_ATTN_VAL_TILE_INSTANCE("kernel_glm_attention_value_rows_t7", 7u)
GLM_ATTN_VAL_TILE_INSTANCE("kernel_glm_attention_value_rows_t8", 8u)
#undef GLM_ATTN_VAL_TILE_INSTANCE

kernel void kernel_glm_attention_indexed_batch(
        constant ds4_metal_args_glm_attention_indexed_batch & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const char *value_weight,
        device const uint32_t *selected,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint head = tgpig.x;
    const uint token = tgpig.y;
    if (head >= args.n_head || token >= args.n_tokens || args.n_selected == 0u) return;
    const uint nth = ntg_u.x;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint64_t q_token_stride = (uint64_t)args.n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride = (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);
    const uint64_t heads_token_stride = (uint64_t)args.n_head * args.value_dim * sizeof(float);
    threadgroup float *red = scratch;
    threadgroup float *scores = scratch + 256u;
    threadgroup float *lora_sum = scores + args.n_selected;

    device const float *qh =
        (device const float *)(q +
            (uint64_t)token * q_token_stride +
            (uint64_t)head * qk_dim * sizeof(float));
    device const float *low =
        (device const float *)(qk_low +
            (uint64_t)token * low_token_stride +
            (uint64_t)head * args.kv_lora_dim * sizeof(float));
    device const uint32_t *token_selected =
        selected + (uint64_t)token * args.n_selected;

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }

    float local_max = -INFINITY;
    for (uint s = tid; s < args.n_selected; s += nth) {
        const uint row = token_selected[s];
        float score = -INFINITY;
        if (row < args.cache_cap) {
            float dotv = 0.0f;
            const uint64_t lora_base = (uint64_t)row * args.kv_lora_dim;
            for (uint j = 0; j < args.kv_lora_dim; j++) {
                const float kv = core_cache_load_f32_or_f16(kv_lora_cache,
                                                           lora_base + j,
                                                           args.cache_f16);
                dotv += low[j] * kv;
            }
            const uint64_t rope_base = (uint64_t)row * args.qk_rope;
            for (uint r = 0; r < args.qk_rope; r += 2u) {
                const float2 y = glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                                   rope_base,
                                                                   r,
                                                                   row,
                                                                   args.qk_rope,
                                                                   args.cache_f16,
                                                                   args.freq_base,
                                                                   args.freq_scale,
                                                                   args.ext_factor,
                                                                   args.attn_factor,
                                                                   corr_dims[0],
                                                                   corr_dims[1]);
                dotv += qh[args.qk_nope + r] * y.x +
                        qh[args.qk_nope + r + 1u] * y.y;
            }
            score = dotv * args.scale;
        }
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
    for (uint s = tid; s < args.n_selected; s += nth) {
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

    for (uint j = tid; j < args.kv_lora_dim; j += nth) {
        float acc = 0.0f;
        for (uint s = 0; s < args.n_selected; s++) {
            const uint row = token_selected[s];
            if (row < args.cache_cap) {
                const float kv = core_cache_load_f32_or_f16(kv_lora_cache,
                                                           (uint64_t)row * args.kv_lora_dim + j,
                                                           args.cache_f16);
                acc += scores[s] * kv;
            }
        }
        lora_sum[j] = acc / denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out =
        (device float *)(heads +
            (uint64_t)token * heads_token_stride +
            (uint64_t)head * args.value_dim * sizeof(float));
    if (args.value_type == DS4_METAL_GGUF_Q4_K &&
        (args.kv_lora_dim & 255u) == 0u) {
        const uint vp_sg = tid >> 5u;
        const uint vp_lane = tid & 31u;
        const uint vp_nsg = nth >> 5u;
        for (uint d = vp_sg; d < args.value_dim; d += vp_nsg) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            const float part = glm_q4_K_dot_row_lane_f32(row, lora_sum,
                                                         args.kv_lora_dim,
                                                         (ushort)vp_lane);
            const float sum = simd_sum(part);
            if (vp_lane == 0u) {
                out[d] = sum;
            }
        }
    } else {
        for (uint d = tid; d < args.value_dim; d += nth) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            out[d] = glm_quant_dot_row_tg_f32(args.value_type, row, lora_sum, args.kv_lora_dim);
        }
    }
}

kernel void kernel_glm_attention_indexed_batch_group2(
        constant ds4_metal_args_glm_attention_indexed_batch & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const char *value_weight,
        device const uint32_t *selected,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const uint token = tgpig.y;
    if (token >= args.n_tokens || args.n_selected == 0u) return;
    const uint nth = ntg_u.x;
    const uint head0 = tgpig.x * 2u;
    const uint head1 = head0 + 1u;
    const bool valid0 = head0 < args.n_head;
    const bool valid1 = head1 < args.n_head;
    if (!valid0 && !valid1) return;

    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint64_t q_token_stride = (uint64_t)args.n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride = (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);
    const uint64_t heads_token_stride = (uint64_t)args.n_head * args.value_dim * sizeof(float);

    threadgroup float *red0 = scratch;
    threadgroup float *red1 = red0 + 256u;
    threadgroup float *scores0 = red1 + 256u;
    threadgroup float *scores1 = scores0 + args.n_selected;
    threadgroup float *lora0 = scores1 + args.n_selected;
    threadgroup float *lora1 = lora0 + args.kv_lora_dim;

    device const float *qh0 =
        (device const float *)(q +
            (uint64_t)token * q_token_stride +
            (uint64_t)head0 * qk_dim * sizeof(float));
    device const float *qh1 =
        (device const float *)(q +
            (uint64_t)token * q_token_stride +
            (uint64_t)(valid1 ? head1 : head0) * qk_dim * sizeof(float));
    device const float *low0 =
        (device const float *)(qk_low +
            (uint64_t)token * low_token_stride +
            (uint64_t)head0 * args.kv_lora_dim * sizeof(float));
    device const float *low1 =
        (device const float *)(qk_low +
            (uint64_t)token * low_token_stride +
            (uint64_t)(valid1 ? head1 : head0) * args.kv_lora_dim * sizeof(float));
    device const uint32_t *token_selected =
        selected + (uint64_t)token * args.n_selected;

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }

    float local_max0 = -INFINITY;
    float local_max1 = -INFINITY;
    for (uint s = tid; s < args.n_selected; s += nth) {
        const uint row = token_selected[s];
        float score0 = -INFINITY;
        float score1 = -INFINITY;
        if (row < args.cache_cap) {
            float dot0 = 0.0f;
            float dot1 = 0.0f;
            const uint64_t lora_base = (uint64_t)row * args.kv_lora_dim;
            for (uint j = 0; j < args.kv_lora_dim; j++) {
                const float kv = core_cache_load_f32_or_f16(kv_lora_cache,
                                                           lora_base + j,
                                                           args.cache_f16);
                dot0 += low0[j] * kv;
                if (valid1) dot1 += low1[j] * kv;
            }
            const uint64_t rope_base = (uint64_t)row * args.qk_rope;
            for (uint r = 0; r < args.qk_rope; r += 2u) {
                const float2 y = glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                                   rope_base,
                                                                   r,
                                                                   row,
                                                                   args.qk_rope,
                                                                   args.cache_f16,
                                                                   args.freq_base,
                                                                   args.freq_scale,
                                                                   args.ext_factor,
                                                                   args.attn_factor,
                                                                   corr_dims[0],
                                                                   corr_dims[1]);
                dot0 += qh0[args.qk_nope + r] * y.x +
                        qh0[args.qk_nope + r + 1u] * y.y;
                if (valid1) {
                    dot1 += qh1[args.qk_nope + r] * y.x +
                            qh1[args.qk_nope + r + 1u] * y.y;
                }
            }
            score0 = dot0 * args.scale;
            if (valid1) score1 = dot1 * args.scale;
        }
        scores0[s] = score0;
        scores1[s] = score1;
        local_max0 = max(local_max0, score0);
        local_max1 = max(local_max1, score1);
    }
    red0[tid] = local_max0;
    red1[tid] = local_max1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0; step >>= 1) {
        if (tid < step) {
            red0[tid] = max(red0[tid], red0[tid + step]);
            red1[tid] = max(red1[tid], red1[tid + step]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_score0 = red0[0];
    const float max_score1 = red1[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    for (uint s = tid; s < args.n_selected; s += nth) {
        const float w0 = (max_score0 > -INFINITY) ? exp(scores0[s] - max_score0) : 0.0f;
        const float w1 = (valid1 && max_score1 > -INFINITY) ? exp(scores1[s] - max_score1) : 0.0f;
        scores0[s] = w0;
        scores1[s] = w1;
        local_sum0 += w0;
        local_sum1 += w1;
    }
    red0[tid] = local_sum0;
    red1[tid] = local_sum1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = nth >> 1; step > 0; step >>= 1) {
        if (tid < step) {
            red0[tid] += red0[tid + step];
            red1[tid] += red1[tid + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float denom0 = max(red0[0], 1.0e-20f);
    const float denom1 = max(red1[0], 1.0e-20f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < args.kv_lora_dim; j += nth) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint s = 0; s < args.n_selected; s++) {
            const uint row = token_selected[s];
            if (row < args.cache_cap) {
                const float kv = core_cache_load_f32_or_f16(kv_lora_cache,
                                                           (uint64_t)row * args.kv_lora_dim + j,
                                                           args.cache_f16);
                acc0 += scores0[s] * kv;
                if (valid1) acc1 += scores1[s] * kv;
            }
        }
        lora0[j] = acc0 / denom0;
        if (valid1) lora1[j] = acc1 / denom1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = tid; d < args.value_dim; d += nth) {
        device float *out0 =
            (device float *)(heads +
                (uint64_t)token * heads_token_stride +
                (uint64_t)head0 * args.value_dim * sizeof(float));
        device const char *row0 =
            value_weight + ((uint64_t)head0 * args.value_dim + d) * args.value_row_bytes;
        out0[d] = glm_quant_dot_row_tg_f32(args.value_type, row0, lora0, args.kv_lora_dim);

        if (valid1) {
            device float *out1 =
                (device float *)(heads +
                    (uint64_t)token * heads_token_stride +
                    (uint64_t)head1 * args.value_dim * sizeof(float));
            device const char *row1 =
                value_weight + ((uint64_t)head1 * args.value_dim + d) * args.value_row_bytes;
            out1[d] = glm_quant_dot_row_tg_f32(args.value_type, row1, lora1, args.kv_lora_dim);
        }
    }
}

/* layer: own: low-rank attention over GLM's compact latent cache */
template <bool assume_valid_rows, bool assume_valid_heads>
kernel void kernel_glm_attention_indexed_batch_lora_group8_vec_impl(
        constant ds4_metal_args_glm_attention_indexed_batch & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const uint32_t *selected,
        device char *lora_out,
        threadgroup half4 *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]]) {
    constexpr uint group_heads = 8u;
    constexpr uint stage_rows = 16u;
    const uint token = tgpig.y;
    const uint tid = (uint)tid_u;
    const uint lane = (uint)lane_u;
    const uint head_in_group = (uint)sg_u;
    const uint head = tgpig.x * group_heads + head_in_group + args.head_base;
    if (token >= args.n_tokens ||
        args.n_selected == 0u ||
        args.cache_f16 == 0u ||
        args.kv_lora_dim != 512u ||
        (args.qk_rope != 0u && args.qk_rope != 64u)) {
        return;
    }

    const bool valid_head = assume_valid_heads || head < args.n_head;
    const uint safe_head = valid_head ? head : 0u;
    const uint kv_vecs = args.kv_lora_dim >> 2;
    const uint rope_vecs = args.qk_rope >> 2;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint64_t q_token_stride = (uint64_t)args.n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride =
        (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);

    threadgroup half4 *kv_shared = scratch;
    threadgroup float4 *rope_shared =
        (threadgroup float4 *)(kv_shared + stage_rows * kv_vecs);

    device const float *qh =
        (device const float *)(q +
            (uint64_t)token * q_token_stride +
            (uint64_t)safe_head * qk_dim * sizeof(float));
    device const float4 *low4 =
        (device const float4 *)(qk_low +
            (uint64_t)token * low_token_stride +
            (uint64_t)safe_head * args.kv_lora_dim * sizeof(float));
    device const uint32_t *token_selected =
        selected + (uint64_t)token * args.n_selected;

    float4 low0 = 0.0f;
    float4 low1 = 0.0f;
    float4 low2 = 0.0f;
    float4 low3 = 0.0f;
    float4 qrope = 0.0f;
    if (valid_head) {
        low0 = low4[lane + 0u];
        low1 = low4[lane + 32u];
        low2 = low4[lane + 64u];
        low3 = low4[lane + 96u];
        if (lane < rope_vecs) {
            qrope = *((device const float4 *)(qh + args.qk_nope + lane * 4u));
        }
    }

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.qk_rope != 0u && args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }

    float M = -FLT_MAX / 2.0f;
    float S = 0.0f;
    float4 o0 = 0.0f;
    float4 o1 = 0.0f;
    float4 o2 = 0.0f;
    float4 o3 = 0.0f;

    for (uint base = 0u; base < args.n_selected; base += stage_rows) {
        const uint rows = min(stage_rows, args.n_selected - base);
        for (uint off = tid; off < rows * kv_vecs; off += 256u) {
            const uint rr = off / kv_vecs;
            const uint vv = off - rr * kv_vecs;
            const uint row = token_selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            if (valid_row) {
                device const half4 *src =
                    (device const half4 *)((device const half *)kv_lora_cache +
                        (uint64_t)row * args.kv_lora_dim);
                kv_shared[off] = src[vv];
            } else {
                kv_shared[off] = half4(half(0.0f));
            }
        }
        for (uint off = tid; off < rows * rope_vecs; off += 256u) {
            const uint rr = off / rope_vecs;
            const uint vv = off - rr * rope_vecs;
            const uint r = vv * 4u;
            const uint row = token_selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            if (valid_row) {
                const uint64_t rope_base = (uint64_t)row * args.qk_rope;
                const float2 y0 =
                    glm_cache_load_rotated_rope_pair_f16_only(k_rope_cache,
                                                              rope_base,
                                                              r,
                                                              row,
                                                              args.qk_rope,
                                                              args.freq_base,
                                                              args.freq_scale,
                                                              args.ext_factor,
                                                              args.attn_factor,
                                                              corr_dims[0],
                                                              corr_dims[1]);
                const float2 y1 =
                    glm_cache_load_rotated_rope_pair_f16_only(k_rope_cache,
                                                              rope_base,
                                                              r + 2u,
                                                              row,
                                                              args.qk_rope,
                                                              args.freq_base,
                                                              args.freq_scale,
                                                              args.ext_factor,
                                                              args.attn_factor,
                                                              corr_dims[0],
                                                              corr_dims[1]);
                rope_shared[off] = float4(y0.x, y0.y, y1.x, y1.y);
            } else {
                rope_shared[off] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0u; rr < rows; rr++) {
            const uint row = token_selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            threadgroup const half4 *kv_row = kv_shared + rr * kv_vecs;
            threadgroup const float4 *rope_row = rope_shared + rr * rope_vecs;
            float partial = 0.0f;
            if (valid_head && valid_row) {
                partial += dot(low0, (float4)kv_row[lane + 0u]);
                partial += dot(low1, (float4)kv_row[lane + 32u]);
                partial += dot(low2, (float4)kv_row[lane + 64u]);
                partial += dot(low3, (float4)kv_row[lane + 96u]);
                if (lane < rope_vecs) {
                    partial += dot(qrope, rope_row[lane]);
                }
            }
            const float sum = simd_sum(partial);
            const float score =
                (valid_head && valid_row) ? sum * args.scale : -FLT_MAX / 2.0f;
            if (valid_head && valid_row) {
                const float new_m = max(M, score);
                const float old_scale = exp(M - new_m);
                const float row_scale = exp(score - new_m);
                o0 = o0 * old_scale + (float4)kv_row[lane + 0u] * row_scale;
                o1 = o1 * old_scale + (float4)kv_row[lane + 32u] * row_scale;
                o2 = o2 * old_scale + (float4)kv_row[lane + 64u] * row_scale;
                o3 = o3 * old_scale + (float4)kv_row[lane + 96u] * row_scale;
                S = S * old_scale + row_scale;
                M = new_m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_head) {
        const float inv_s = S > 0.0f ? 1.0f / S : 0.0f;
        device float4 *out4 =
            (device float4 *)(lora_out +
                ((uint64_t)token * args.n_head + head) *
                    args.kv_lora_dim * sizeof(float));
        out4[lane + 0u] = o0 * inv_s;
        out4[lane + 32u] = o1 * inv_s;
        out4[lane + 64u] = o2 * inv_s;
        out4[lane + 96u] = o3 * inv_s;
    }
}

typedef decltype(kernel_glm_attention_indexed_batch_lora_group8_vec_impl<false, false>)
        glm_attention_indexed_batch_lora_group8_vec_t;

template [[host_name("kernel_glm_attention_indexed_batch_lora_group8_vec")]]
kernel glm_attention_indexed_batch_lora_group8_vec_t
kernel_glm_attention_indexed_batch_lora_group8_vec_impl<false, false>;

template [[host_name("kernel_glm_attention_indexed_batch_lora_group8_vec_valid")]]
kernel glm_attention_indexed_batch_lora_group8_vec_t
kernel_glm_attention_indexed_batch_lora_group8_vec_impl<true, false>;

template [[host_name("kernel_glm_attention_indexed_batch_lora_group8_vec_valid_fullheads")]]
kernel glm_attention_indexed_batch_lora_group8_vec_t
kernel_glm_attention_indexed_batch_lora_group8_vec_impl<true, true>;

#ifdef DS4_METAL_HAS_TENSOR
/* layer: own: low-rank attention over GLM's compact latent cache */
template <bool DENSE, bool EXACT>
kernel void kernel_glm_attention_indexed_batch_lora_nax_impl(
        constant ds4_metal_args_glm_attention_indexed_batch & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const uint32_t *selected,
        device char *lora_out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    (void)q;
    (void)k_rope_cache;
    constexpr uint D = 512;
    constexpr uint SK = 32;
    constexpr uint G = 16;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    const uint n = DENSE ? min(args.n_selected, args.pos0 + tok + 1u) : args.n_selected;
    const uint H = args.n_head;
    device const uint32_t *sel = selected + (DENSE ? 0ull : (uint64_t)tok * args.n_selected);
    device const float *low = (device const float *)qk_low;
    device const half *kv = (device const half *)kv_lora_cache;
    device float *out = (device float *)lora_out;

    const ushort dq = sgitg;
    const ushort lane = tiisg;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const short fcol = 2 * fn;
    const uint head0 = args.head_base + tgpig.x * G;
    const uint64_t qrow[2] = {
        ((uint64_t)tok * H + head0 + (uint)fm) * D,
        ((uint64_t)tok * H + head0 + (uint)fm + 8u) * D };

    threadgroup float xchg[4][16 * 32];

    int krow[4];
    bool kcol[2][4];
    auto fetch = [&](uint t0) {
#pragma unroll
        for (short r = 0; r < 4; ++r) {
            const uint idx = t0 + 16u * (uint)(r >> 1) + (uint)fm + 8u * (uint)(r & 1);
            const uint row = idx < n ? (DENSE ? idx : sel[idx]) : 0xffffffffu;
            krow[r] = row < args.cache_cap ? (int)row : 0;
        }
#pragma unroll
        for (short f = 0; f < 2; ++f) {
#pragma unroll
            for (short j = 0; j < 4; ++j) {
                const uint idx = t0 + 16u * (uint)f + (uint)fn + (uint)j;
                kcol[f][j] = idx < n && (DENSE ? idx < args.cache_cap : sel[idx] < args.cache_cap);
            }
        }
    };
    fetch(0);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
#pragma unroll
    for (short i = 0; i < 16; ++i) {
        o0[i] = 0.0f;
        o1[i] = 0.0f;
        o2[i] = 0.0f;
        o3[i] = 0.0f;
    }
    float max_s[2] = { -3.0e38f, -3.0e38f };
    float sum_s[2] = { 0.0f, 0.0f };

    const uint nsteps = (n + SK - 1u) / SK;
    for (uint step = 0; step < nsteps; ++step) {
        const uint t0 = step * SK;

        auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
#pragma unroll
        for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
#pragma unroll
        for (short jj = 0; jj < 4; ++jj) {
            const uint d0 = (uint)dq * 128u + 32u * (uint)jj + (uint)fcol;
            const float4 f0l = *(device const float4 *)(low + qrow[0] + d0) * args.scale;
            const float4 f0h = *(device const float4 *)(low + qrow[0] + d0 + 4) * args.scale;
            const float4 f1l = *(device const float4 *)(low + qrow[1] + d0) * args.scale;
            const float4 f1h = *(device const float4 *)(low + qrow[1] + d0 + 4) * args.scale;
            const half4 q0l = half4(f0l), q0h = half4(f0h), q1l = half4(f1l), q1h = half4(f1h);
            const half4 r0l = half4(f0l - float4(q0l)), r0h = half4(f0h - float4(q0h));
            const half4 r1l = half4(f1l - float4(q1l)), r1h = half4(f1h - float4(q1h));
            const uint64_t r0 = (uint64_t)krow[0] * D, r1 = (uint64_t)krow[1] * D;
            const uint64_t r2 = (uint64_t)krow[2] * D, r3 = (uint64_t)krow[3] * D;
            const half4 k0l = *(device const half4 *)(kv + r0 + d0);
            const half4 k0h = *(device const half4 *)(kv + r0 + d0 + 4);
            const half4 k1l = *(device const half4 *)(kv + r1 + d0);
            const half4 k1h = *(device const half4 *)(kv + r1 + d0 + 4);
            const half4 k2l = *(device const half4 *)(kv + r2 + d0);
            const half4 k2h = *(device const half4 *)(kv + r2 + d0 + 4);
            const half4 k3l = *(device const half4 *)(kv + r3 + d0);
            const half4 k3h = *(device const half4 *)(kv + r3 + d0 + 4);
#pragma unroll
            for (short j = 0; j < 4; ++j) {
                qa_ct[j]      = q0l[j];
                qa_ct[4 + j]  = q1l[j];
                qa_ct[8 + j]  = q0h[j];
                qa_ct[12 + j] = q1h[j];
                kb_ct[j]      = k0l[j];
                kb_ct[4 + j]  = k1l[j];
                kb_ct[8 + j]  = k2l[j];
                kb_ct[12 + j] = k3l[j];
                kb_ct[16 + j] = k0h[j];
                kb_ct[20 + j] = k1h[j];
                kb_ct[24 + j] = k2h[j];
                kb_ct[28 + j] = k3h[j];
            }
            qk_op.run(qa_ct, kb_ct, s_ct);
            if (EXACT) {
#pragma unroll
                for (short j = 0; j < 4; ++j) {
                    qa_ct[j]      = r0l[j];
                    qa_ct[4 + j]  = r1l[j];
                    qa_ct[8 + j]  = r0h[j];
                    qa_ct[12 + j] = r1h[j];
                }
                qk_op.run(qa_ct, kb_ct, s_ct);
            }
        }
        vec<float, 8> s[2];
#pragma unroll
        for (short i = 0; i < 8; ++i) {
            s[0][i] = s_ct[i];
            s[1][i] = s_ct[8 + i];
        }

#pragma unroll
        for (short f = 0; f < 2; ++f) {
#pragma unroll
            for (short i = 0; i < 8; ++i) xchg[dq][f * 256 + lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (short f = 0; f < 2; ++f) {
#pragma unroll
            for (ushort p = 1; p < 4; ++p) {
                const threadgroup float *peer = xchg[(dq + p) & 3u] + f * 256;
#pragma unroll
                for (short i = 0; i < 8; ++i) s[f][i] += peer[lane * 8 + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (short f = 0; f < 2; ++f) {
#pragma unroll
            for (short j = 0; j < 4; ++j) {
                s[f][j] = kcol[f][j] ? s[f][j] : -3.0e38f;
                s[f][4 + j] = kcol[f][j] ? s[f][4 + j] : -3.0e38f;
            }
        }

        float factor[2];
#pragma unroll
        for (short r = 0; r < 2; ++r) {
            float m = -3.0e38f;
#pragma unroll
            for (short f = 0; f < 2; ++f) {
#pragma unroll
                for (short j = 0; j < 4; ++j) m = max(m, s[f][4 * r + j]);
            }
            m = max(m, simd_shuffle_xor(m, 1));
            m = max(m, simd_shuffle_xor(m, 8));
            const float m_new = max(max_s[r], m);
            const float corr = exp(max_s[r] - m_new);
            float rs = 0.0f;
#pragma unroll
            for (short f = 0; f < 2; ++f) {
#pragma unroll
                for (short j = 0; j < 4; ++j) {
                    const float pv = kcol[f][j] ? exp(s[f][4 * r + j] - m_new) : 0.0f;
                    s[f][4 * r + j] = pv;
                    rs += pv;
                }
            }
            rs += simd_shuffle_xor(rs, 1);
            rs += simd_shuffle_xor(rs, 8);
            sum_s[r] = sum_s[r] * corr + rs;
            max_s[r] = m_new;
            factor[r] = corr;
        }

        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
#pragma unroll
            for (short h = 0; h < 2; ++h) {
#pragma unroll
                for (short j = 0; j < 4; ++j) {
                    o0[8 * h + j] *= factor[0];
                    o0[8 * h + 4 + j] *= factor[1];
                    o1[8 * h + j] *= factor[0];
                    o1[8 * h + 4 + j] *= factor[1];
                    o2[8 * h + j] *= factor[0];
                    o2[8 * h + 4 + j] *= factor[1];
                    o3[8 * h + j] *= factor[0];
                    o3[8 * h + 4 + j] *= factor[1];
                }
            }
        }

#pragma unroll
        for (short cc = 0; cc < 4; ++cc) {
            const uint d0 = (uint)dq * 128u + 32u * (uint)cc + (uint)fcol;
            const uint64_t r0 = (uint64_t)krow[0] * D, r1 = (uint64_t)krow[1] * D;
            const uint64_t r2 = (uint64_t)krow[2] * D, r3 = (uint64_t)krow[3] * D;
            const half4 v0l = *(device const half4 *)(kv + r0 + d0);
            const half4 v0h = *(device const half4 *)(kv + r0 + d0 + 4);
            const half4 v1l = *(device const half4 *)(kv + r1 + d0);
            const half4 v1h = *(device const half4 *)(kv + r1 + d0 + 4);
            const half4 v2l = *(device const half4 *)(kv + r2 + d0);
            const half4 v2h = *(device const half4 *)(kv + r2 + d0 + 4);
            const half4 v3l = *(device const half4 *)(kv + r3 + d0);
            const half4 v3h = *(device const half4 *)(kv + r3 + d0 + 4);
#pragma unroll
            for (short j = 0; j < 4; ++j) {
                vb_ct[j]      = v0l[j];
                vb_ct[4 + j]  = v1l[j];
                vb_ct[8 + j]  = v0h[j];
                vb_ct[12 + j] = v1h[j];
                vb_ct[16 + j] = v2l[j];
                vb_ct[20 + j] = v3l[j];
                vb_ct[24 + j] = v2h[j];
                vb_ct[28 + j] = v3h[j];
            }
#pragma unroll
            for (short part = 0; part < (EXACT ? 2 : 1); ++part) {
#pragma unroll
                for (short i = 0; i < 8; ++i) {
                    const half h0 = (half)s[0][i], h1 = (half)s[1][i];
                    pa_ct[i] = part ? (half)(s[0][i] - (float)h0) : h0;
                    pa_ct[8 + i] = part ? (half)(s[1][i] - (float)h1) : h1;
                }
                if (cc == 0) pv_op.run(pa_ct, vb_ct, o0);
                else if (cc == 1) pv_op.run(pa_ct, vb_ct, o1);
                else if (cc == 2) pv_op.run(pa_ct, vb_ct, o2);
                else pv_op.run(pa_ct, vb_ct, o3);
            }
        }

        if (step + 1 < nsteps) fetch(t0 + SK);
    }

#pragma unroll
    for (short r = 0; r < 2; ++r) {
        const float rr = sum_s[r] > 0.0f ? 1.0f / sum_s[r] : 0.0f;
#pragma unroll
        for (short cc = 0; cc < 4; ++cc) {
            const uint d0 = (uint)dq * 128u + 32u * (uint)cc + (uint)fcol;
            float4 e0, e1;
            if (cc == 0) {
#pragma unroll
                for (short j = 0; j < 4; ++j) { e0[j] = o0[4 * r + j]; e1[j] = o0[8 + 4 * r + j]; }
            } else if (cc == 1) {
#pragma unroll
                for (short j = 0; j < 4; ++j) { e0[j] = o1[4 * r + j]; e1[j] = o1[8 + 4 * r + j]; }
            } else if (cc == 2) {
#pragma unroll
                for (short j = 0; j < 4; ++j) { e0[j] = o2[4 * r + j]; e1[j] = o2[8 + 4 * r + j]; }
            } else {
#pragma unroll
                for (short j = 0; j < 4; ++j) { e0[j] = o3[4 * r + j]; e1[j] = o3[8 + 4 * r + j]; }
            }
            *(device float4 *)(out + qrow[r] + d0) = e0 * rr;
            *(device float4 *)(out + qrow[r] + d0 + 4) = e1 * rr;
        }
    }
}

typedef decltype(kernel_glm_attention_indexed_batch_lora_nax_impl<false, true>) glm_attention_lora_nax_t;

template [[host_name("kernel_glm_attention_indexed_batch_lora_nax")]]
kernel glm_attention_lora_nax_t kernel_glm_attention_indexed_batch_lora_nax_impl<false, true>;

template [[host_name("kernel_glm_attention_indexed_batch_lora_causal_nax")]]
kernel glm_attention_lora_nax_t kernel_glm_attention_indexed_batch_lora_nax_impl<true, true>;

template [[host_name("kernel_glm_attention_indexed_batch_lora_nax_half")]]
kernel glm_attention_lora_nax_t kernel_glm_attention_indexed_batch_lora_nax_impl<false, false>;

template [[host_name("kernel_glm_attention_indexed_batch_lora_causal_nax_half")]]
kernel glm_attention_lora_nax_t kernel_glm_attention_indexed_batch_lora_nax_impl<true, false>;
#endif

/* layer: own: low-rank attention over GLM's compact latent cache */
template <bool assume_valid_heads>
kernel void kernel_glm_attention_indexed_batch_lora_group8_vec_causal_impl(
        constant ds4_metal_args_glm_attention_indexed_batch & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device char *lora_out,
        threadgroup half4 *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]]) {
    constexpr uint group_heads = 8u;
    constexpr uint stage_rows = 16u;
    const uint token = tgpig.y;
    const uint tid = (uint)tid_u;
    const uint lane = (uint)lane_u;
    const uint head_in_group = (uint)sg_u;
    const uint head = tgpig.x * group_heads + head_in_group + args.head_base;
    if (token >= args.n_tokens ||
        args.n_selected == 0u ||
        args.kv_lora_dim != 512u ||
        (args.qk_rope != 0u && args.qk_rope != 64u)) {
        return;
    }

    const uint visible = min(args.n_selected, args.pos0 + token + 1u);
    if (visible == 0u) return;

    const bool valid_head = assume_valid_heads || head < args.n_head;
    const uint safe_head = valid_head ? head : 0u;
    const uint kv_vecs = args.kv_lora_dim >> 2;
    const uint rope_vecs = args.qk_rope >> 2;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint64_t q_token_stride = (uint64_t)args.n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride =
        (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);

    threadgroup half4 *kv_shared = scratch;
    threadgroup float4 *rope_shared =
        (threadgroup float4 *)(kv_shared + stage_rows * kv_vecs);

    device const float *qh =
        (device const float *)(q +
            (uint64_t)token * q_token_stride +
            (uint64_t)safe_head * qk_dim * sizeof(float));
    device const float4 *low4 =
        (device const float4 *)(qk_low +
            (uint64_t)token * low_token_stride +
            (uint64_t)safe_head * args.kv_lora_dim * sizeof(float));

    float4 low0 = 0.0f;
    float4 low1 = 0.0f;
    float4 low2 = 0.0f;
    float4 low3 = 0.0f;
    float4 qrope = 0.0f;
    if (valid_head) {
        low0 = low4[lane + 0u];
        low1 = low4[lane + 32u];
        low2 = low4[lane + 64u];
        low3 = low4[lane + 96u];
        if (lane < rope_vecs) {
            qrope = *((device const float4 *)(qh + args.qk_nope + lane * 4u));
        }
    }

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.qk_rope != 0u && args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }

    float M = -FLT_MAX / 2.0f;
    float S = 0.0f;
    float4 o0 = 0.0f;
    float4 o1 = 0.0f;
    float4 o2 = 0.0f;
    float4 o3 = 0.0f;

    for (uint base = 0u; base < visible; base += stage_rows) {
        const uint rows = min(stage_rows, visible - base);
        for (uint off = tid; off < rows * kv_vecs; off += 256u) {
            const uint rr = off / kv_vecs;
            const uint vv = off - rr * kv_vecs;
            const uint row = base + rr;
            if (args.cache_f16 != 0u) {
                device const half4 *src =
                    (device const half4 *)((device const half *)kv_lora_cache +
                        (uint64_t)row * args.kv_lora_dim);
                kv_shared[off] = src[vv];
            } else {
                device const float4 *src =
                    (device const float4 *)((device const float *)kv_lora_cache +
                        (uint64_t)row * args.kv_lora_dim);
                kv_shared[off] = (half4)src[vv];
            }
        }
        for (uint off = tid; off < rows * rope_vecs; off += 256u) {
            const uint rr = off / rope_vecs;
            const uint vv = off - rr * rope_vecs;
            const uint r = vv * 4u;
            const uint row = base + rr;
            const uint64_t rope_base = (uint64_t)row * args.qk_rope;
            const float2 y0 =
                glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                 rope_base,
                                                 r,
                                                 row,
                                                 args.qk_rope,
                                                 args.cache_f16,
                                                 args.freq_base,
                                                 args.freq_scale,
                                                 args.ext_factor,
                                                 args.attn_factor,
                                                 corr_dims[0],
                                                 corr_dims[1]);
            const float2 y1 =
                glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                 rope_base,
                                                 r + 2u,
                                                 row,
                                                 args.qk_rope,
                                                 args.cache_f16,
                                                 args.freq_base,
                                                 args.freq_scale,
                                                 args.ext_factor,
                                                 args.attn_factor,
                                                 corr_dims[0],
                                                 corr_dims[1]);
            rope_shared[off] = float4(y0.x, y0.y, y1.x, y1.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0u; rr < rows; rr++) {
            threadgroup const half4 *kv_row = kv_shared + rr * kv_vecs;
            threadgroup const float4 *rope_row = rope_shared + rr * rope_vecs;
            float partial = 0.0f;
            if (valid_head) {
                partial += dot(low0, (float4)kv_row[lane + 0u]);
                partial += dot(low1, (float4)kv_row[lane + 32u]);
                partial += dot(low2, (float4)kv_row[lane + 64u]);
                partial += dot(low3, (float4)kv_row[lane + 96u]);
                if (lane < rope_vecs) {
                    partial += dot(qrope, rope_row[lane]);
                }
            }
            const float sum = simd_sum(partial);
            const float score = valid_head ? sum * args.scale : -FLT_MAX / 2.0f;
            if (valid_head) {
                const float new_m = max(M, score);
                const float old_scale = exp(M - new_m);
                const float row_scale = exp(score - new_m);
                o0 = o0 * old_scale + (float4)kv_row[lane + 0u] * row_scale;
                o1 = o1 * old_scale + (float4)kv_row[lane + 32u] * row_scale;
                o2 = o2 * old_scale + (float4)kv_row[lane + 64u] * row_scale;
                o3 = o3 * old_scale + (float4)kv_row[lane + 96u] * row_scale;
                S = S * old_scale + row_scale;
                M = new_m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_head) {
        const float inv_s = S > 0.0f ? 1.0f / S : 0.0f;
        device float4 *out4 =
            (device float4 *)(lora_out +
                ((uint64_t)token * args.n_head + head) *
                    args.kv_lora_dim * sizeof(float));
        out4[lane + 0u] = o0 * inv_s;
        out4[lane + 32u] = o1 * inv_s;
        out4[lane + 64u] = o2 * inv_s;
        out4[lane + 96u] = o3 * inv_s;
    }
}

typedef decltype(kernel_glm_attention_indexed_batch_lora_group8_vec_causal_impl<false>)
        glm_attention_indexed_batch_lora_group8_vec_causal_t;

template [[host_name("kernel_glm_attention_indexed_batch_lora_group8_vec_causal")]]
kernel glm_attention_indexed_batch_lora_group8_vec_causal_t
kernel_glm_attention_indexed_batch_lora_group8_vec_causal_impl<false>;

template [[host_name("kernel_glm_attention_indexed_batch_lora_group8_vec_causal_fullheads")]]
kernel glm_attention_indexed_batch_lora_group8_vec_causal_t
kernel_glm_attention_indexed_batch_lora_group8_vec_causal_impl<true>;

kernel void kernel_glm_attention_indexed_batch_group8(
        constant ds4_metal_args_glm_attention_indexed_batch & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const char *value_weight,
        device const uint32_t *selected,
        device char *heads,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]]) {
    const uint token = tgpig.y;
    if (token >= args.n_tokens || args.n_selected == 0u) return;

    constexpr uint group_heads = 8u;
    constexpr uint stage_rows = 8u;
    const uint tid = (uint)tid_u;
    const uint lane = (uint)lane_u;
    const uint head_in_group = (uint)sg_u;
    const uint head = tgpig.x * group_heads + head_in_group + args.head_base;
    const bool valid_head = head < args.n_head;
    const uint safe_head = valid_head ? head : 0u;

    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint64_t q_token_stride = (uint64_t)args.n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride = (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);
    const uint64_t heads_token_stride = (uint64_t)args.n_head * args.value_dim * sizeof(float);

    threadgroup half *kv_shared = (threadgroup half *)scratch;
    threadgroup half *rope_shared = kv_shared + stage_rows * args.kv_lora_dim;
    threadgroup float *lora_sums =
        (threadgroup float *)(rope_shared + stage_rows * args.qk_rope);
    threadgroup float *head_lora = lora_sums + head_in_group * args.kv_lora_dim;

    device const float *qh =
        (device const float *)(q +
            (uint64_t)token * q_token_stride +
            (uint64_t)safe_head * qk_dim * sizeof(float));
    device const float *low =
        (device const float *)(qk_low +
            (uint64_t)token * low_token_stride +
            (uint64_t)safe_head * args.kv_lora_dim * sizeof(float));
    device const uint32_t *token_selected =
        selected + (uint64_t)token * args.n_selected;

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }

    constexpr uint max_low_cache = 16u;
    constexpr uint max_qrope_cache = 4u;
    const bool use_low_cache = args.kv_lora_dim <= max_low_cache * 32u;
    const bool use_qrope_cache = args.qk_rope <= max_qrope_cache * 32u;
    half low_cache[max_low_cache];
    half qrope_cache[max_qrope_cache];
    for (uint k = 0u; k < max_low_cache; k++) {
        const uint j = lane + k * 32u;
        low_cache[k] = (valid_head && use_low_cache && j < args.kv_lora_dim) ?
            (half)low[j] : (half)0.0f;
    }
    for (uint k = 0u; k < max_qrope_cache; k++) {
        const uint r = lane + k * 32u;
        qrope_cache[k] = (valid_head && use_qrope_cache && r < args.qk_rope) ?
            (half)qh[args.qk_nope + r] : (half)0.0f;
    }

    for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
        head_lora[j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float M = -INFINITY;
    float S = 0.0f;
    for (uint base = 0u; base < args.n_selected; base += stage_rows) {
        const uint rows = min(stage_rows, args.n_selected - base);
        const uint kv_count = rows * args.kv_lora_dim;
        const uint rope_pairs = args.qk_rope >> 1;
        const uint rope_count = rows * rope_pairs;

        for (uint idx = tid; idx < kv_count; idx += 256u) {
            const uint rr = idx / args.kv_lora_dim;
            const uint j = idx - rr * args.kv_lora_dim;
            const uint row = token_selected[base + rr];
            kv_shared[idx] = (row < args.cache_cap)
                ? (half)core_cache_load_f32_or_f16(kv_lora_cache,
                                                  (uint64_t)row * args.kv_lora_dim + j,
                                                  args.cache_f16)
                : (half)0.0f;
        }
        for (uint idx = tid; idx < rope_count; idx += 256u) {
            const uint rr = idx / rope_pairs;
            const uint pair = idx - rr * rope_pairs;
            const uint r = pair * 2u;
            const uint row = token_selected[base + rr];
            threadgroup half *rope_row = rope_shared + rr * args.qk_rope;
            if (row < args.cache_cap) {
                const float2 y = glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                                   (uint64_t)row * args.qk_rope,
                                                                   r,
                                                                   row,
                                                                   args.qk_rope,
                                                                   args.cache_f16,
                                                                   args.freq_base,
                                                                   args.freq_scale,
                                                                   args.ext_factor,
                                                                   args.attn_factor,
                                                                   corr_dims[0],
                                                                   corr_dims[1]);
                rope_row[r] = (half)y.x;
                rope_row[r + 1u] = (half)y.y;
            } else {
                rope_row[r] = (half)0.0f;
                rope_row[r + 1u] = (half)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0u; rr < rows; rr++) {
            const uint row = token_selected[base + rr];
            const bool valid_row = row < args.cache_cap;
            float partial = 0.0f;
            if (valid_head && valid_row) {
                threadgroup const half *kv_row = kv_shared + rr * args.kv_lora_dim;
                threadgroup const half *rope_row = rope_shared + rr * args.qk_rope;
                if (use_low_cache) {
                    for (uint k = 0u; k < max_low_cache; k++) {
                        const uint j = lane + k * 32u;
                        if (j < args.kv_lora_dim) {
                            partial += (float)(low_cache[k] * kv_row[j]);
                        }
                    }
                } else {
                    for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
                        partial += low[j] * (float)kv_row[j];
                    }
                }
                if (use_qrope_cache) {
                    for (uint k = 0u; k < max_qrope_cache; k++) {
                        const uint r = lane + k * 32u;
                        if (r < args.qk_rope) {
                            partial += (float)(qrope_cache[k] * rope_row[r]);
                        }
                    }
                } else {
                    for (uint r = lane; r < args.qk_rope; r += 32u) {
                        partial += qh[args.qk_nope + r] * (float)rope_row[r];
                    }
                }
            }

            const float sum = simd_sum(partial);
            const float score = (valid_head && valid_row) ? sum * args.scale : -INFINITY;
            if (valid_head && valid_row) {
                threadgroup const half *kv_row = kv_shared + rr * args.kv_lora_dim;
                const float old_m = M;
                const float new_m = max(M, score);
                const float old_scale = (old_m == -INFINITY) ? 0.0f : exp(old_m - new_m);
                const float row_scale = exp(score - new_m);
                S = S * old_scale + row_scale;
                for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
                    head_lora[j] = head_lora[j] * old_scale + row_scale * (float)kv_row[j];
                }
                M = new_m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_s = (valid_head && S > 0.0f) ? 1.0f / S : 0.0f;
    for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
        head_lora[j] *= inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_head) {
        if (args.value_type == 1u) {
            const uint64_t offset =
                (uint64_t)token *
                    ((uint64_t)args.n_head * args.kv_lora_dim * sizeof(float)) +
                (uint64_t)head * args.kv_lora_dim * sizeof(float);
            device float *out =
                (device float *)(heads + offset);
            for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
                out[j] = head_lora[j];
            }
            return;
        }
        device float *out =
            (device float *)(heads +
                (uint64_t)token * heads_token_stride +
                (uint64_t)head * args.value_dim * sizeof(float));
        for (uint d = lane; d < args.value_dim; d += 32u) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            out[d] = glm_quant_dot_row_tg_f32(args.value_type, row, head_lora, args.kv_lora_dim);
        }
    }
}

kernel void kernel_glm_attention_indexed_batch_q2_group4(
        constant ds4_metal_args_glm_attention_indexed_batch & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const char *value_weight,
        device const uint32_t *selected,
        device char *heads,
        threadgroup uint *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]]) {
    const uint token0 = tgpig.y * 2u;
    if (token0 >= args.n_tokens || args.n_selected == 0u) return;

    constexpr uint group_heads = 4u;
    constexpr uint stage_rows = 4u;
    constexpr uint group_threads = 128u;
    const uint token1 = token0 + 1u;
    const bool valid1 = token1 < args.n_tokens;
    const uint tid = (uint)tid_u;
    const uint lane = (uint)lane_u;
    const uint head_in_group = (uint)sg_u;
    const uint head = tgpig.x * group_heads + head_in_group + args.head_base;
    const bool valid_head = head < args.n_head;
    const uint safe_head = valid_head ? head : 0u;

    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint64_t q_token_stride = (uint64_t)args.n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride = (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);
    const uint64_t heads_token_stride = (uint64_t)args.n_head * args.value_dim * sizeof(float);

    const uint bit_words = (args.cache_cap + 31u) >> 5;
    threadgroup atomic_uint *member_bits = (threadgroup atomic_uint *)scratch;
    threadgroup half *kv_shared = (threadgroup half *)(scratch + bit_words);
    threadgroup half *rope_shared = kv_shared + stage_rows * args.kv_lora_dim;
    threadgroup float *lora_sums =
        (threadgroup float *)(rope_shared + stage_rows * args.qk_rope);
    threadgroup float *head_lora0 = lora_sums + head_in_group * args.kv_lora_dim;
    threadgroup float *head_lora1 =
        lora_sums + (group_heads + head_in_group) * args.kv_lora_dim;

    const uint safe_token1 = valid1 ? token1 : token0;
    device const float *qh0 =
        (device const float *)(q +
            (uint64_t)token0 * q_token_stride +
            (uint64_t)safe_head * qk_dim * sizeof(float));
    device const float *qh1 =
        (device const float *)(q +
            (uint64_t)safe_token1 * q_token_stride +
            (uint64_t)safe_head * qk_dim * sizeof(float));
    device const float *low0 =
        (device const float *)(qk_low +
            (uint64_t)token0 * low_token_stride +
            (uint64_t)safe_head * args.kv_lora_dim * sizeof(float));
    device const float *low1 =
        (device const float *)(qk_low +
            (uint64_t)safe_token1 * low_token_stride +
            (uint64_t)safe_head * args.kv_lora_dim * sizeof(float));
    device const uint32_t *selected0 = selected + (uint64_t)token0 * args.n_selected;
    device const uint32_t *selected1 = selected + (uint64_t)safe_token1 * args.n_selected;

    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }

    constexpr uint max_low_cache = 16u;
    constexpr uint max_qrope_cache = 4u;
    const bool use_low_cache = args.kv_lora_dim <= max_low_cache * 32u;
    const bool use_qrope_cache = args.qk_rope <= max_qrope_cache * 32u;
    half low_cache0[max_low_cache];
    half low_cache1[max_low_cache];
    half qrope_cache0[max_qrope_cache];
    half qrope_cache1[max_qrope_cache];
    for (uint k = 0u; k < max_low_cache; k++) {
        const uint j = lane + k * 32u;
        low_cache0[k] = (valid_head && use_low_cache && j < args.kv_lora_dim) ?
            (half)low0[j] : (half)0.0f;
        low_cache1[k] = (valid_head && valid1 && use_low_cache && j < args.kv_lora_dim) ?
            (half)low1[j] : (half)0.0f;
    }
    for (uint k = 0u; k < max_qrope_cache; k++) {
        const uint r = lane + k * 32u;
        qrope_cache0[k] = (valid_head && use_qrope_cache && r < args.qk_rope) ?
            (half)qh0[args.qk_nope + r] : (half)0.0f;
        qrope_cache1[k] = (valid_head && valid1 && use_qrope_cache && r < args.qk_rope) ?
            (half)qh1[args.qk_nope + r] : (half)0.0f;
    }

    for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
        head_lora0[j] = 0.0f;
        if (valid1) head_lora1[j] = 0.0f;
    }
    for (uint i = tid; i < bit_words; i += group_threads) {
        atomic_store_explicit(member_bits + i, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < args.n_selected; s += group_threads) {
        const uint row = selected0[s];
        if (row < args.cache_cap) {
            const uint mask = 1u << (row & 31u);
            atomic_fetch_or_explicit(member_bits + (row >> 5), mask, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float M0 = -INFINITY;
    float S0 = 0.0f;
    float M1 = -INFINITY;
    float S1 = 0.0f;

    if (valid1) {
        for (uint base = 0u; base < args.n_selected; base += stage_rows) {
            const uint rows = min(stage_rows, args.n_selected - base);
            const uint kv_count = rows * args.kv_lora_dim;
            const uint rope_pairs = args.qk_rope >> 1;
            const uint rope_count = rows * rope_pairs;

            for (uint idx = tid; idx < kv_count; idx += 256u) {
                const uint rr = idx / args.kv_lora_dim;
                const uint j = idx - rr * args.kv_lora_dim;
                const uint row = selected1[base + rr];
                kv_shared[idx] = (row < args.cache_cap)
                    ? (half)core_cache_load_f32_or_f16(kv_lora_cache,
                                                      (uint64_t)row * args.kv_lora_dim + j,
                                                      args.cache_f16)
                    : (half)0.0f;
            }
            for (uint idx = tid; idx < rope_count; idx += 256u) {
                const uint rr = idx / rope_pairs;
                const uint pair = idx - rr * rope_pairs;
                const uint r = pair * 2u;
                const uint row = selected1[base + rr];
                threadgroup half *rope_row = rope_shared + rr * args.qk_rope;
                if (row < args.cache_cap) {
                    const float2 y = glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                                       (uint64_t)row * args.qk_rope,
                                                                       r,
                                                                       row,
                                                                       args.qk_rope,
                                                                       args.cache_f16,
                                                                       args.freq_base,
                                                                       args.freq_scale,
                                                                       args.ext_factor,
                                                                       args.attn_factor,
                                                                       corr_dims[0],
                                                                       corr_dims[1]);
                    rope_row[r] = (half)y.x;
                    rope_row[r + 1u] = (half)y.y;
                } else {
                    rope_row[r] = (half)0.0f;
                    rope_row[r + 1u] = (half)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint rr = 0u; rr < rows; rr++) {
                const uint row = selected1[base + rr];
                const bool valid_row = row < args.cache_cap;
                const bool in_token0 = valid_row &&
                    ((atomic_load_explicit(member_bits + (row >> 5),
                                           memory_order_relaxed) &
                      (1u << (row & 31u))) != 0u);
                threadgroup const half *kv_row = kv_shared + rr * args.kv_lora_dim;
                threadgroup const half *rope_row = rope_shared + rr * args.qk_rope;

                float partial0 = 0.0f;
                float partial1 = 0.0f;
                if (valid_head && valid_row) {
                    if (use_low_cache) {
                        for (uint k = 0u; k < max_low_cache; k++) {
                            const uint j = lane + k * 32u;
                            if (j < args.kv_lora_dim) {
                                const half kv = kv_row[j];
                                if (in_token0) partial0 += (float)(low_cache0[k] * kv);
                                partial1 += (float)(low_cache1[k] * kv);
                            }
                        }
                    } else {
                        for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
                            const float kv = (float)kv_row[j];
                            if (in_token0) partial0 += low0[j] * kv;
                            partial1 += low1[j] * kv;
                        }
                    }
                    if (use_qrope_cache) {
                        for (uint k = 0u; k < max_qrope_cache; k++) {
                            const uint r = lane + k * 32u;
                            if (r < args.qk_rope) {
                                const half kv = rope_row[r];
                                if (in_token0) partial0 += (float)(qrope_cache0[k] * kv);
                                partial1 += (float)(qrope_cache1[k] * kv);
                            }
                        }
                    } else {
                        for (uint r = lane; r < args.qk_rope; r += 32u) {
                            const float kv = (float)rope_row[r];
                            if (in_token0) partial0 += qh0[args.qk_nope + r] * kv;
                            partial1 += qh1[args.qk_nope + r] * kv;
                        }
                    }
                }

                const float sum0 = simd_sum(partial0);
                const float sum1 = simd_sum(partial1);
                const float score0 = (valid_head && in_token0) ? sum0 * args.scale : -INFINITY;
                const float score1 = (valid_head && valid_row) ? sum1 * args.scale : -INFINITY;
                if (valid_head && in_token0) {
                    const float new_m = max(M0, score0);
                    const float old_scale = (M0 == -INFINITY) ? 0.0f : exp(M0 - new_m);
                    const float row_scale = exp(score0 - new_m);
                    S0 = S0 * old_scale + row_scale;
                    for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
                        head_lora0[j] = head_lora0[j] * old_scale + row_scale * (float)kv_row[j];
                    }
                    M0 = new_m;
                }
                if (valid_head && valid_row) {
                    const float new_m = max(M1, score1);
                    const float old_scale = (M1 == -INFINITY) ? 0.0f : exp(M1 - new_m);
                    const float row_scale = exp(score1 - new_m);
                    S1 = S1 * old_scale + row_scale;
                    for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
                        head_lora1[j] = head_lora1[j] * old_scale + row_scale * (float)kv_row[j];
                    }
                    M1 = new_m;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = tid; i < bit_words; i += group_threads) {
            atomic_store_explicit(member_bits + i, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = tid; s < args.n_selected; s += group_threads) {
            const uint row = selected1[s];
            if (row < args.cache_cap) {
                const uint mask = 1u << (row & 31u);
                atomic_fetch_or_explicit(member_bits + (row >> 5), mask, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint base = 0u; base < args.n_selected; base += stage_rows) {
        const uint rows = min(stage_rows, args.n_selected - base);
        const uint kv_count = rows * args.kv_lora_dim;
        const uint rope_pairs = args.qk_rope >> 1;
        const uint rope_count = rows * rope_pairs;

        for (uint idx = tid; idx < kv_count; idx += 256u) {
            const uint rr = idx / args.kv_lora_dim;
            const uint j = idx - rr * args.kv_lora_dim;
            const uint row = selected0[base + rr];
            kv_shared[idx] = (row < args.cache_cap)
                ? (half)core_cache_load_f32_or_f16(kv_lora_cache,
                                                  (uint64_t)row * args.kv_lora_dim + j,
                                                  args.cache_f16)
                : (half)0.0f;
        }
        for (uint idx = tid; idx < rope_count; idx += 256u) {
            const uint rr = idx / rope_pairs;
            const uint pair = idx - rr * rope_pairs;
            const uint r = pair * 2u;
            const uint row = selected0[base + rr];
            threadgroup half *rope_row = rope_shared + rr * args.qk_rope;
            if (row < args.cache_cap) {
                const float2 y = glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                                   (uint64_t)row * args.qk_rope,
                                                                   r,
                                                                   row,
                                                                   args.qk_rope,
                                                                   args.cache_f16,
                                                                   args.freq_base,
                                                                   args.freq_scale,
                                                                   args.ext_factor,
                                                                   args.attn_factor,
                                                                   corr_dims[0],
                                                                   corr_dims[1]);
                rope_row[r] = (half)y.x;
                rope_row[r + 1u] = (half)y.y;
            } else {
                rope_row[r] = (half)0.0f;
                rope_row[r + 1u] = (half)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0u; rr < rows; rr++) {
            const uint row = selected0[base + rr];
            const bool valid_row = row < args.cache_cap;
            const bool in_token1 = valid1 && valid_row &&
                ((atomic_load_explicit(member_bits + (row >> 5),
                                       memory_order_relaxed) &
                  (1u << (row & 31u))) != 0u);
            const bool take0 = valid_row && !in_token1;
            threadgroup const half *kv_row = kv_shared + rr * args.kv_lora_dim;
            threadgroup const half *rope_row = rope_shared + rr * args.qk_rope;

            float partial0 = 0.0f;
            if (valid_head && take0) {
                if (use_low_cache) {
                    for (uint k = 0u; k < max_low_cache; k++) {
                        const uint j = lane + k * 32u;
                        if (j < args.kv_lora_dim) {
                            partial0 += (float)(low_cache0[k] * kv_row[j]);
                        }
                    }
                } else {
                    for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
                        partial0 += low0[j] * (float)kv_row[j];
                    }
                }
                if (use_qrope_cache) {
                    for (uint k = 0u; k < max_qrope_cache; k++) {
                        const uint r = lane + k * 32u;
                        if (r < args.qk_rope) {
                            partial0 += (float)(qrope_cache0[k] * rope_row[r]);
                        }
                    }
                } else {
                    for (uint r = lane; r < args.qk_rope; r += 32u) {
                        partial0 += qh0[args.qk_nope + r] * (float)rope_row[r];
                    }
                }
            }

            const float sum0 = simd_sum(partial0);
            const float score0 = (valid_head && take0) ? sum0 * args.scale : -INFINITY;
            if (valid_head && take0) {
                const float new_m = max(M0, score0);
                const float old_scale = (M0 == -INFINITY) ? 0.0f : exp(M0 - new_m);
                const float row_scale = exp(score0 - new_m);
                S0 = S0 * old_scale + row_scale;
                for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
                    head_lora0[j] = head_lora0[j] * old_scale + row_scale * (float)kv_row[j];
                }
                M0 = new_m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_s0 = (valid_head && S0 > 0.0f) ? 1.0f / S0 : 0.0f;
    const float inv_s1 = (valid_head && valid1 && S1 > 0.0f) ? 1.0f / S1 : 0.0f;
    for (uint j = lane; j < args.kv_lora_dim; j += 32u) {
        head_lora0[j] *= inv_s0;
        if (valid1) head_lora1[j] *= inv_s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_head) {
        device float *out0 =
            (device float *)(heads +
                (uint64_t)token0 * heads_token_stride +
                (uint64_t)head * args.value_dim * sizeof(float));
        device float *out1 =
            (device float *)(heads +
                (uint64_t)safe_token1 * heads_token_stride +
                (uint64_t)head * args.value_dim * sizeof(float));
        for (uint d = lane; d < args.value_dim; d += 32u) {
            device const char *row =
                value_weight + ((uint64_t)head * args.value_dim + d) * args.value_row_bytes;
            out0[d] = glm_quant_dot_row_tg_f32(args.value_type, row, head_lora0, args.kv_lora_dim);
            if (valid1) {
                out1[d] = glm_quant_dot_row_tg_f32(args.value_type, row, head_lora1, args.kv_lora_dim);
            }
        }
    }
}

struct ds4_metal_args_glm53_dfly_acorr_block {
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t slot;
    uint32_t bias_stride;
    float    scale;
};

/* layer: own: GLM-5.3 DFly2 attentive hidden correction gated intra-block latent read */
kernel void kernel_glm53_dfly_acorr_block_add(
        constant ds4_metal_args_glm53_dfly_acorr_block & args [[buffer(0)]],
        device float                                   * ctx_read [[buffer(1)]],
        device const float                             * q_abs [[buffer(2)]],
        device const float                             * block_latents [[buffer(3)]],
        device const float                             * gate_logits [[buffer(4)]],
        device const float                             * block_gate_bias [[buffer(5)]],
        device const float                             * block_rel_bias [[buffer(6)]],
        device const float                             * block_sink [[buffer(7)]],
        uint3                                            tgpig [[threadgroup_position_in_grid]],
        ushort                                           tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    if (h >= args.n_head) return;
    const uint D = args.kv_lora_dim;
    const uint n_keys = args.slot + 1u;
    if (n_keys == 0u || n_keys > 16u) return;
    const uint lane = (uint)tiisg;
    device const float *qh = q_abs + (uint64_t)h * D;
    device float *out = ctx_read + (uint64_t)h * D;

    float logits[16];
    const uint bias_base = h * args.bias_stride;
    float m = block_sink[h];
    for (uint k = 0u; k < n_keys; k++) {
        device const float *bk = block_latents + (uint64_t)k * D;
        float dot = 0.0f;
        for (uint j = lane; j < D; j += 32u) {
            dot += qh[j] * bk[j];
        }
        const float s = simd_sum(dot) * args.scale + block_rel_bias[bias_base + (args.slot - k)];
        logits[k] = s;
        m = max(m, s);
    }

    float denom = exp(block_sink[h] - m);
    float w[16];
    for (uint k = 0u; k < n_keys; k++) {
        const float wk = exp(logits[k] - m);
        w[k] = wk;
        denom += wk;
    }
    const float inv_denom = denom > 0.0f ? 1.0f / denom : 0.0f;
    const float g = tanh(gate_logits[h] + block_gate_bias[bias_base + args.slot]);
    const float gw = g * inv_denom;

    for (uint j = lane; j < D; j += 32u) {
        float acc = 0.0f;
        for (uint k = 0u; k < n_keys; k++) {
            acc += w[k] * block_latents[(uint64_t)k * D + j];
        }
        out[j] += gw * acc;
    }
}

/* layer: faster than core: GLM-5.3 2-row/simdgroup grouped Q4_K gate+up+SwiGLU halves x loads at 0-ULP verify/DFly2 parity */
kernel void kernel_glm53_moe_q4k_pair_grouped_nr2(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const ds4_core_moe_few_group_buf *grp_buf,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 2;
    constexpr uint NR0 = 2u;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * NR0;
    const uint u = tgpig.y;
    if (row0 >= args.mid_dim || u >= grp_buf->n_groups) return;

    device const ds4_core_moe_few_group_entry &entry = grp_buf->entries[u];
    const int expert = entry.expert;
    const uint count = entry.count;
    if (expert < 0) {
        if (tiisg == 0u) {
            for (uint m = 0u; m < count; m++) {
                const uint p = (uint)entry.tok_slot[m];
                const uint tok = p / args.n_expert_used;
                const uint slot = p - tok * args.n_expert_used;
                const uint64_t mbase = (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim;
                for (uint r = 0u; r < NR0 && row0 + r < args.mid_dim; r++) {
                    mid[mbase + row0 + r] = 0.0f;
                }
            }
        }
        return;
    }

    if (count == 1u) {
        const uint p0 = (uint)entry.tok_slot[0];
        const uint tok0 = p0 / args.n_expert_used;
        const uint slot0 = p0 - tok0 * args.n_expert_used;
        core_moe_q4_K_pair_swiglu_simd_f32_impl<2>(
            args, gate, up, x, weights, mid, scratch,
            uint3(tgpig.x, slot0, tok0), slot0, tok0, (uint64_t)p0, expert, tiisg, sgitg);
        return;
    }

    const int nb = (int)(args.in_dim / 256u);
    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const uint64_t expert_gate = (uint64_t)(uint)expert * args.gate_expert_bytes;
    const uint64_t expert_up = (uint64_t)(uint)expert * args.up_expert_bytes;

    #pragma nounroll
    for (uint m0 = 0u; m0 < count; m0 += 4u) {
        const uint mc = min(4u, count - m0);
        uint pm[4];
        uint64_t mbase[4];
        device const float *yb_base[4];
        for (short m = 0; m < 4; ++m) {
            const uint p = (uint)m < mc ? (uint)entry.tok_slot[m0 + (uint)m] : (uint)entry.tok_slot[m0];
            const uint tok = p / args.n_expert_used;
            const uint slot = p - tok * args.n_expert_used;
            pm[m] = p;
            mbase[m] = (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim;
            yb_base[m] = x + (uint64_t)tok * args.in_dim + 64 * iq + 8 * ir;
        }
        for (uint r = 0u; r < NR0 && row0 + r < args.mid_dim; r++) {
            const uint row = row0 + r;
            device const block_q4_K *xg =
                (device const block_q4_K *)(gate + expert_gate + (uint64_t)row * args.gate_row_bytes);
            device const block_q4_K *xu =
                (device const block_q4_K *)(up + expert_up + (uint64_t)row * args.up_row_bytes);
            float g[4] = {0.f, 0.f, 0.f, 0.f};
            float ua[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ib = ix; ib < nb; ib += 4) {
                core_moe_q4_K_block_unpacked wg, wu;
                core_moe_q4_K_block_load(xg + ib, iq, ir, wg);
                core_moe_q4_K_block_load(xu + ib, iq, ir, wu);
                const uint64_t boff = (uint64_t)ib * 256u;
                for (short m = 0; m < 4; ++m) {
                    if ((uint)m < mc) {
                        float yl[16], yh[16];
                        float4 sumy;
                        core_moe_q4_K_load_y(yb_base[m] + boff, yl, yh, sumy);
                        core_moe_q4_K_block_accum_unpacked(g[m], wg, yl, yh, sumy);
                        core_moe_q4_K_block_accum_unpacked(ua[m], wu, yl, yh, sumy);
                    }
                }
            }
            for (short m = 0; m < 4; ++m) {
                if ((uint)m < mc) {
                    const float gv = simd_sum(g[m]);
                    const float uv = simd_sum(ua[m]);
                    if (tiisg == 0u) {
                        mid[mbase[m] + row] =
                            core_moe_pair_swiglu(gv, uv, args.swiglu_clamp) * weights[pm[m]];
                    }
                }
            }
        }
    }
    (void)scratch;
}

/* layer: faster than core: GLM-5.3 4-row/simdgroup grouped Q4_K down reuses mid activations 4x on singletons at 0-ULP */
kernel void kernel_glm53_moe_q4k_down_grouped_nr4(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const ds4_core_moe_few_group_buf *grp_buf,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 2;
    constexpr uint NR0 = 4u;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * NR0;
    const uint u = tgpig.y;
    if (row0 >= args.out_dim || u >= grp_buf->n_groups) return;

    device const ds4_core_moe_few_group_entry &entry = grp_buf->entries[u];
    const int expert = entry.expert;
    if (expert < 0) return;
    const uint count = entry.count;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int nb = (int)(args.mid_dim / 256u);
    device const char *base = down + (uint64_t)(uint)expert * args.down_expert_bytes;

    if (count == 1u) {
        const uint p0 = (uint)entry.tok_slot[0];
        const uint tok0 = p0 / args.n_expert_used;
        const uint slot0 = p0 - tok0 * args.n_expert_used;
        device const float *y4 = mid + (uint64_t)tok0 * args.mid_token_stride +
            (uint64_t)slot0 * args.mid_dim + ix * 256 + 64 * iq + 8 * ir;
        float sumf[NR0] = {0.f, 0.f, 0.f, 0.f};
        for (int ib = ix; ib < nb; ib += 4) {
            float yl[16], yh[16];
            float4 sumy;
            core_moe_q4_K_load_y(y4, yl, yh, sumy);
            for (uint r = 0u; r < NR0 && row0 + r < args.out_dim; r++) {
                device const block_q4_K *xr =
                    (device const block_q4_K *)(base + (uint64_t)(row0 + r) * args.down_row_bytes);
                core_moe_q4_K_block_unpacked w;
                core_moe_q4_K_block_load(xr + ib, iq, ir, w);
                core_moe_q4_K_block_accum_unpacked(sumf[r], w, yl, yh, sumy);
            }
            y4 += 4 * 256;
        }
        device float *dst = part + (uint64_t)p0 * args.out_dim + row0;
        for (uint r = 0u; r < NR0 && row0 + r < args.out_dim; r++) {
            const float rv = simd_sum(sumf[r]);
            if (tiisg == 0u) dst[r] = rv;
        }
        return;
    }

    #pragma nounroll
    for (uint m0 = 0u; m0 < count; m0 += 4u) {
        const uint mc = min(4u, count - m0);
        uint pm[4];
        device const float *yb_base[4];
        for (short m = 0; m < 4; ++m) {
            const uint p = (uint)m < mc ? (uint)entry.tok_slot[m0 + (uint)m] : (uint)entry.tok_slot[m0];
            const uint tok = p / args.n_expert_used;
            const uint slot = p - tok * args.n_expert_used;
            pm[m] = p;
            yb_base[m] = mid + (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim + 64 * iq + 8 * ir;
        }
        for (uint r = 0u; r < NR0 && row0 + r < args.out_dim; r++) {
            const uint row = row0 + r;
            device const block_q4_K *xd =
                (device const block_q4_K *)(base + (uint64_t)row * args.down_row_bytes);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ib = ix; ib < nb; ib += 4) {
                core_moe_q4_K_block_unpacked w;
                core_moe_q4_K_block_load(xd + ib, iq, ir, w);
                const uint64_t boff = (uint64_t)ib * 256u;
                for (short m = 0; m < 4; ++m) {
                    if ((uint)m < mc) {
                        float yl[16], yh[16];
                        float4 sumy;
                        core_moe_q4_K_load_y(yb_base[m] + boff, yl, yh, sumy);
                        core_moe_q4_K_block_accum_unpacked(acc[m], w, yl, yh, sumy);
                    }
                }
            }
            for (short m = 0; m < 4; ++m) {
                if ((uint)m < mc) {
                    const float rv = simd_sum(acc[m]);
                    if (tiisg == 0u) part[(uint64_t)pm[m] * args.out_dim + row] = rv;
                }
            }
        }
    }
}

struct ds4_metal_args_glm53_dfly_keys {
    uint32_t at;
    uint32_t n;
    uint32_t sel_width;
    uint32_t ac_src_layer;
    uint32_t src_row[3];
    uint32_t picked[3];
};

/* layer: own: GLM-5.3 DFly2 3-layer sparse key + causal tail + ac_sel builder without blit encoders */
kernel void kernel_glm53_dfly_build_indexed_keys(
        constant ds4_metal_args_glm53_dfly_keys &args [[buffer(0)]],
        device const uint32_t *sel0 [[buffer(1)]],
        device const uint32_t *sel1 [[buffer(2)]],
        device const uint32_t *sel2 [[buffer(3)]],
        device uint32_t *keys0 [[buffer(4)]],
        device uint32_t *keys1 [[buffer(5)]],
        device uint32_t *keys2 [[buffer(6)]],
        device uint32_t *ac_sel [[buffer(7)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint col = tgpig.x * 256u + tid;
    const uint q = tgpig.y;
    const uint il = tgpig.z;
    if (il >= 3u || q >= args.n) return;
    const uint picked = args.picked[il];
    const uint kw = picked + args.n;
    if (col >= kw) return;
    device const uint32_t *sel = il == 0u ? sel0 : (il == 1u ? sel1 : sel2);
    device uint32_t *keys = il == 0u ? keys0 : (il == 1u ? keys1 : keys2);
    uint32_t val;
    if (col < picked) {
        val = sel[(uint64_t)args.src_row[il] * args.sel_width + col];
        if (q == 0u && il == args.ac_src_layer) ac_sel[col] = val;
    } else {
        const uint k = col - picked;
        val = k <= q ? (args.at + k) : 0xffffffffu;
    }
    keys[(uint64_t)q * kw + col] = val;
}

