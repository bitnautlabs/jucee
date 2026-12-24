struct ds4_metal_args_muse_softcap {
    uint32_t n;
    float scale;
    float cap;
};

kernel void kernel_muse_logit_softcap(
        constant ds4_metal_args_muse_softcap &args,
        device float *x,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    x[gid] = args.cap * tanh(x[gid] * args.scale / args.cap);
}

struct ds4_metal_muse_attn_row {
    uint64_t k_addr;
    uint64_t v_addr;
    uint32_t pos;
    uint32_t cap;
    uint32_t row_idx;
    uint32_t r_splits;
};

struct ds4_metal_args_muse_attn_prep {
    uint32_t n_rows;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t sliding;
    float eps;
    float freq_base;
    ds4_metal_muse_attn_row rows[48];
};

struct ds4_metal_args_muse_attn_decode {
    uint32_t n_rows;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t sliding;
    uint32_t swa;
    uint32_t max_splits;
    float eps;
    float q_scale_log2e;
    ds4_metal_muse_attn_row rows[48];
};

static inline void muse_attn_store_norm_gate(
        device float2 *heads,
        device const float2 *gate,
        ulong q_off,
        float out0,
        float out1,
        float eps) {
    const float ss = simd_sum(out0 * out0 + out1 * out1);
    const float inv = rsqrt(ss / 64.0f + eps);
    const float2 gv = gate[q_off];
    const float g0 = 1.0f / (1.0f + exp(-gv.x));
    const float g1 = 1.0f / (1.0f + exp(-gv.y));
    heads[q_off] = float2(out0 * inv * g0, out1 * inv * g1);
}

/* layer: own: Muse Spark's head-dim 64 Q/K norm, sliding-only RoPE, and ring KV store across sessions */
kernel void kernel_muse_attn_prep_rows(
        constant ds4_metal_args_muse_attn_prep &args,
        device const float2 *q,
        device const float2 *k,
        device const float2 *v,
        device const float2 *q_norm_w,
        device const float2 *k_norm_w,
        device float2 *qn,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint r = tgpig.y;
    const ushort l = tiisg;
    if (r >= args.n_rows || h >= args.n_head + args.n_head_kv) return;
    const ds4_metal_muse_attn_row row = args.rows[r];
    const uint ridx = row.row_idx;
    if (h < args.n_head) {
        const ulong off = ((ulong)ridx * args.n_head + h) * 32u + l;
        const float2 qv = q[off];
        const float2 wv = q_norm_w[l];
        const float ss = simd_sum(qv.x * qv.x + qv.y * qv.y);
        const float scale = 1.0f / sqrt(ss / 64.0f + args.eps);
        float x0 = (qv.x * scale) * wv.x;
        float x1 = (qv.y * scale) * wv.y;
        if (args.sliding != 0u) {
            const float inv_ndims = -1.0f / 64.0f;
            const int r2 = (int)(2u * (uint)l);
#ifdef DS4_METAL_ROPE_EXP2_LOG2
            const float theta = (float)(int)row.pos * exp2(inv_ndims * (float)r2 * log2(args.freq_base));
#else
            const float theta = (float)(int)row.pos * pow(args.freq_base, inv_ndims * r2);
#endif
            const float c = cos(theta);
            const float s = sin(theta);
            const float rx0 = x0 * c - x1 * s;
            const float rx1 = x0 * s + x1 * c;
            x0 = rx0;
            x1 = rx1;
        }
        qn[off] = float2(x0, x1);
    } else {
        const uint kh = h - args.n_head;
        if (args.sliding == 0u && row.pos >= row.cap) return;
        const uint slot = args.sliding != 0u ? (row.pos % row.cap) : row.pos;
        const ulong src = ((ulong)ridx * args.n_head_kv + kh) * 32u + l;
        const float2 kv = k[src];
        const float2 vv = v[src];
        const float2 wv = k_norm_w[l];
        const float ss = simd_sum(kv.x * kv.x + kv.y * kv.y);
        const float scale = 1.0f / sqrt(ss / 64.0f + args.eps);
        float x0 = (kv.x * scale) * wv.x;
        float x1 = (kv.y * scale) * wv.y;
        if (args.sliding != 0u) {
            const float inv_ndims = -1.0f / 64.0f;
            const int r2 = (int)(2u * (uint)l);
#ifdef DS4_METAL_ROPE_EXP2_LOG2
            const float theta = (float)(int)row.pos * exp2(inv_ndims * (float)r2 * log2(args.freq_base));
#else
            const float theta = (float)(int)row.pos * pow(args.freq_base, inv_ndims * r2);
#endif
            const float c = cos(theta);
            const float s = sin(theta);
            const float rx0 = x0 * c - x1 * s;
            const float rx1 = x0 * s + x1 * c;
            x0 = rx0;
            x1 = rx1;
        }
        const ulong dst = ((ulong)kh * row.cap + slot) * 32u + l;
        ((device half2 *)row.k_addr)[dst] = half2(half(x0), half(x1));
        ((device half2 *)row.v_addr)[dst] = half2(half(vv.x), half(vv.y));
    }
}

static inline void muse_attn_accum(
        constant ds4_metal_args_muse_attn_decode &args,
        const ds4_metal_muse_attn_row row,
        device const float2 *qn,
        uint h,
        uint kh,
        uint k0,
        uint k1,
        uint p0,
        ushort l,
        thread float &m,
        thread float &l_sum,
        thread float &acc0,
        thread float &acc1) {
    m = -INFINITY;
    l_sum = 0.0f;
    acc0 = 0.0f;
    acc1 = 0.0f;
    if (k0 >= k1) return;
    const ulong q_off = ((ulong)row.row_idx * args.n_head + h) * 32u + l;
    const float2 qv = qn[q_off];
    const float q0 = qv.x * args.q_scale_log2e;
    const float q1 = qv.y * args.q_scale_log2e;
    device const half2 *kc = ((device const half2 *)row.k_addr) + (ulong)kh * row.cap * 32u;
    device const half2 *vc = ((device const half2 *)row.v_addr) + (ulong)kh * row.cap * 32u;
    uint slot = args.sliding != 0u ? ((p0 + k0) % row.cap) : (p0 + k0);
    const uint n_iter = k1 - k0;
    for (uint j = 0; j < n_iter; j++) {
        const ulong off = (ulong)slot * 32u + l;
        const half2 kh2 = kc[off];
        const half2 vh2 = vc[off];
        const float score = simd_sum(q0 * (float)kh2.x + q1 * (float)kh2.y);
        const float new_m = max(m, score);
        const float e_old = (m == -INFINITY) ? 0.0f : exp2(m - new_m);
        const float e_new = exp2(score - new_m);
        l_sum = l_sum * e_old + e_new;
        acc0 = acc0 * e_old + e_new * (float)vh2.x;
        acc1 = acc1 * e_old + e_new * (float)vh2.y;
        m = new_m;
        slot += 1u;
        if (args.sliding != 0u && slot == row.cap) slot = 0u;
    }
}

/* layer: own: Muse Spark's head-dim 64 sliding-ring GQA decode fused with sigmoid head RMSNorm-gate */
kernel void kernel_muse_attn_decode_rows_direct(
        constant ds4_metal_args_muse_attn_decode &args,
        device const float2 *qn,
        device const float2 *gate,
        device float2 *heads,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x * 4u + sgitg;
    const uint r = tgpig.y;
    const ushort l = tiisg;
    if (r >= args.n_rows || h >= args.n_head) return;
    const ds4_metal_muse_attn_row row = args.rows[r];
    const uint gqa = args.n_head / args.n_head_kv;
    const uint kh = h / gqa;
    const uint total = row.pos + 1u;
    const uint win = args.sliding != 0u ? (args.swa < row.cap ? args.swa : row.cap) : row.cap;
    const uint k_len = total > win ? win : total;
    const uint p0 = total - k_len;
    float m, l_sum, acc0, acc1;
    muse_attn_accum(args, row, qn, h, kh, 0u, k_len, p0, l, m, l_sum, acc0, acc1);
    const ulong q_off = ((ulong)row.row_idx * args.n_head + h) * 32u + l;
    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    muse_attn_store_norm_gate(heads, gate, q_off, acc0 * inv_l, acc1 * inv_l, args.eps);
}

/* layer: own: Muse Spark's head-dim 64 sliding-ring GQA split-K decode across sessions */
kernel void kernel_muse_attn_decode_rows_split(
        constant ds4_metal_args_muse_attn_decode &args,
        device const float2 *qn,
        device const float2 *gate,
        device float2 *heads,
        device float2 *part_o,
        device float2 *part_ml,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x * 4u + sgitg;
    const uint s = tgpig.y;
    const uint r = tgpig.z;
    const ushort l = tiisg;
    if (r >= args.n_rows || h >= args.n_head) return;
    const ds4_metal_muse_attn_row row = args.rows[r];
    if (s >= row.r_splits) return;
    const uint gqa = args.n_head / args.n_head_kv;
    const uint kh = h / gqa;
    const uint total = row.pos + 1u;
    const uint win = args.sliding != 0u ? (args.swa < row.cap ? args.swa : row.cap) : row.cap;
    const uint k_len = total > win ? win : total;
    const uint p0 = total - k_len;
    const uint chunk = (k_len + row.r_splits - 1u) / row.r_splits;
    const uint k0 = s * chunk;
    const uint k1 = min(k0 + chunk, k_len);
    float m, l_sum, acc0, acc1;
    muse_attn_accum(args, row, qn, h, kh, k0, k1, p0, l, m, l_sum, acc0, acc1);
    if (row.r_splits == 1u) {
        const ulong q_off = ((ulong)row.row_idx * args.n_head + h) * 32u + l;
        const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
        muse_attn_store_norm_gate(heads, gate, q_off, acc0 * inv_l, acc1 * inv_l, args.eps);
        return;
    }
    const ulong slot_idx = ((ulong)r * args.n_head + h) * args.max_splits + s;
    part_o[slot_idx * 32u + l] = float2(acc0, acc1);
    if (l == 0) part_ml[slot_idx] = float2(m, l_sum);
}

/* layer: own: Muse Spark's head-dim 64 split-K merge fused with sigmoid head RMSNorm-gate */
kernel void kernel_muse_attn_decode_rows_merge(
        constant ds4_metal_args_muse_attn_decode &args,
        device const float2 *part_o,
        device const float2 *part_ml,
        device const float2 *gate,
        device float2 *heads,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x * 4u + sgitg;
    const uint r = tgpig.y;
    const ushort l = tiisg;
    if (r >= args.n_rows || h >= args.n_head) return;
    const ds4_metal_muse_attn_row row = args.rows[r];
    const uint r_splits = row.r_splits;
    if (r_splits <= 1u) return;
    const ulong base = ((ulong)r * args.n_head + h) * args.max_splits;
    const ulong q_off = ((ulong)row.row_idx * args.n_head + h) * 32u + l;
    const float2 ml = (l < r_splits) ? part_ml[base + l] : float2(-INFINITY, 0.0f);
    const float gm = simd_max(ml.x);
    const float sw = (l < r_splits && ml.y > 0.0f) ? exp2(ml.x - gm) : 0.0f;
    const float total_l = simd_sum(ml.y * sw);
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint s = 0; s < r_splits; s++) {
        const float w = simd_shuffle(sw, (ushort)s);
        if (w != 0.0f) {
            const float2 po = part_o[(base + s) * 32u + l];
            sum0 += po.x * w;
            sum1 += po.y * w;
        }
    }
    const float inv_l = total_l > 0.0f ? (1.0f / total_l) : 0.0f;
    muse_attn_store_norm_gate(heads, gate, q_off, sum0 * inv_l, sum1 * inv_l, args.eps);
}

struct ds4_metal_args_muse_qk_prep {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t cap;
    uint32_t pos0;
    uint32_t sliding;
    uint32_t write_kn;
    float eps;
    float freq_base;
};

static inline float4 muse_apply_sliding_rope4(float4 x, uint pos, ushort l, float freq_base) {
    const float inv_ndims = -1.0f / 64.0f;
    const int r0 = (int)(4u * (uint)l);
    const int r1 = r0 + 2;
#ifdef DS4_METAL_ROPE_EXP2_LOG2
    const float lg = log2(freq_base);
    const float th0 = (float)(int)pos * exp2(inv_ndims * (float)r0 * lg);
    const float th1 = (float)(int)pos * exp2(inv_ndims * (float)r1 * lg);
#else
    const float th0 = (float)(int)pos * pow(freq_base, inv_ndims * r0);
    const float th1 = (float)(int)pos * pow(freq_base, inv_ndims * r1);
#endif
    const float c0 = cos(th0), s0 = sin(th0);
    const float c1 = cos(th1), s1 = sin(th1);
    return float4(x.x * c0 - x.y * s0,
                  x.x * s0 + x.y * c0,
                  x.z * c1 - x.w * s1,
                  x.z * s1 + x.w * c1);
}

/* layer: own: Muse Spark's fused head-dim 64 Q/K RMSNorm, sliding RoPE, and F16 KV cache store for decode, verify, and prefill */
kernel void kernel_muse_qk_norm_rope_kv(
        constant ds4_metal_args_muse_qk_prep &args,
        device const float4 *q4,
        device const float4 *k4,
        device const float4 *v4,
        device const float4 *q_norm_w4,
        device const float4 *k_norm_w4,
        device float4 *qn4,
        device float4 *kn4,
        device half4 *kc4,
        device half4 *vc4,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x * 4u + (uint)sgitg;
    const uint tok = tgpig.y;
    const ushort l = tiisg;
    if (tok >= args.n_tokens || h >= args.n_head + args.n_head_kv) return;
    const uint pos = args.pos0 + tok;
    if (h < args.n_head) {
        const ulong base4 = ((ulong)tok * args.n_head + h) * 16u;
        float4 qv = float4(0.0f);
        float4 wv = float4(0.0f);
        if (l < 16u) {
            qv = q4[base4 + l];
            wv = q_norm_w4[l];
        }
        const float ss = simd_sum(dot(qv, qv));
        const float scale = 1.0f / sqrt(ss / 64.0f + args.eps);
        if (l < 16u) {
            float4 x = (qv * scale) * wv;
            if (args.sliding != 0u) x = muse_apply_sliding_rope4(x, pos, l, args.freq_base);
            qn4[base4 + l] = x;
        }
    } else {
        const uint kh = h - args.n_head;
        const ulong src4 = ((ulong)tok * args.n_head_kv + kh) * 16u;
        float4 kv = float4(0.0f);
        float4 vv = float4(0.0f);
        float4 wv = float4(0.0f);
        if (l < 16u) {
            kv = k4[src4 + l];
            vv = v4[src4 + l];
            wv = k_norm_w4[l];
        }
        const float ss = simd_sum(dot(kv, kv));
        const float scale = 1.0f / sqrt(ss / 64.0f + args.eps);
        if (l < 16u) {
            float4 x = (kv * scale) * wv;
            if (args.sliding != 0u) x = muse_apply_sliding_rope4(x, pos, l, args.freq_base);
            if (args.write_kn != 0u) kn4[src4 + l] = x;
            const uint slot = args.sliding != 0u ? (pos % args.cap) : pos;
            const ulong dst4 = ((ulong)kh * args.cap + slot) * 16u + l;
            kc4[dst4] = half4(x);
            vc4[dst4] = half4(vv);
        }
    }
}

/* layer: own: Muse Spark's packed 2-head-per-simdgroup Q/K RMSNorm, sliding RoPE, and F16 KV cache store */
kernel void kernel_muse_qk_norm_rope_kv_w10(
        constant ds4_metal_args_muse_qk_prep &args,
        device const float4 *q4,
        device const float4 *k4,
        device const float4 *v4,
        device const float4 *q_norm_w4,
        device const float4 *k_norm_w4,
        device float4 *qn4,
        device float4 *kn4,
        device half4 *kc4,
        device half4 *vc4,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort2 ntg [[threads_per_threadgroup]]) {
    const uint heads_per_tg = (uint)ntg.y * 2u;
    const uint h = tgpig.x * heads_per_tg + (uint)sgitg * 2u + ((uint)tiisg >> 4u);
    const uint tok = tgpig.y;
    const ushort l = tiisg & 15u;
    if (tok >= args.n_tokens || h >= args.n_head + args.n_head_kv) return;
    const uint pos = args.pos0 + tok;
    if (h < args.n_head) {
        const ulong base4 = ((ulong)tok * args.n_head + h) * 16u;
        const float4 qv = q4[base4 + l];
        const float4 wv = q_norm_w4[l];
        float ss = dot(qv, qv);
        ss += simd_shuffle_xor(ss, 1u);
        ss += simd_shuffle_xor(ss, 2u);
        ss += simd_shuffle_xor(ss, 4u);
        ss += simd_shuffle_xor(ss, 8u);
        const float scale = 1.0f / sqrt(ss / 64.0f + args.eps);
        float4 x = (qv * scale) * wv;
        if (args.sliding != 0u) x = muse_apply_sliding_rope4(x, pos, l, args.freq_base);
        qn4[base4 + l] = x;
    } else {
        const uint kh = h - args.n_head;
        const ulong src4 = ((ulong)tok * args.n_head_kv + kh) * 16u;
        const float4 kv = k4[src4 + l];
        const float4 vv = v4[src4 + l];
        const float4 wv = k_norm_w4[l];
        float ss = dot(kv, kv);
        ss += simd_shuffle_xor(ss, 1u);
        ss += simd_shuffle_xor(ss, 2u);
        ss += simd_shuffle_xor(ss, 4u);
        ss += simd_shuffle_xor(ss, 8u);
        const float scale = 1.0f / sqrt(ss / 64.0f + args.eps);
        float4 x = (kv * scale) * wv;
        if (args.sliding != 0u) x = muse_apply_sliding_rope4(x, pos, l, args.freq_base);
        if (args.write_kn != 0u) kn4[src4 + l] = x;
        const uint slot = args.sliding != 0u ? (pos % args.cap) : pos;
        const ulong dst4 = ((ulong)kh * args.cap + slot) * 16u + l;
        kc4[dst4] = half4(x);
        vc4[dst4] = half4(vv);
    }
}

struct ds4_metal_args_muse_router_pre_norm {
    uint32_t n_tokens;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t lat_dim;
    uint32_t norm_nth;
    uint32_t do_pre_norm;
    float router_floor;
    float norm_eps;
};

/* layer: own: Muse Spark's parallel 0-ULP sigmoid top-k router fused with pre-expert latent RMSNorm */
kernel void kernel_muse_router_pre_norm(
        constant ds4_metal_args_muse_router_pre_norm &args,
        device const float *logits,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        device const float *ld,
        device const float *pre_norm_w,
        device float *l_out,
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float sh_key[256];
    threadgroup float sh_sc[256];
    threadgroup ushort sh_cnt[1024];
    threadgroup int32_t sh_sel[32];
    threadgroup float sh_w[32];

    const uint task = tg.x;
    const uint tok = tg.y;
    if (tok >= args.n_tokens) return;

    if (task == 0u) {
        if (tid < 32u) {
            sh_sel[tid] = 0;
            sh_w[tid] = 0.0f;
        }
        if (tid < 256u) {
            const bool live = tid < args.n_expert;
            const float score = live ? 1.0f / (1.0f + exp(-logits[(ulong)tok * args.n_expert + tid])) : 0.0f;
            const float key = live ? score + bias[tid] : -INFINITY;
            sh_key[tid] = key;
            sh_sc[tid] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint e = tid & 255u;
        const uint sub = tid >> 8u;
        uint cnt = 0u;
        if (e < args.n_expert) {
            const float my_k = sh_key[e];
            const uint j0 = sub << 6u;
            threadgroup const float4 *k4 = ((threadgroup const float4 *)sh_key) + (sub << 4u);
            for (uint q = 0u; q < 16u; q++) {
                const uint jb = j0 + (q << 2u);
                const float4 ok = k4[q];
                cnt += (uint)(ok.x > my_k || (ok.x == my_k && (jb + 0u) < e));
                cnt += (uint)(ok.y > my_k || (ok.y == my_k && (jb + 1u) < e));
                cnt += (uint)(ok.z > my_k || (ok.z == my_k && (jb + 2u) < e));
                cnt += (uint)(ok.w > my_k || (ok.w == my_k && (jb + 3u) < e));
            }
        }
        sh_cnt[tid] = (ushort)cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < args.n_expert) {
            const uint rank = (uint)sh_cnt[tid] + (uint)sh_cnt[tid + 256u] +
                              (uint)sh_cnt[tid + 512u] + (uint)sh_cnt[tid + 768u];
            if (rank < args.n_used) {
                sh_sel[rank] = (int32_t)tid;
                sh_w[rank] = sh_sc[tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0u) {
            const uint K = args.n_used;
            const float my_w = (uint)tiisg < K ? sh_w[tiisg] : 0.0f;
            const float sum = max(simd_sum(my_w), args.router_floor);
            if ((uint)tiisg < K) {
                selected[(ulong)tok * K + tiisg] = sh_sel[tiisg];
                weights[(ulong)tok * K + tiisg] = my_w / sum;
            }
        }
        return;
    }

    if (args.do_pre_norm == 0u) return;
    if (sgitg == 0u) sh_w[tiisg] = 0.0f;

    const uint n4 = args.lat_dim >> 2u;
    const uint nth = args.norm_nth;
    device const float4 *x4 = (device const float4 *)(ld + (ulong)tok * args.lat_dim);
    device const float4 *w4 = (device const float4 *)pre_norm_w;
    device float4 *y4 = (device float4 *)(l_out + (ulong)tok * args.lat_dim);

    float sumf = 0.0f;
    float4 xreg = float4(0.0f);
    const bool reg1 = (n4 == 1024u && nth == 1024u);
    if (reg1) {
        xreg = x4[tid];
        sumf += dot(xreg, xreg);
    } else if (tid < nth) {
        for (uint i00 = tid; i00 < n4; i00 += nth) {
            const float4 v = x4[i00];
            sumf += dot(v, v);
        }
    }
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0u && (tid < nth)) sh_w[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(sh_w[tiisg]);

    const float mean = sumf / (float)(int)args.lat_dim;
    const float scale = 1.0f / sqrt(mean + args.norm_eps);
    if (reg1) {
        y4[tid] = (xreg * scale) * w4[tid];
    } else if (tid < nth) {
        for (uint i00 = tid; i00 < n4; i00 += nth) {
            y4[i00] = (x4[i00] * scale) * w4[i00];
        }
    }
}

struct ds4_metal_args_muse_moe_reduce_norm {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t part_stride;
    uint32_t dim;
    float eps;
    uint32_t has_selected;
    uint32_t partial_i64;
};

/* layer: own: Muse Spark's multi-TG 0-ULP per-slot MoE post-expert RMSNorm scale reduction */
kernel void kernel_muse_moe_reduce_norm_scale(
        constant ds4_metal_args_muse_moe_reduce_norm &args,
        device float *scale_out,
        device const float *part,
        device const float *weights,
        device const float *norm,
        device const int32_t *selected,
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort2 ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    const uint s = tg.x;
    const uint tok = tg.y;
    if (tok >= args.n_tokens || s >= args.n_slots) return;
    if (args.has_selected && selected[(ulong)tok * args.n_slots + s] < 0) {
        if (tid == 0u) scale_out[(ulong)tok * args.n_slots + s] = 0.0f;
        return;
    }
    const uint nsg = (uint)ntg.x >> 5u;
    const float4 n4 = ((device const float4 *)norm)[tid];
    device const float4 *p4 = (device const float4 *)(part + ((ulong)tok * args.part_stride + s) * args.dim);
    const float4 t = precise::fma(p4[tid], n4, float4(0.0f));
    const float ss = simd_sum(dot(t, t));
    if (tiisg == 0u) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const float tot = simd_sum((uint)tiisg < nsg ? sh[tiisg] : 0.0f);
        if (tiisg == 0u) {
            scale_out[(ulong)tok * args.n_slots + s] =
                weights[(ulong)tok * args.n_slots + s] * rsqrt(tot / (float)args.dim + args.eps);
        }
    }
}

/* layer: own: Muse Spark's multi-TG 0-ULP tiled MoE exact fixed-point slot combine */
kernel void kernel_muse_moe_reduce_norm_combine(
        constant ds4_metal_args_muse_moe_reduce_norm &args,
        device float *out,
        device const float *part,
        device const float *scale_in,
        device const float *norm,
        device const int32_t *selected,
        device long *out_i64,
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort2 ntg [[threads_per_threadgroup]]) {
    const uint c4 = tg.x * (uint)ntg.x + tid;
    const uint tok = tg.y;
    if (tok >= args.n_tokens || c4 >= (args.dim >> 2u)) return;
    const float4 n4 = ((device const float4 *)norm)[c4];
    long acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint s = 0u; s < args.n_slots; s++) {
        if (args.has_selected && selected[(ulong)tok * args.n_slots + s] < 0) continue;
        const float w = scale_in[(ulong)tok * args.n_slots + s];
        device const float4 *p4 = (device const float4 *)(part + ((ulong)tok * args.part_stride + s) * args.dim);
        const float4 t = precise::fma(p4[c4], n4, float4(0.0f));
        const float4 wt = precise::fma(float4(w), t, float4(0.0f));
        acc0 += core_moe_exact_term(wt.x);
        acc1 += core_moe_exact_term(wt.y);
        acc2 += core_moe_exact_term(wt.z);
        acc3 += core_moe_exact_term(wt.w);
    }
    const ulong oi = (ulong)tok * args.dim + (ulong)c4 * 4u;
    if (args.partial_i64) {
        out_i64[oi + 0u] = acc0;
        out_i64[oi + 1u] = acc1;
        out_i64[oi + 2u] = acc2;
        out_i64[oi + 3u] = acc3;
    } else {
        *(device float4 *)(out + oi) = float4((float)acc0 * CORE_MOE_EXACT_UNSCALE,
                                              (float)acc1 * CORE_MOE_EXACT_UNSCALE,
                                              (float)acc2 * CORE_MOE_EXACT_UNSCALE,
                                              (float)acc3 * CORE_MOE_EXACT_UNSCALE);
    }
}

struct ds4_metal_args_muse_rms_norm_residual_norm {
    uint32_t n;
    uint32_t has_scale;
    float eps;
    int32_t ne00;
    int32_t ne00_t;
    float norm_eps;
};

/* layer: own: Muse Spark's all-rows 0-ULP register-unrolled norm-preserving residual fused with next RMSNorm */
kernel void kernel_muse_rms_norm_residual_norm(
        constant ds4_metal_args_muse_rms_norm_residual_norm &args,
        device float *out,
        device const float *stream,
        device const float *branch,
        device const float *scale,
        device const float *alpha,
        device const float *beta,
        device const float4 *norm_w,
        device float4 *norm_out,
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float sh_inv[32];
    threadgroup float sh_norm[32];
    const uint nsg = (uint)ntg >> 5u;
    const uint n4 = (uint)args.ne00_t;
    const ulong base = (ulong)tg * args.n;
    device float4 *h = (device float4 *)(out + base);
    device const float4 *st4 = (device const float4 *)(stream + base);
    device const float4 *br4 = (device const float4 *)(branch + base);
    device const float4 *sc4 = (device const float4 *)scale;
    device const float4 *al4 = (device const float4 *)alpha;
    device const float4 *be4 = (device const float4 *)beta;
    device float4 *y = norm_out + (ulong)tg * (ulong)n4;

    if (n4 == 2048u && (uint)ntg == 1024u) {
        const uint i0 = tid;
        const uint i1 = tid + 1024u;
        const float4 b0 = br4[i0];
        const float4 b1 = br4[i1];
        const float4 sc0 = args.has_scale ? sc4[i0] : float4(1.0f);
        const float4 sc1 = args.has_scale ? sc4[i1] : float4(1.0f);
        const float4 t0 = precise::fma(b0, sc0, float4(0.0f));
        const float4 t1 = precise::fma(b1, sc1, float4(0.0f));
        float ss = 0.0f;
        ss += dot(t0, t0);
        ss += dot(t1, t1);
        ss = simd_sum(ss);
        if (tiisg == 0u) sh_inv[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = simd_sum((uint)tiisg < nsg ? sh_inv[tiisg] : 0.0f);
        const float inv = rsqrt(tot / (float)args.n + args.eps);

        const float4 bi0 = precise::fma(b0, float4(inv), float4(0.0f));
        const float4 bi1 = precise::fma(b1, float4(inv), float4(0.0f));
        const float4 bs0 = precise::fma(bi0, sc0, float4(0.0f));
        const float4 bs1 = precise::fma(bi1, sc1, float4(0.0f));
        const float4 as0 = precise::fma(al4[i0], st4[i0], float4(0.0f));
        const float4 as1 = precise::fma(al4[i1], st4[i1], float4(0.0f));
        const float4 v0 = precise::fma(be4[i0], bs0, as0);
        const float4 v1 = precise::fma(be4[i1], bs1, as1);
        h[i0] = v0;
        h[i1] = v1;
        float sumf = 0.0f;
        sumf += dot(v0, v0);
        sumf += dot(v1, v1);
        sumf = simd_sum(sumf);
        if (tiisg == 0u) sh_norm[sgitg] = sumf;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sumf = simd_sum((uint)tiisg < nsg ? sh_norm[tiisg] : 0.0f);
        const float mean = sumf / args.ne00;
        const float s = 1.0f / sqrt(mean + args.norm_eps);
        const float4 vs0 = precise::fma(v0, float4(s), float4(0.0f));
        const float4 vs1 = precise::fma(v1, float4(s), float4(0.0f));
        y[i0] = precise::fma(vs0, norm_w[i0], float4(0.0f));
        y[i1] = precise::fma(vs1, norm_w[i1], float4(0.0f));
        return;
    }

    float4 breg[4], sreg[4];
    float ss = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n4; i += ntg, k++) {
        const float4 b = br4[i];
        const float4 sc = args.has_scale ? sc4[i] : float4(1.0f);
        if (k < 4u) { breg[k] = b; sreg[k] = sc; }
        const float4 t = b * sc;
        ss += dot(t, t);
    }
    ss = simd_sum(ss);
    if (tiisg == 0u) sh_inv[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum((uint)tiisg < nsg ? sh_inv[tiisg] : 0.0f);
    const float inv = rsqrt(tot / (float)args.n + args.eps);

    float sumf = 0.0f;
    k = 0u;
    for (uint i = tid; i < n4; i += ntg, k++) {
        const float4 b = k < 4u ? breg[k] : br4[i];
        const float4 sc = k < 4u ? sreg[k] : (args.has_scale ? sc4[i] : float4(1.0f));
        const float4 v = fma(be4[i], (b * inv) * sc, al4[i] * st4[i]);
        h[i] = v;
        if (k < 4u) breg[k] = v;
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);
    if (tiisg == 0u) sh_norm[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum((uint)tiisg < nsg ? sh_norm[tiisg] : 0.0f);
    const float mean = sumf / args.ne00;
    const float s = 1.0f / sqrt(mean + args.norm_eps);
    k = 0u;
    for (uint i = tid; i < n4; i += ntg, k++) {
        const float4 v = k < 4u ? breg[k] : h[i];
        y[i] = (v * s) * norm_w[i];
    }
}

#ifdef DS4_METAL_HAS_TENSOR
struct ds4_metal_args_muse_attn_nax {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_keys;
    uint32_t cap;
    uint32_t pos0;
    uint32_t split_k;
    uint32_t n_splits;
    uint32_t window;
    float scale;
    float eps;
};

/* layer: own: Muse Spark's head-dim 64 GQA split-KV tensor-unit decode attention template (1 to 5 M-tiles for T=1..10) */
template <uint NTILES>
kernel void kernel_muse_attn_decode_nax_d64_impl(
        constant ds4_metal_args_muse_attn_nax &args,
        device const float *q,
        device const half *k_cache,
        device const half *v_cache,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 64u, KT = 64u, NTG = 64u * NTILES;
    const uint split = tgpig.x, kvh = tgpig.y;
    const uint H = args.n_head, Hkv = args.n_head_kv, g = H / Hkv;
    if (split >= args.n_splits || kvh >= Hkv) return;

    threadgroup half Ps[NTILES * 16u * KT];
    threadgroup half KV[KT * D];
    threadgroup float Mx[NTILES][2][16];
    threadgroup float Sm[NTILES][2][16];

    const uint tm = (uint)sg >> 1;
    const uint sub = (uint)sg & 1u;
    const short2 fc = ds4_core_frag_coord(lane);
    const uint r0 = (uint)fc.y, r1 = r0 + 8u;
    const uint qrow0 = tm * 16u + r0, qrow1 = tm * 16u + r1;
    const uint tk0 = qrow0 / g, tk1 = qrow1 / g;
    const uint h0 = kvh * g + qrow0 % g, h1 = kvh * g + qrow1 % g;
    const uint qp0 = args.pos0 + tk0, qp1 = args.pos0 + tk1;

    const float qscale = args.scale * 1.4426950408889634f;
    vec<half, 8> Qr[4];
    FOR_UNROLL (uint k = 0; k < 4u; k++) {
        const uint d0 = k * 16u + (uint)fc.x;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            Qr[k][j] = tk0 < args.n_tokens ? (half)(q[((uint64_t)tk0 * H + h0) * D + d0 + j] * qscale) : (half)0.0h;
            Qr[k][4 + j] = tk1 < args.n_tokens ? (half)(q[((uint64_t)tk1 * H + h1) * D + d0 + j] * qscale) : (half)0.0h;
        }
    }

    const uint raw_first = (args.window != 0u && args.pos0 + 1u > args.window) ? (args.pos0 + 1u - args.window) : 0u;
    const uint p_first = args.window != 0u ? (raw_first / args.split_k) * args.split_k : 0u;
    const uint n_valid = args.window != 0u
        ? (args.pos0 + args.n_tokens) - p_first
        : min(args.n_keys, args.pos0 + args.n_tokens);
    const uint p_mod0 = args.window != 0u ? (p_first % args.cap) : 0u;
    const uint k_start = split * args.split_k;
    const uint k_end = min(n_valid, k_start + args.split_k);
    const uint64_t kbase = (uint64_t)kvh * args.cap * D;
    device const half4 *k4 = (device const half4 *)(k_cache + kbase);
    device const half4 *v4 = (device const half4 *)(v_cache + kbase);
    threadgroup half4 *kv4 = (threadgroup half4 *)KV;

    const uint kq = sub * 32u;
    threadgroup const half *k00 = KV + (kq + r0) * D + fc.x;
    threadgroup const half *k01 = KV + (kq + r1) * D + fc.x;
    threadgroup const half *k10 = KV + (kq + 16u + r0) * D + fc.x;
    threadgroup const half *k11 = KV + (kq + 16u + r1) * D + fc.x;

    vec<float, 8> O[2];
    O[0] = 0.0f; O[1] = 0.0f;
    float m0 = -3.0e38f, m1 = -3.0e38f, l0 = 0.0f, l1 = 0.0f;

    for (uint t0 = k_start; t0 < k_end; t0 += KT) {
        for (uint i = tid; i < 1024u; i += NTG) {
            const uint row = i >> 4, c4 = i & 15u;
            const uint k_idx = t0 + row;
            uint r_idx = args.window != 0u ? (p_mod0 + k_idx) : k_idx;
            if (args.window != 0u && r_idx >= args.cap) r_idx -= args.cap;
            kv4[i] = k_idx < k_end ? k4[(uint64_t)r_idx * 16u + c4] : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> S0 = 0.0f, S1 = 0.0f;
        FOR_UNROLL (uint k = 0; k < 4u; k++) {
            const uint kk = k * 16u;
            vec<half, 8> b0, b1;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                b0[j] = k00[kk + j];
                b0[4 + j] = k01[kk + j];
                b1[j] = k10[kk + j];
                b1[4 + j] = k11[kk + j];
            }
            ds4_core_frag_mma_t<true>(S0, S1, Qr[k], b0, b1);
        }
        float mx0 = -3.0e38f, mx1 = -3.0e38f;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const uint c0 = t0 + kq + fc.x + j, c1 = t0 + kq + 16u + fc.x + j;
            const uint p0 = p_first + c0, p1 = p_first + c1;
            if (!(c0 < k_end && tk0 < args.n_tokens && p0 <= qp0 && (args.window == 0u || qp0 - p0 < args.window))) S0[j] = -3.0e38f;
            if (!(c0 < k_end && tk1 < args.n_tokens && p0 <= qp1 && (args.window == 0u || qp1 - p0 < args.window))) S0[4 + j] = -3.0e38f;
            if (!(c1 < k_end && tk0 < args.n_tokens && p1 <= qp0 && (args.window == 0u || qp0 - p1 < args.window))) S1[j] = -3.0e38f;
            if (!(c1 < k_end && tk1 < args.n_tokens && p1 <= qp1 && (args.window == 0u || qp1 - p1 < args.window))) S1[4 + j] = -3.0e38f;
            mx0 = max(mx0, max(S0[j], S1[j]));
            mx1 = max(mx1, max(S0[4 + j], S1[4 + j]));
        }
        mx0 = max(mx0, simd_shuffle_xor(mx0, 1)); mx0 = max(mx0, simd_shuffle_xor(mx0, 8));
        mx1 = max(mx1, simd_shuffle_xor(mx1, 1)); mx1 = max(mx1, simd_shuffle_xor(mx1, 8));
        if ((lane & 9) == 0) { Mx[tm][sub][r0] = mx0; Mx[tm][sub][r1] = mx1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float t0m = max(Mx[tm][0][r0], Mx[tm][1][r0]);
        const float t1m = max(Mx[tm][0][r1], Mx[tm][1][r1]);
        const bool v0 = t0m > -1.0e38f, v1 = t1m > -1.0e38f;
        const float n0 = v0 ? max(m0, t0m) : m0;
        const float n1 = v1 ? max(m1, t1m) : m1;
        const float sc0 = v0 && m0 > -1.0e38f ? exp2(m0 - n0) : 1.0f;
        const float sc1 = v1 && m1 > -1.0e38f ? exp2(m1 - n1) : 1.0f;
        float s0 = 0.0f, s1 = 0.0f;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const float p00 = S0[j] > -1.0e38f ? exp2(S0[j] - n0) : 0.0f;
            const float p01 = S0[4 + j] > -1.0e38f ? exp2(S0[4 + j] - n1) : 0.0f;
            const float p10 = S1[j] > -1.0e38f ? exp2(S1[j] - n0) : 0.0f;
            const float p11 = S1[4 + j] > -1.0e38f ? exp2(S1[4 + j] - n1) : 0.0f;
            s0 += p00 + p10; s1 += p01 + p11;
            Ps[qrow0 * KT + kq + fc.x + j] = (half)p00;
            Ps[qrow1 * KT + kq + fc.x + j] = (half)p01;
            Ps[qrow0 * KT + kq + 16u + fc.x + j] = (half)p10;
            Ps[qrow1 * KT + kq + 16u + fc.x + j] = (half)p11;
        }
        s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 8);
        s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 8);
        if ((lane & 9) == 0) { Sm[tm][sub][r0] = s0; Sm[tm][sub][r1] = s1; }

        for (uint i = tid; i < 1024u; i += NTG) {
            const uint row = i >> 4, c4 = i & 15u;
            const uint k_idx = t0 + row;
            uint r_idx = args.window != 0u ? (p_mod0 + k_idx) : k_idx;
            if (args.window != 0u && r_idx >= args.cap) r_idx -= args.cap;
            kv4[i] = k_idx < k_end ? v4[(uint64_t)r_idx * 16u + c4] : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (v0) {
            l0 = l0 * (m0 > -1.0e38f ? sc0 : 0.0f) + (Sm[tm][0][r0] + Sm[tm][1][r0]);
            m0 = n0;
            FOR_UNROLL (short b = 0; b < 2; b++) FOR_UNROLL (short j = 0; j < 4; j++) O[b][j] *= sc0;
        }
        if (v1) {
            l1 = l1 * (m1 > -1.0e38f ? sc1 : 0.0f) + (Sm[tm][0][r1] + Sm[tm][1][r1]);
            m1 = n1;
            FOR_UNROLL (short b = 0; b < 2; b++) FOR_UNROLL (short j = 0; j < 4; j++) O[b][4 + j] *= sc1;
        }

        FOR_UNROLL (uint kk = 0; kk < KT; kk += 16u) {
            threadgroup const half *v0p = KV + (kk + r0) * D + sub * 32u + fc.x;
            threadgroup const half *v1p = KV + (kk + r1) * D + sub * 32u + fc.x;
            vec<half, 8> a, b0, b1;
            threadgroup const half *pa = Ps + qrow0 * KT + kk + fc.x;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                a[j] = pa[j];
                a[4 + j] = pa[8u * KT + j];
                b0[j] = v0p[j];      b0[4 + j] = v1p[j];
                b1[j] = v0p[16 + j]; b1[4 + j] = v1p[16 + j];
            }
            ds4_core_frag_mma_t<false>(O[0], O[1], a, b0, b1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr uint64_t ps_stride = 66ull;
    if (tk0 < args.n_tokens) {
        device float *p0 = part + (((uint64_t)tk0 * H + h0) * args.n_splits + split) * ps_stride;
        if (sub == 0 && (lane & 9) == 0) { p0[0] = m0; p0[1] = l0; }
        FOR_UNROLL (short f = 0; f < 2; f++) FOR_UNROLL (short j = 0; j < 4; j++)
            p0[2u + sub * 32u + (uint)f * 16u + fc.x + j] = O[f][j];
    }
    if (tk1 < args.n_tokens) {
        device float *p1 = part + (((uint64_t)tk1 * H + h1) * args.n_splits + split) * ps_stride;
        if (sub == 0 && (lane & 9) == 0) { p1[0] = m1; p1[1] = l1; }
        FOR_UNROLL (short f = 0; f < 2; f++) FOR_UNROLL (short j = 0; j < 4; j++)
            p1[2u + sub * 32u + (uint)f * 16u + fc.x + j] = O[f][4 + j];
    }
}

/* layer: own: Muse Spark's head-dim 64 GQA split-KV tensor-unit decode attention (1 to 5 M-tiles, covering T=1..10) */
template [[host_name("kernel_muse_attn_decode_nax_d64_t1")]]
kernel void kernel_muse_attn_decode_nax_d64_impl<1u>(constant ds4_metal_args_muse_attn_nax &,
        device const float *, device const half *, device const half *, device float *, uint3, ushort, ushort, ushort);
/* layer: own: Muse Spark's head-dim 64 GQA split-KV tensor-unit decode attention (2 M-tiles) */
template [[host_name("kernel_muse_attn_decode_nax_d64_t2")]]
kernel void kernel_muse_attn_decode_nax_d64_impl<2u>(constant ds4_metal_args_muse_attn_nax &,
        device const float *, device const half *, device const half *, device float *, uint3, ushort, ushort, ushort);
/* layer: own: Muse Spark's head-dim 64 GQA split-KV tensor-unit decode attention (3 M-tiles) */
template [[host_name("kernel_muse_attn_decode_nax_d64_t3")]]
kernel void kernel_muse_attn_decode_nax_d64_impl<3u>(constant ds4_metal_args_muse_attn_nax &,
        device const float *, device const half *, device const half *, device float *, uint3, ushort, ushort, ushort);
/* layer: own: Muse Spark's head-dim 64 GQA split-KV tensor-unit decode attention (4 M-tiles) */
template [[host_name("kernel_muse_attn_decode_nax_d64_t4")]]
kernel void kernel_muse_attn_decode_nax_d64_impl<4u>(constant ds4_metal_args_muse_attn_nax &,
        device const float *, device const half *, device const half *, device float *, uint3, ushort, ushort, ushort);
/* layer: own: Muse Spark's head-dim 64 GQA split-KV tensor-unit decode attention (5 M-tiles for 9-token DFlash verify) */
template [[host_name("kernel_muse_attn_decode_nax_d64_t5")]]
kernel void kernel_muse_attn_decode_nax_d64_impl<5u>(constant ds4_metal_args_muse_attn_nax &,
        device const float *, device const half *, device const half *, device float *, uint3, ushort, ushort, ushort);

/* layer: own: Muse Spark's head-dim 64 split-KV merge fused with per-head RMSNorm and sigmoid gate */
kernel void kernel_muse_attn_decode_nax_merge_gate_d64(
        constant ds4_metal_args_muse_attn_nax &args,
        device const float *part,
        device const float2 *gate2,
        device float2 *heads2,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x * 4u + (uint)sgitg;
    const uint tok = tgpig.y;
    const ushort l = tiisg;
    if (h >= args.n_head || tok >= args.n_tokens) return;
    device const float *base = part + ((uint64_t)tok * args.n_head + h) * args.n_splits * 66ull;
    const ulong q_off = ((ulong)tok * args.n_head + h) * 32u + l;
    const uint d0 = 2u * (uint)l;
    float mm = -3.0e38f;
    uint live = 0u, only = 0u;
    for (uint s = 0; s < args.n_splits; s++) {
        const float sl = base[(uint64_t)s * 66ull + 1u];
        if (sl > 0.0f) {
            mm = max(mm, base[(uint64_t)s * 66ull]);
            live++;
            only = s;
        }
    }
    float out0 = 0.0f, out1 = 0.0f;
    if (live == 1u) {
        device const float *p = base + (uint64_t)only * 66ull;
        const float inv = 1.0f / p[1u];
        out0 = p[2u + d0] * inv;
        out1 = p[3u + d0] * inv;
    } else if (live > 1u) {
        float ll = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
        for (uint s = 0; s < args.n_splits; s++) {
            device const float *p = base + (uint64_t)s * 66ull;
            const float sl = p[1u];
            if (sl > 0.0f) {
                const float c = exp2(p[0u] - mm);
                ll += sl * c;
                acc0 += p[2u + d0] * c;
                acc1 += p[3u + d0] * c;
            }
        }
        const float inv = ll > 0.0f ? (1.0f / ll) : 0.0f;
        out0 = acc0 * inv;
        out1 = acc1 * inv;
    }
    muse_attn_store_norm_gate(heads2, gate2, q_off, out0, out1, args.eps);
}
#endif
