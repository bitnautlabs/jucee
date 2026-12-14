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
