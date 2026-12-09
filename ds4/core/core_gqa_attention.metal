struct ds4_metal_args_core_gqa_attn {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t pos0;
    uint32_t use_sel;
    uint32_t sel_stride;
    float    scale;
    uint32_t n_splits;
    uint32_t keys_per_split;
    uint32_t kv0;
    uint32_t kv_stride;
};

#define CORE_GQA_ATTN_NSG 4
#define CORE_GQA_ATTN_HPS 3

static inline uint2 core_gqa_attn_row_splits(uint n_keys, uint split_keys, uint max_splits) {
    uint n_splits = (n_keys + split_keys - 1u) / split_keys;
    n_splits = min(max(n_splits, 1u), max_splits);
    return uint2(n_splits, (n_keys + n_splits - 1u) / n_splits);
}

static inline uint2 core_gqa_attn_tok_splits(constant ds4_metal_args_core_gqa_attn &args, uint tok) {
    const uint n_keys = args.use_sel ? args.sel_stride : args.pos0 + tok + 1u;
    return core_gqa_attn_row_splits(n_keys, args.keys_per_split, args.n_splits);
}

template <uint NPT, uint NSG = CORE_GQA_ATTN_NSG, uint HPS = CORE_GQA_ATTN_HPS>
static inline void core_gqa_attn_decode_tile(
        constant ds4_metal_args_core_gqa_attn &args, uint split, uint kvh, uint tok,
        uint n, uint n_splits, uint keys_per_split, uint part_splits, bool use_sel,
        device const float *q, device const float *gate,
        device const half *k_cache, device const half *v_cache, device const int32_t *sel,
        device float *out, device float *part, ushort sgitg, ushort tiisg) {
    const uint H = args.n_head, Hkv = args.n_head_kv;
    constexpr uint D = NPT * 32;
    const uint group = H / Hkv;
    const uint hps = (group + NSG - 1) / NSG;
    const uint g0 = (uint)sgitg * hps;
    if (g0 >= group) return;
    const uint ng = min(hps, group - g0);
    const uint k0 = split * keys_per_split;
    const uint k1 = min(n, k0 + keys_per_split);

    float qv[HPS][NPT];
    float m[HPS], l[HPS], acc[HPS][NPT];
#pragma unroll
    for (uint g = 0; g < HPS; g++) {
        const uint h = kvh * group + g0 + min(g, ng - 1u);
        device const float *qh = q + ((uint64_t)tok * H + h) * D + tiisg * NPT;
#pragma unroll
        for (uint i = 0; i < NPT; i++) qv[g][i] = qh[i] * args.scale;
        m[g] = -3.0e38f;
        l[g] = 0.0f;
#pragma unroll
        for (uint i = 0; i < NPT; i++) acc[g][i] = 0.0f;
    }
    for (uint idx = k0; idx < k1; idx++) {
        const uint p = use_sel ? (uint)sel[idx] : idx;
        const uint KS = args.kv_stride ? args.kv_stride : Hkv;
        device const half *kr = k_cache + ((uint64_t)p * KS + args.kv0 + kvh) * D + tiisg * NPT;
        device const half *vr = v_cache + ((uint64_t)p * KS + args.kv0 + kvh) * D + tiisg * NPT;
        float kv[NPT], vv[NPT];
#pragma unroll
        for (uint i = 0; i < NPT; i++) { kv[i] = (float)kr[i]; vv[i] = (float)vr[i]; }
#pragma unroll
        for (uint g = 0; g < HPS; g++) {
            if (g < ng) {
                float s = 0.0f;
#pragma unroll
                for (uint i = 0; i < NPT; i++) s += qv[g][i] * kv[i];
                s = simd_sum(s);
                const float m_new = max(m[g], s);
                const float corr = exp(m[g] - m_new);
                const float w = exp(s - m_new);
                l[g] = l[g] * corr + w;
#pragma unroll
                for (uint i = 0; i < NPT; i++) acc[g][i] = acc[g][i] * corr + w * vv[i];
                m[g] = m_new;
            }
        }
    }
#pragma unroll
    for (uint g = 0; g < HPS; g++) {
        if (g >= ng) break;
        const uint h = kvh * group + g0 + g;
        if (n_splits == 1) {
            device float *dst = out + ((uint64_t)tok * H + h) * D + tiisg * NPT;
            device const float *gt = gate + ((uint64_t)tok * H + h) * D + tiisg * NPT;
            const float inv = l[g] > 0.0f ? 1.0f / l[g] : 0.0f;
#pragma unroll
            for (uint i = 0; i < NPT; i++) dst[i] = acc[g][i] * inv * core_moe_sigmoid(gt[i]);
        } else {
            device float *dst = part + ((((uint64_t)tok * Hkv + kvh) * part_splits + split) * group + g0 + g) * (2u + D);
            if (tiisg == 0) { dst[0] = m[g]; dst[1] = l[g]; }
#pragma unroll
            for (uint i = 0; i < NPT; i++) dst[2u + tiisg * NPT + i] = acc[g][i];
        }
    }
}

template <uint NPT, uint NSG = CORE_GQA_ATTN_NSG, uint HPS = CORE_GQA_ATTN_HPS>
kernel void kernel_core_gqa_attn_decode(
        constant ds4_metal_args_core_gqa_attn & args,
        device const float   *q,
        device const float   *gate,
        device const half    *k_cache,
        device const half    *v_cache,
        device const int32_t *sel_tokens,
        device const uint32_t *n_sel,
        device float         *out,
        device float         *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint split = tgpig.x;
    const uint kvh = tgpig.y;
    const uint tok = tgpig.z;
    if (split >= args.n_splits || kvh >= args.n_head_kv || tok >= args.n_tokens) return;
    const uint2 sp = core_gqa_attn_tok_splits(args, tok);
    if (split >= sp.x) return;
    const uint n = args.use_sel ? n_sel[tok] : args.pos0 + tok + 1;
    core_gqa_attn_decode_tile<NPT, NSG, HPS>(args, split, kvh, tok, n, sp.x, sp.y, args.n_splits,
                                             args.use_sel != 0, q, gate, k_cache, v_cache,
                                             sel_tokens + (uint64_t)tok * args.sel_stride, out, part, sgitg, tiisg);
}

template <uint NPT, uint QH>
static inline void core_gqa_attn_decode_grouped_tile(
        constant ds4_metal_args_core_gqa_attn &args, uint split, uint kvh, uint tok,
        uint n, uint n_splits, uint keys_per_split, uint part_splits, bool use_sel,
        device const float *q, device const float *gate,
        device const half *k_cache, device const half *v_cache, device const int32_t *sel,
        device float *out, device float *part, ushort sgitg, ushort tiisg, uint query_group) {
    const uint H = args.n_head, Hkv = args.n_head_kv;
    constexpr uint D = NPT * 32;
    const uint group = H / Hkv;
    constexpr uint HPS = (QH + CORE_GQA_ATTN_NSG - 1u) / CORE_GQA_ATTN_NSG;
    const uint hps = HPS;
    const uint base = query_group * QH;
    const uint end = min(group, base + QH);
    const uint g0 = base + (uint)sgitg * hps;
    if (g0 >= end) return;
    const uint ng = min(hps, end - g0);
    const uint k0 = split * keys_per_split;
    const uint k1 = min(n, k0 + keys_per_split);

    float qv[HPS][NPT];
    float m[HPS], l[HPS], acc[HPS][NPT];
#pragma unroll
    for (uint g = 0; g < HPS; g++) {
        const uint h = kvh * group + g0 + min(g, ng - 1u);
        device const float *qh = q + ((uint64_t)tok * H + h) * D + tiisg * NPT;
#pragma unroll
        for (uint i = 0; i < NPT; i++) qv[g][i] = qh[i] * args.scale;
        m[g] = -3.0e38f;
        l[g] = 0.0f;
#pragma unroll
        for (uint i = 0; i < NPT; i++) acc[g][i] = 0.0f;
    }
    for (uint idx = k0; idx < k1; idx++) {
        const uint p = use_sel ? (uint)sel[idx] : idx;
        const uint KS = args.kv_stride ? args.kv_stride : Hkv;
        device const half *kr = k_cache + ((uint64_t)p * KS + args.kv0 + kvh) * D + tiisg * NPT;
        device const half *vr = v_cache + ((uint64_t)p * KS + args.kv0 + kvh) * D + tiisg * NPT;
        float kv[NPT], vv[NPT];
#pragma unroll
        for (uint i = 0; i < NPT; i++) { kv[i] = (float)kr[i]; vv[i] = (float)vr[i]; }
#pragma unroll
        for (uint g = 0; g < HPS; g++) {
            if (g < ng) {
                float s = 0.0f;
#pragma unroll
                for (uint i = 0; i < NPT; i++) s += qv[g][i] * kv[i];
                s = simd_sum(s);
                const float m_new = max(m[g], s);
                const float corr = exp(m[g] - m_new);
                const float w = exp(s - m_new);
                l[g] = l[g] * corr + w;
#pragma unroll
                for (uint i = 0; i < NPT; i++) acc[g][i] = acc[g][i] * corr + w * vv[i];
                m[g] = m_new;
            }
        }
    }
#pragma unroll
    for (uint g = 0; g < HPS; g++) {
        if (g >= ng) break;
        const uint h = kvh * group + g0 + g;
        if (n_splits == 1) {
            device float *dst = out + ((uint64_t)tok * H + h) * D + tiisg * NPT;
            device const float *gt = gate + ((uint64_t)tok * H + h) * D + tiisg * NPT;
            const float inv = l[g] > 0.0f ? 1.0f / l[g] : 0.0f;
#pragma unroll
            for (uint i = 0; i < NPT; i++) dst[i] = acc[g][i] * inv * core_moe_sigmoid(gt[i]);
        } else {
            device float *dst = part + ((((uint64_t)tok * Hkv + kvh) * part_splits + split) * group + g0 + g) * (2u + D);
            if (tiisg == 0) { dst[0] = m[g]; dst[1] = l[g]; }
#pragma unroll
            for (uint i = 0; i < NPT; i++) dst[2u + tiisg * NPT + i] = acc[g][i];
        }
    }
}

template <uint NPT, uint QH>
kernel void kernel_core_gqa_attn_decode_grouped(
        constant ds4_metal_args_core_gqa_attn & args,
        device const float   *q,
        device const float   *gate,
        device const half    *k_cache,
        device const half    *v_cache,
        device const int32_t *sel_tokens,
        device const uint32_t *n_sel,
        device float         *out,
        device float         *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint split = tgpig.x;
    const uint query_groups = (args.n_head / args.n_head_kv + QH - 1u) / QH;
    const uint kvh = tgpig.y / query_groups;
    const uint query_group = tgpig.y % query_groups;
    const uint tok = tgpig.z;
    if (split >= args.n_splits || kvh >= args.n_head_kv || tok >= args.n_tokens) return;
    const uint2 sp = core_gqa_attn_tok_splits(args, tok);
    if (split >= sp.x) return;
    const uint n = args.use_sel ? n_sel[tok] : args.pos0 + tok + 1;
    core_gqa_attn_decode_grouped_tile<NPT, QH>(args, split, kvh, tok, n, sp.x, sp.y,
                                               args.n_splits, args.use_sel != 0, q, gate, k_cache, v_cache,
                                               sel_tokens + (uint64_t)tok * args.sel_stride, out, part, sgitg, tiisg,
                                               query_group);
}

template <uint NPT>
kernel void kernel_core_gqa_attn_merge(
        constant ds4_metal_args_core_gqa_attn & args,
        device const float *part,
        device const float *gate,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens) return;
    const uint2 sp = core_gqa_attn_tok_splits(args, tok);
    if (sp.x == 1u) return;
    const uint H = args.n_head, Hkv = args.n_head_kv;
    constexpr uint D = NPT * 32;
    const uint group = H / Hkv;
    const uint kvh = h / group, g = h % group;
    const uint64_t stride = (uint64_t)group * (2u + D);
    device const float *base = part + (((uint64_t)tok * Hkv + kvh) * args.n_splits * group + g) * (2u + D);
    float mm = -3.0e38f;
    for (uint s = 0; s < sp.x; s++) mm = max(mm, base[s * stride]);
    float ll = 0.0f;
    float o[NPT];
#pragma unroll
    for (uint i = 0; i < NPT; i++) o[i] = 0.0f;
    for (uint s = 0; s < sp.x; s++) {
        device const float *p = base + s * stride;
        const float c = p[1] > 0.0f ? exp(p[0] - mm) : 0.0f;
        ll += p[1] * c;
#pragma unroll
        for (uint i = 0; i < NPT; i++) o[i] += p[2u + tiisg * NPT + i] * c;
    }
    const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
    device float *dst = out + ((uint64_t)tok * H + h) * D + tiisg * NPT;
    device const float *gt = gate + ((uint64_t)tok * H + h) * D + tiisg * NPT;
#pragma unroll
    for (uint i = 0; i < NPT; i++) dst[i] = o[i] * inv * core_moe_sigmoid(gt[i]);
}

template <uint NPT, bool MAX16 = false>
static inline void core_gqa_attn_merge_wide_head(
        constant ds4_metal_args_core_gqa_attn &args, uint h, uint tok, uint n_splits, uint part_splits,
        device const float *part, device const float *gate, device float *out, ushort tid) {
    constexpr uint D = NPT * 32;
    const uint H = args.n_head, Hkv = args.n_head_kv;
    const uint group = H / Hkv;
    const uint kvh = h / group, g = h % group;
    const uint64_t stride = (uint64_t)group * (2u + D);
    device const float *base = part + (((uint64_t)tok * Hkv + kvh) * part_splits * group + g) * (2u + D);
    float mm = -3.0e38f;
    if (MAX16) {
        for (uint s0 = 0; s0 < n_splits; s0 += 16u) {
            float pm[16];
            const uint n_round = min(16u, n_splits - s0);
            for (uint i = 0; i < 16u; i++) pm[i] = base[(s0 + min(i, n_round - 1u)) * stride];
            for (uint i = 0; i < n_round; i++) mm = max(mm, pm[i]);
        }
    } else {
        for (uint s = 0; s < n_splits; s++) mm = max(mm, base[s * stride]);
    }
    float ll = 0.0f;
    float o = 0.0f;
    for (uint s0 = 0; s0 < n_splits; s0 += 16u) {
        float pm[16], pl[16], po[16];
        const uint n_round = min(16u, n_splits - s0);
        for (uint i = 0; i < 16u; i++) {
            device const float *p = base + (s0 + min(i, n_round - 1u)) * stride;
            pm[i] = p[0];
            pl[i] = p[1];
            po[i] = p[2u + tid];
        }
        for (uint i = 0; i < n_round; i++) {
            const float c = pl[i] > 0.0f ? exp(pm[i] - mm) : 0.0f;
            ll += pl[i] * c;
            o += po[i] * c;
        }
    }
    const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
    const uint64_t at = ((uint64_t)tok * H + h) * D + tid;
    out[at] = o * inv * core_moe_sigmoid(gate[at]);
}

template <uint NPT, bool MAX16 = false>
kernel void kernel_core_gqa_attn_merge_wide(
        constant ds4_metal_args_core_gqa_attn & args,
        device const float *part,
        device const float *gate,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens || tid >= NPT * 32) return;
    const uint2 sp = core_gqa_attn_tok_splits(args, tok);
    if (sp.x == 1u) return;
    core_gqa_attn_merge_wide_head<NPT, MAX16>(args, h, tok, sp.x, args.n_splits, part, gate, out, tid);
}

#define CORE_GQA_ATTN_MERGE_WIDE_INSTANCE(NPT_) \
template [[host_name("kernel_core_gqa_attn_merge_wide_npt" #NPT_)]] \
kernel void kernel_core_gqa_attn_merge_wide<NPT_, false>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device float *, uint3, ushort); \
template [[host_name("kernel_core_gqa_attn_merge_wide_max16_npt" #NPT_)]] \
kernel void kernel_core_gqa_attn_merge_wide<NPT_, true>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device float *, uint3, ushort);
CORE_GQA_ATTN_MERGE_WIDE_INSTANCE(8)
CORE_GQA_ATTN_MERGE_WIDE_INSTANCE(4)

#define CORE_GQA_ATTN_INSTANCE(NPT_) \
template [[host_name("kernel_core_gqa_attn_decode_npt" #NPT_)]] \
kernel void kernel_core_gqa_attn_decode<NPT_, 4, 3>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device const half *, device const half *, device const int32_t *, device const uint32_t *, \
        device float *, device float *, uint3, ushort, ushort); \
template [[host_name("kernel_core_gqa_attn_decode_6x2_npt" #NPT_)]] \
kernel void kernel_core_gqa_attn_decode<NPT_, 6, 2>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device const half *, device const half *, device const int32_t *, device const uint32_t *, \
        device float *, device float *, uint3, ushort, ushort); \
template [[host_name("kernel_core_gqa_attn_merge_npt" #NPT_)]] \
kernel void kernel_core_gqa_attn_merge<NPT_>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device float *, uint3, ushort);
CORE_GQA_ATTN_INSTANCE(8)
CORE_GQA_ATTN_INSTANCE(4)
CORE_GQA_ATTN_INSTANCE(1)

#define CORE_GQA_ATTN_QUERY_GROUP_INSTANCE(QH_) \
template [[host_name("kernel_core_gqa_attn_decode_npt8_qh" #QH_)]] \
kernel void kernel_core_gqa_attn_decode_grouped<8, QH_>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device const half *, device const half *, device const int32_t *, device const uint32_t *, \
        device float *, device float *, uint3, ushort, ushort);
CORE_GQA_ATTN_QUERY_GROUP_INSTANCE(6)
CORE_GQA_ATTN_QUERY_GROUP_INSTANCE(4)

#define CORE_GQA_AMM_KT 16

kernel void kernel_core_gqa_attn_mm(
        constant ds4_metal_args_core_gqa_attn & args,
        device const float   *q,
        device const float   *gate,
        device const half    *k_cache,
        device const half    *v_cache,
        device const int32_t *sel_tokens,
        device const uint32_t *n_sel,
        device float         *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint kvh = tgpig.x, tok = tgpig.y;
    if (kvh >= args.n_head_kv || tok >= args.n_tokens) return;
    constexpr uint D = 256;
    const uint H = args.n_head, Hkv = args.n_head_kv, group = H / Hkv;
    const uint qpos = args.pos0 + tok;
    const uint n = args.use_sel ? n_sel[tok] : qpos + 1;
    device const int32_t *sel = sel_tokens + (uint64_t)tok * args.sel_stride;
    const uint rt = sgitg & 1u, dh = sgitg >> 1;
    const uint lr = tiisg >> 2, lc = (tiisg & 3u) * 4;

    threadgroup half KV[2 * CORE_GQA_AMM_KT * D];
    threadgroup half *Ks = KV, *Vs = KV + CORE_GQA_AMM_KT * D;
    threadgroup half Qs[16 * D];
    threadgroup float Sx[2][2][64];
    threadgroup half  Ps[4][128];
    threadgroup float Dg[4][64];
    threadgroup float Id[64];
    threadgroup int   kpos[CORE_GQA_AMM_KT];

    for (uint i = tid; i < 16 * D; i += 128) {
        const uint r = i / D, d = i % D;
        Qs[i] = r < group ? (half)(q[((uint64_t)tok * H + kvh * group + r) * D + d] * args.scale) : (half)0.0h;
    }
    if (tid < 64) Id[tid] = (tid >> 3) == (tid & 7u) ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 I;
    simdgroup_load(I, Id, 8, 0, false);
    simdgroup_float8x8 O[16];
#pragma unroll
    for (uint j = 0; j < 16; j++) O[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_row = -3.0e38f, l_row = 0.0f;

    for (uint t0 = 0; t0 < n; t0 += CORE_GQA_AMM_KT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < CORE_GQA_AMM_KT) {
            const uint idx = t0 + tid;
            const int p = idx < n ? (args.use_sel ? sel[idx] : (int)idx) : -1;
            kpos[tid] = p > (int)qpos ? -1 : p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint key = tid >> 3, seg = tid & 7u;
            const int p = kpos[key];
            const uint64_t row = ((uint64_t)max(p, 0) * (args.kv_stride ? args.kv_stride : Hkv) +
                                  args.kv0 + kvh) * D;
            device const uint4 *kr = (device const uint4 *)(k_cache + row) + seg * 4;
            device const uint4 *vr = (device const uint4 *)(v_cache + row) + seg * 4;
            threadgroup uint4 *kd = (threadgroup uint4 *)(Ks + key * D) + seg * 4;
            threadgroup uint4 *vd = (threadgroup uint4 *)(Vs + key * D) + seg * 4;
#pragma unroll
            for (uint u = 0; u < 4; u++) { kd[u] = p >= 0 ? kr[u] : uint4(0u); vd[u] = p >= 0 ? vr[u] : uint4(0u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S[4];
#pragma unroll
        for (uint i = 0; i < 4; i++) S[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
        for (uint kk = 0; kk < 8; kk++) {
#pragma unroll
            for (uint i = 0; i < 4; i++) {
                simdgroup_half8x8 Qt, Kt;
                simdgroup_load(Qt, Qs + (rt * 8) * D + (kk * 4 + i) * 8, D, 0, false);
                simdgroup_load(Kt, Ks + (dh * 8) * D + (kk * 4 + i) * 8, D, 0, true);
                simdgroup_multiply_accumulate(S[i], Qt, Kt, S[i]);
            }
        }
#pragma unroll
        for (uint i = 1; i < 4; i++) simdgroup_multiply_accumulate(S[0], I, S[i], S[0]);
        simdgroup_store(S[0], Sx[rt][dh], 8, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sv[4], pv[4];
        bool valid[4];
        float mx = -3.0e38f;
#pragma unroll
        for (uint c = 0; c < 4; c++) {
            const uint key = lc + c;
            valid[c] = kpos[key] >= 0;
            sv[c] = valid[c] ? Sx[rt][key >> 3][lr * 8 + (key & 7u)] : -3.0e38f;
            mx = max(mx, sv[c]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float m_new = max(m_row, mx);
        const float corr = exp(m_row - m_new);
        float rs = 0.0f;
#pragma unroll
        for (uint c = 0; c < 4; c++) {
            pv[c] = valid[c] ? exp(sv[c] - m_new) : 0.0f;
            rs += pv[c];
            Ps[sgitg][lr * 16 + lc + c] = (half)pv[c];
        }
        rs += simd_shuffle_xor(rs, 1);
        rs += simd_shuffle_xor(rs, 2);
        l_row = l_row * corr + rs;
        m_row = m_new;
        const bool rescale = simd_any(corr != 1.0f);
        if (rescale) {
            for (uint i = tiisg; i < 64; i += 32) Dg[sgitg][i] = (i >> 3) == (i & 7u) ? simd_shuffle(corr, (ushort)((i >> 3) * 4)) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 Dm;
            simdgroup_load(Dm, Dg[sgitg], 8, 0, false);
#pragma unroll
            for (uint j = 0; j < 16; j++) { simdgroup_float8x8 t; simdgroup_multiply(t, Dm, O[j]); O[j] = t; }
        }
        simdgroup_half8x8 P0, P1;
        simdgroup_load(P0, Ps[sgitg], 16, 0, false);
        simdgroup_load(P1, Ps[sgitg] + 8, 16, 0, false);
#pragma unroll
        for (uint j = 0; j < 16; j++) {
            simdgroup_half8x8 V0, V1;
            simdgroup_load(V0, Vs + dh * 128 + j * 8, D, 0, false);
            simdgroup_load(V1, Vs + 8 * D + dh * 128 + j * 8, D, 0, false);
            simdgroup_multiply_accumulate(O[j], P0, V0, O[j]);
            simdgroup_multiply_accumulate(O[j], P1, V1, O[j]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const float inv = l_row > 0.0f ? 1.0f / l_row : 0.0f;
        for (uint i = tiisg; i < 64; i += 32) Dg[sgitg][i] = (i >> 3) == (i & 7u) ? simd_shuffle(inv, (ushort)((i >> 3) * 4)) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 Dm;
        simdgroup_load(Dm, Dg[sgitg], 8, 0, false);
        threadgroup float *Osc = (threadgroup float *)KV + (rt * 8) * D + dh * 128;
#pragma unroll
        for (uint j = 0; j < 16; j++) {
            simdgroup_float8x8 t;
            simdgroup_multiply(t, Dm, O[j]);
            simdgroup_store(t, Osc + j * 8, D, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * D; i += 128) {
        const uint r = i / D, d = i % D;
        if (r >= group) continue;
        const uint64_t o = ((uint64_t)tok * H + kvh * group + r) * D + d;
        out[o] = ((threadgroup float *)KV)[r * D + d] * core_moe_sigmoid(gate[o]);
    }
}

#ifdef DS4_METAL_HAS_TENSOR
kernel void kernel_core_gqa_attn_t1(
        constant ds4_metal_args_core_gqa_attn & args,
        device const float   *q,
        device const float   *gate,
        device const half    *k_cache,
        device const half    *v_cache,
        device const int32_t *sel_tokens,
        device const uint32_t *n_sel,
        device float         *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint kvh = tgpig.x, tok = tgpig.y;
    if (kvh >= args.n_head_kv || tok >= args.n_tokens) return;
    constexpr uint D = 256, KT = 128;
    const uint H = args.n_head, Hkv = args.n_head_kv, group = H / Hkv;
    const uint qpos = args.pos0 + tok;
    const uint n = args.use_sel ? n_sel[tok] : qpos + 1;
    device const int32_t *sel = sel_tokens + (uint64_t)tok * args.sel_stride;
    const uint64_t kstride = (uint64_t)(args.kv_stride ? args.kv_stride : Hkv) * D;
    const uint64_t kbase = (uint64_t)(args.kv0 + kvh) * D;

    threadgroup half  Qs[16 * D];
    threadgroup half  Ps[16 * KT];
    threadgroup float Mx[4][16];
    threadgroup float Sm[4][16];
    threadgroup int   kpos[KT];

    for (uint i = tid; i < 16 * D; i += 128) {
        const uint r = i / D, d = i % D;
        Qs[i] = r < group ? (half)(q[((uint64_t)tok * H + kvh * group + r) * D + d] * args.scale) : (half)0.0h;
    }
    const short2 fc = ds4_core_frag_coord(lane);
    const uint r0 = fc.y, r1 = fc.y + 8;

    vec<float, 8> O[2][2];
    FOR_UNROLL (short a = 0; a < 2; a++) FOR_UNROLL (short b = 0; b < 2; b++) O[a][b] = 0.0f;
    float m0 = -3.0e38f, m1 = -3.0e38f, l0 = 0.0f, l1 = 0.0f;

    for (uint t0 = 0; t0 < n; t0 += KT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint idx = t0 + tid;
            const int p = idx < n ? (args.use_sel ? sel[idx] : (int)idx) : -1;
            kpos[tid] = p > (int)qpos ? -1 : p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> S0 = 0.0f, S1 = 0.0f;
        const uint kq = sg * 32;
        const int pk00 = kpos[kq + r0], pk01 = kpos[kq + r1];
        const int pk10 = kpos[kq + 16 + r0], pk11 = kpos[kq + 16 + r1];
        device const half *k00 = k_cache + (uint64_t)max(pk00, 0) * kstride + kbase + fc.x;
        device const half *k01 = k_cache + (uint64_t)max(pk01, 0) * kstride + kbase + fc.x;
        device const half *k10 = k_cache + (uint64_t)max(pk10, 0) * kstride + kbase + fc.x;
        device const half *k11 = k_cache + (uint64_t)max(pk11, 0) * kstride + kbase + fc.x;
        FOR_UNROLL (uint kk = 0; kk < D; kk += 16) {
            vec<half, 8> a, b0, b1;
            threadgroup const half *qa = Qs + r0 * D + kk + fc.x;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                a[j] = qa[j];
                a[4 + j] = qa[8 * D + j];
                b0[j] = k00[kk + j];
                b0[4 + j] = k01[kk + j];
                b1[j] = k10[kk + j];
                b1[4 + j] = k11[kk + j];
            }
            ds4_core_frag_mma_t<true>(S0, S1, a, b0, b1);
        }
        float mx0 = -3.0e38f, mx1 = -3.0e38f;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const uint c0 = kq + fc.x + j, c1 = kq + 16 + fc.x + j;
            if (kpos[c0] < 0) { S0[j] = -3.0e38f; S0[4 + j] = -3.0e38f; }
            if (kpos[c1] < 0) { S1[j] = -3.0e38f; S1[4 + j] = -3.0e38f; }
            mx0 = max(mx0, max(S0[j], S1[j]));
            mx1 = max(mx1, max(S0[4 + j], S1[4 + j]));
        }
        mx0 = max(mx0, simd_shuffle_xor(mx0, 1)); mx0 = max(mx0, simd_shuffle_xor(mx0, 8));
        mx1 = max(mx1, simd_shuffle_xor(mx1, 1)); mx1 = max(mx1, simd_shuffle_xor(mx1, 8));
        if ((lane & 9) == 0) { Mx[sg][r0] = mx0; Mx[sg][r1] = mx1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float t0m = max(max(Mx[0][r0], Mx[1][r0]), max(Mx[2][r0], Mx[3][r0]));
        const float t1m = max(max(Mx[0][r1], Mx[1][r1]), max(Mx[2][r1], Mx[3][r1]));
        const float n0 = max(m0, t0m), n1 = max(m1, t1m);
        const float c0 = exp(m0 - n0), c1 = exp(m1 - n1);
        float s0 = 0.0f, s1 = 0.0f;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const float p00 = exp(S0[j] - n0), p01 = exp(S0[4 + j] - n1);
            const float p10 = exp(S1[j] - n0), p11 = exp(S1[4 + j] - n1);
            s0 += p00 + p10; s1 += p01 + p11;
            Ps[r0 * KT + kq + fc.x + j] = (half)p00;
            Ps[r1 * KT + kq + fc.x + j] = (half)p01;
            Ps[r0 * KT + kq + 16 + fc.x + j] = (half)p10;
            Ps[r1 * KT + kq + 16 + fc.x + j] = (half)p11;
        }
        s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 8);
        s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 8);
        if ((lane & 9) == 0) { Sm[sg][r0] = s0; Sm[sg][r1] = s1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        l0 = l0 * c0 + (Sm[0][r0] + Sm[1][r0] + Sm[2][r0] + Sm[3][r0]);
        l1 = l1 * c1 + (Sm[0][r1] + Sm[1][r1] + Sm[2][r1] + Sm[3][r1]);
        m0 = n0; m1 = n1;
        FOR_UNROLL (short a = 0; a < 2; a++) FOR_UNROLL (short b = 0; b < 2; b++) {
            FOR_UNROLL (short j = 0; j < 4; j++) { O[a][b][j] *= c0; O[a][b][4 + j] *= c1; }
        }
        FOR_UNROLL (uint kk = 0; kk < KT; kk += 16) {
            vec<half, 8> a;
            threadgroup const half *pa = Ps + r0 * KT + kk + fc.x;
            FOR_UNROLL (short j = 0; j < 4; j++) { a[j] = pa[j]; a[4 + j] = pa[8 * KT + j]; }
            const int pv0 = max(kpos[kk + r0], 0), pv1 = max(kpos[kk + r1], 0);
            device const half *v0 = v_cache + (uint64_t)pv0 * kstride + kbase + sg * 64 + fc.x;
            device const half *v1 = v_cache + (uint64_t)pv1 * kstride + kbase + sg * 64 + fc.x;
            FOR_UNROLL (short nc = 0; nc < 2; nc++) {
                vec<half, 8> b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    b0[j] = v0[nc * 32 + j];      b0[4 + j] = v1[nc * 32 + j];
                    b1[j] = v0[nc * 32 + 16 + j]; b1[4 + j] = v1[nc * 32 + 16 + j];
                }
                ds4_core_frag_mma_t<false>(O[nc][0], O[nc][1], a, b0, b1);
            }
        }
    }
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    FOR_UNROLL (short nc = 0; nc < 2; nc++) FOR_UNROLL (short f = 0; f < 2; f++) {
        const uint d = sg * 64 + nc * 32 + f * 16 + fc.x;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            if (r0 < group) {
                const uint64_t o = ((uint64_t)tok * H + kvh * group + r0) * D + d + j;
                out[o] = O[nc][f][j] * i0 * core_moe_sigmoid(gate[o]);
            }
            if (r1 < group) {
                const uint64_t o = ((uint64_t)tok * H + kvh * group + r1) * D + d + j;
                out[o] = O[nc][f][4 + j] * i1 * core_moe_sigmoid(gate[o]);
            }
        }
    }
}

struct ds4_metal_args_core_attn_prefill_nax {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_keys;
    uint32_t cap;
    uint32_t pos0;
    uint32_t has_mask;
    float    scale;
    uint32_t skip_closed;
};

kernel void kernel_core_attn_prefill_nax_d64(
        constant ds4_metal_args_core_attn_prefill_nax & args,
        device const float *q,
        device const half  *k_cache,
        device const half  *v_cache,
        device const half  *mask,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 64, KT = 128;
    const uint kvh = tgpig.x;
    const uint H = args.n_head, Hkv = args.n_head_kv, g = H / Hkv;
    const uint tpt = 16u / g;
    const uint tok0 = tgpig.y * tpt;
    if (kvh >= Hkv || tok0 >= args.n_tokens) return;

    threadgroup half  Qs[16 * D];
    threadgroup half  Ps[16 * KT];
    threadgroup float Mx[4][16];
    threadgroup float Sm[4][16];
    threadgroup float Ox[2][16 * 32];
    threadgroup uint  Open[2][4];

    for (uint i = tid; i < 16 * D; i += 128) {
        const uint r = i / D, d = i % D;
        const uint tok = tok0 + r / g, h = kvh * g + r % g;
        Qs[i] = tok < args.n_tokens ? (half)(q[((uint64_t)tok * H + h) * D + d] * args.scale) : (half)0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short2 fc = ds4_core_frag_coord(lane);
    const uint r0 = fc.y, r1 = fc.y + 8;
    const uint tk0 = tok0 + r0 / g, tk1 = tok0 + r1 / g;
    const uint qp0 = args.pos0 + tk0, qp1 = args.pos0 + tk1;
    const uint last_tok = min(tok0 + tpt, args.n_tokens) - 1u;
    const uint n = args.has_mask ? args.n_keys : min(args.n_keys, args.pos0 + last_tok + 1u);
    const uint64_t kbase = (uint64_t)kvh * args.cap * D;

    const uint nc = sg & 1u, kh = sg >> 1;
    vec<float, 8> O[2];
    O[0] = 0.0f; O[1] = 0.0f;
    float m0 = -3.0e38f, m1 = -3.0e38f, l0 = 0.0f, l1 = 0.0f;

    for (uint t0 = 0, it = 0; t0 < n; t0 += KT, it++) {
        if (args.has_mask && args.skip_closed) {
            bool open = false;
            for (uint i = tid; i < tpt * KT; i += 128) {
                const uint tok = tok0 + i / KT, c = t0 + i % KT;
                if (tok < args.n_tokens && c < n && (float)mask[(uint64_t)tok * args.n_keys + c] > -65504.0f) open = true;
            }
            open = simd_any(open);
            if (lane == 0) Open[it & 1u][sg] = open ? 1u : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((Open[it & 1u][0] | Open[it & 1u][1] | Open[it & 1u][2] | Open[it & 1u][3]) == 0u) continue;
        }
        vec<float, 8> S0 = 0.0f, S1 = 0.0f;
        const uint kq = t0 + sg * 32;
        const uint ka = min(kq + r0, n - 1u), kb = min(kq + r1, n - 1u);
        const uint kc = min(kq + 16 + r0, n - 1u), kd = min(kq + 16 + r1, n - 1u);
        device const half *k00 = k_cache + kbase + (uint64_t)ka * D + fc.x;
        device const half *k01 = k_cache + kbase + (uint64_t)kb * D + fc.x;
        device const half *k10 = k_cache + kbase + (uint64_t)kc * D + fc.x;
        device const half *k11 = k_cache + kbase + (uint64_t)kd * D + fc.x;
        FOR_UNROLL (uint kk = 0; kk < D; kk += 16) {
            vec<half, 8> a, b0, b1;
            threadgroup const half *qa = Qs + r0 * D + kk + fc.x;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                a[j] = qa[j];
                a[4 + j] = qa[8 * D + j];
                b0[j] = k00[kk + j];
                b0[4 + j] = k01[kk + j];
                b1[j] = k10[kk + j];
                b1[4 + j] = k11[kk + j];
            }
            ds4_core_frag_mma_t<true>(S0, S1, a, b0, b1);
        }
        float mx0 = -3.0e38f, mx1 = -3.0e38f;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const uint c0 = kq + fc.x + j, c1 = kq + 16 + fc.x + j;
            if (args.has_mask) {
                const float a00 = c0 < n && tk0 < args.n_tokens ? (float)mask[(uint64_t)tk0 * args.n_keys + c0] : -3.0e38f;
                const float a01 = c0 < n && tk1 < args.n_tokens ? (float)mask[(uint64_t)tk1 * args.n_keys + c0] : -3.0e38f;
                const float a10 = c1 < n && tk0 < args.n_tokens ? (float)mask[(uint64_t)tk0 * args.n_keys + c1] : -3.0e38f;
                const float a11 = c1 < n && tk1 < args.n_tokens ? (float)mask[(uint64_t)tk1 * args.n_keys + c1] : -3.0e38f;
                S0[j]     = a00 <= -65504.0f ? -3.0e38f : S0[j] + a00;
                S0[4 + j] = a01 <= -65504.0f ? -3.0e38f : S0[4 + j] + a01;
                S1[j]     = a10 <= -65504.0f ? -3.0e38f : S1[j] + a10;
                S1[4 + j] = a11 <= -65504.0f ? -3.0e38f : S1[4 + j] + a11;
            } else {
                if (!(c0 < n && c0 <= qp0)) S0[j] = -3.0e38f;
                if (!(c0 < n && c0 <= qp1)) S0[4 + j] = -3.0e38f;
                if (!(c1 < n && c1 <= qp0)) S1[j] = -3.0e38f;
                if (!(c1 < n && c1 <= qp1)) S1[4 + j] = -3.0e38f;
            }
            mx0 = max(mx0, max(S0[j], S1[j]));
            mx1 = max(mx1, max(S0[4 + j], S1[4 + j]));
        }
        mx0 = max(mx0, simd_shuffle_xor(mx0, 1)); mx0 = max(mx0, simd_shuffle_xor(mx0, 8));
        mx1 = max(mx1, simd_shuffle_xor(mx1, 1)); mx1 = max(mx1, simd_shuffle_xor(mx1, 8));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((lane & 9) == 0) { Mx[sg][r0] = mx0; Mx[sg][r1] = mx1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float t0m = max(max(Mx[0][r0], Mx[1][r0]), max(Mx[2][r0], Mx[3][r0]));
        const float t1m = max(max(Mx[0][r1], Mx[1][r1]), max(Mx[2][r1], Mx[3][r1]));
        const float n0 = max(m0, t0m), n1 = max(m1, t1m);
        const float sc0 = m0 > -1.0e38f ? exp(m0 - n0) : 0.0f, sc1 = m1 > -1.0e38f ? exp(m1 - n1) : 0.0f;
        float s0 = 0.0f, s1 = 0.0f;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const float p00 = S0[j] > -1.0e38f ? exp(S0[j] - n0) : 0.0f;
            const float p01 = S0[4 + j] > -1.0e38f ? exp(S0[4 + j] - n1) : 0.0f;
            const float p10 = S1[j] > -1.0e38f ? exp(S1[j] - n0) : 0.0f;
            const float p11 = S1[4 + j] > -1.0e38f ? exp(S1[4 + j] - n1) : 0.0f;
            s0 += p00 + p10; s1 += p01 + p11;
            Ps[r0 * KT + sg * 32 + fc.x + j] = (half)p00;
            Ps[r1 * KT + sg * 32 + fc.x + j] = (half)p01;
            Ps[r0 * KT + sg * 32 + 16 + fc.x + j] = (half)p10;
            Ps[r1 * KT + sg * 32 + 16 + fc.x + j] = (half)p11;
        }
        s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 8);
        s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 8);
        if ((lane & 9) == 0) { Sm[sg][r0] = s0; Sm[sg][r1] = s1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        l0 = l0 * sc0 + (Sm[0][r0] + Sm[1][r0] + Sm[2][r0] + Sm[3][r0]);
        l1 = l1 * sc1 + (Sm[0][r1] + Sm[1][r1] + Sm[2][r1] + Sm[3][r1]);
        m0 = n0; m1 = n1;
        FOR_UNROLL (short b = 0; b < 2; b++) FOR_UNROLL (short j = 0; j < 4; j++) { O[b][j] *= sc0; O[b][4 + j] *= sc1; }
        FOR_UNROLL (uint kk = 0; kk < KT / 2; kk += 16) {
            const uint kp = kh * 64 + kk;
            vec<half, 8> a;
            threadgroup const half *pa = Ps + r0 * KT + kp + fc.x;
            FOR_UNROLL (short j = 0; j < 4; j++) { a[j] = pa[j]; a[4 + j] = pa[8 * KT + j]; }
            const uint v0r = min(t0 + kp + r0, n - 1u), v1r = min(t0 + kp + r1, n - 1u);
            device const half *v0 = v_cache + kbase + (uint64_t)v0r * D + nc * 32 + fc.x;
            device const half *v1 = v_cache + kbase + (uint64_t)v1r * D + nc * 32 + fc.x;
            vec<half, 8> b0, b1;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                b0[j] = v0[j];      b0[4 + j] = v1[j];
                b1[j] = v0[16 + j]; b1[4 + j] = v1[16 + j];
            }
            ds4_core_frag_mma_t<false>(O[0], O[1], a, b0, b1);
        }
    }
    if (kh == 1) {
        FOR_UNROLL (short f = 0; f < 2; f++) FOR_UNROLL (short j = 0; j < 4; j++) {
            Ox[nc][r0 * 32 + f * 16 + fc.x + j] = O[f][j];
            Ox[nc][r1 * 32 + f * 16 + fc.x + j] = O[f][4 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kh == 0) {
        const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
        FOR_UNROLL (short f = 0; f < 2; f++) FOR_UNROLL (short j = 0; j < 4; j++) {
            const uint d = nc * 32 + f * 16 + fc.x + j;
            if (tk0 < args.n_tokens)
                out[((uint64_t)tk0 * H + kvh * g + r0 % g) * D + d] = (O[f][j] + Ox[nc][r0 * 32 + f * 16 + fc.x + j]) * i0;
            if (tk1 < args.n_tokens)
                out[((uint64_t)tk1 * H + kvh * g + r1 % g) * D + d] = (O[f][4 + j] + Ox[nc][r1 * 32 + f * 16 + fc.x + j]) * i1;
        }
    }
}

struct ds4_metal_args_core_attn_decode_nax {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_keys;
    uint32_t cap;
    uint32_t pos0;
    uint32_t split_k;
    uint32_t n_splits;
    float    scale;
};

template <uint NTILES>
kernel void kernel_core_attn_decode_nax_d64_impl(
        constant ds4_metal_args_core_attn_decode_nax &args,
        device const float *q,
        device const half  *k_cache,
        device const half  *v_cache,
        device float       *out,
        device float       *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 64u, KT = 64u, NTG = 64u * NTILES;
    const uint split = tgpig.x, kvh = tgpig.y;
    const uint H = args.n_head, Hkv = args.n_head_kv, g = H / Hkv;
    if (split >= args.n_splits || kvh >= Hkv) return;

    threadgroup half  Ps[NTILES * 16u * KT];
    threadgroup half  KV[KT * D];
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

    vec<half, 8> Qr[4];
    FOR_UNROLL (uint k = 0; k < 4u; k++) {
        const uint d0 = k * 16u + (uint)fc.x;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            Qr[k][j] = tk0 < args.n_tokens ? (half)(q[((uint64_t)tk0 * H + h0) * D + d0 + j] * args.scale) : (half)0.0h;
            Qr[k][4 + j] = tk1 < args.n_tokens ? (half)(q[((uint64_t)tk1 * H + h1) * D + d0 + j] * args.scale) : (half)0.0h;
        }
    }

    const uint k_start = split * args.split_k;
    const uint n_valid = min(args.n_keys, args.pos0 + args.n_tokens);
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
            kv4[i] = k_idx < k_end ? k4[(uint64_t)k_idx * 16u + c4] : half4(0.0h);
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
            if (!(c0 < k_end && tk0 < args.n_tokens && c0 <= qp0)) S0[j] = -3.0e38f;
            if (!(c0 < k_end && tk1 < args.n_tokens && c0 <= qp1)) S0[4 + j] = -3.0e38f;
            if (!(c1 < k_end && tk0 < args.n_tokens && c1 <= qp0)) S1[j] = -3.0e38f;
            if (!(c1 < k_end && tk1 < args.n_tokens && c1 <= qp1)) S1[4 + j] = -3.0e38f;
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
        const float sc0 = v0 && m0 > -1.0e38f ? exp(m0 - n0) : 1.0f;
        const float sc1 = v1 && m1 > -1.0e38f ? exp(m1 - n1) : 1.0f;
        float s0 = 0.0f, s1 = 0.0f;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const float p00 = S0[j] > -1.0e38f ? exp(S0[j] - n0) : 0.0f;
            const float p01 = S0[4 + j] > -1.0e38f ? exp(S0[4 + j] - n1) : 0.0f;
            const float p10 = S1[j] > -1.0e38f ? exp(S1[j] - n0) : 0.0f;
            const float p11 = S1[4 + j] > -1.0e38f ? exp(S1[4 + j] - n1) : 0.0f;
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
            kv4[i] = k_idx < k_end ? v4[(uint64_t)k_idx * 16u + c4] : half4(0.0h);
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

    if (args.n_splits == 1u) {
        const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
        const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
        FOR_UNROLL (short f = 0; f < 2; f++) FOR_UNROLL (short j = 0; j < 4; j++) {
            const uint d = sub * 32u + (uint)f * 16u + fc.x + j;
            if (tk0 < args.n_tokens) out[((uint64_t)tk0 * H + h0) * D + d] = O[f][j] * i0;
            if (tk1 < args.n_tokens) out[((uint64_t)tk1 * H + h1) * D + d] = O[f][4 + j] * i1;
        }
        return;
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

#define CORE_ATTN_DECODE_NAX_INSTANCE(NT_) \
template [[host_name("kernel_core_attn_decode_nax_d64_t" #NT_)]] \
kernel void kernel_core_attn_decode_nax_d64_impl<NT_>(constant ds4_metal_args_core_attn_decode_nax &, \
        device const float *, device const half *, device const half *, \
        device float *, device float *, uint3, ushort, ushort, ushort);
CORE_ATTN_DECODE_NAX_INSTANCE(1)
CORE_ATTN_DECODE_NAX_INSTANCE(2)
CORE_ATTN_DECODE_NAX_INSTANCE(3)
CORE_ATTN_DECODE_NAX_INSTANCE(4)
#undef CORE_ATTN_DECODE_NAX_INSTANCE

kernel void kernel_core_attn_decode_nax_merge_d64(
        constant ds4_metal_args_core_attn_decode_nax &args,
        device const float *part,
        device float *out,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tgpig.x, tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens || tid >= 64u) return;
    device const float *base = part + ((uint64_t)tok * args.n_head + h) * args.n_splits * 66ull;
    float mm = -3.0e38f;
    uint live = 0u, only = 0u;
    for (uint s = 0; s < args.n_splits; s++) {
        const float l = base[(uint64_t)s * 66ull + 1u];
        if (l > 0.0f) {
            mm = max(mm, base[(uint64_t)s * 66ull]);
            live++;
            only = s;
        }
    }
    if (live == 0u) {
        out[((uint64_t)tok * args.n_head + h) * 64u + tid] = 0.0f;
        return;
    }
    if (live == 1u) {
        device const float *p = base + (uint64_t)only * 66ull;
        out[((uint64_t)tok * args.n_head + h) * 64u + tid] = p[2u + tid] * (1.0f / p[1u]);
        return;
    }
    float ll = 0.0f, acc = 0.0f;
    for (uint s = 0; s < args.n_splits; s++) {
        device const float *p = base + (uint64_t)s * 66ull;
        const float l = p[1u];
        if (l > 0.0f) {
            const float c = exp(p[0u] - mm);
            ll += l * c;
            acc += p[2u + tid] * c;
        }
    }
    out[((uint64_t)tok * args.n_head + h) * 64u + tid] = acc * (ll > 0.0f ? 1.0f / ll : 0.0f);
}
#endif
