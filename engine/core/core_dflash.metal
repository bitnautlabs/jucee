struct dflash_capture_args {
    uint n_embd;
    uint n_hc;
    uint rows;
    uint out_stride;
    uint out_offset;
};

template <typename S>
kernel void kernel_dflash_hc_capture_impl(
        constant dflash_capture_args &args,
        device const S     *hc,
        device float       *out,
        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= args.n_embd || r >= args.rows) return;
    device const S *src = hc + (uint64_t)r * args.n_hc * args.n_embd + c;
    float sum = 0.0f;
    for (uint h = 0; h < args.n_hc; h++) sum += (float)src[(uint64_t)h * args.n_embd];
    out[(uint64_t)r * args.out_stride + args.out_offset + c] = sum / (float)args.n_hc;
}

template [[host_name("kernel_dflash_hc_capture")]] kernel void kernel_dflash_hc_capture_impl<float>(
        constant dflash_capture_args &, device const float *, device float *, uint2);
template [[host_name("kernel_dflash_hc_capture_sbf16")]] kernel void kernel_dflash_hc_capture_impl<bfloat>(
        constant dflash_capture_args &, device const bfloat *, device float *, uint2);

struct dflash_conv_args {
    uint n_embd;
    uint groups;
    uint group_size;
    uint rows;
    uint site;
};

kernel void kernel_dflash_conv(
        constant dflash_conv_args &args,
        device const float *x,
        device const float *dyn,
        device const float *base,
        device float       *out,
        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= args.n_embd || t >= args.rows) return;
    const uint g = c / args.group_size;
    const uint dyn_row = 4u * args.groups;
    device const float *d = dyn + (uint64_t)t * dyn_row + args.site * 2u * args.groups;
    device const float *b = base + args.site * 2u * args.n_embd;
    const float x0 = x[(uint64_t)t * args.n_embd + c];
    float acc = 0.0f;
    acc += b[c] * x0;
    acc += d[g] * x0;
    if (t > 0) {
        const float x1 = x[(uint64_t)(t - 1u) * args.n_embd + c];
        acc += b[args.n_embd + c] * x1;
        acc += d[args.groups + g] * x1;
    }
    out[(uint64_t)t * args.n_embd + c] = acc;
}

struct dflash_head_norm_rope_args {
    uint rows;
    uint n_heads;
    uint head_dim;
    uint pos0;
    float theta;
    float eps;
    uint rope;
};

kernel void kernel_dflash_head_norm_rope(
        constant dflash_head_norm_rope_args &args,
        device float       *x,
        device const float *w,
        threadgroup float  *scratch [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint head = tg.x;
    const uint row = tg.y;
    const uint half_dim = args.head_dim / 2u;
    device float *v = x + ((uint64_t)row * args.n_heads + head) * args.head_dim;
    const float a = v[tid];
    const float b = v[tid + half_dim];
    float ss = simd_sum(a * a + b * b);
    if (lane == 0) scratch[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (ushort i = 0; i < nsg; i++) total += scratch[i];
    const float inv = rsqrt(total / (float)args.head_dim + args.eps);
    const float an = a * inv * w[tid];
    const float bn = b * inv * w[tid + half_dim];
    if (args.rope == 0u) {
        v[tid] = an;
        v[tid + half_dim] = bn;
        return;
    }
    const float freq = pow(args.theta, -2.0f * (float)tid / (float)args.head_dim);
    const float angle = (float)(args.pos0 + row) * freq;
    const float cs = cos(angle);
    const float sn = sin(angle);
    v[tid] = an * cs - bn * sn;
    v[tid + half_dim] = bn * cs + an * sn;
}

struct dflash_store_args {
    uint rows;
    uint kv_dim;
    uint pos0;
    uint cap;
};

kernel void kernel_dflash_store_kv(
        constant dflash_store_args &args,
        device const float *k,
        device const float *v,
        device float       *ring_k,
        device float       *ring_v,
        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= args.kv_dim || r >= args.rows) return;
    const uint64_t slot = (uint64_t)((args.pos0 + r) % args.cap);
    ring_k[slot * args.kv_dim + c] = k[(uint64_t)r * args.kv_dim + c];
    ring_v[slot * args.kv_dim + c] = v[(uint64_t)r * args.kv_dim + c];
}

struct dflash_store_bf16_args {
    uint rows;
    uint n_kv_heads;
    uint head_dim;
    uint pos0;
    uint cap;
};

kernel void kernel_dflash_store_kv_bf16(
        constant dflash_store_bf16_args &args,
        device const float  *k,
        device const float  *v,
        device bfloat       *ring_k,
        device bfloat       *ring_v,
        uint2 gid [[thread_position_in_grid]]) {
    const uint kv_dim = args.n_kv_heads * args.head_dim;
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= kv_dim || r >= args.rows) return;
    const uint kvh = c / args.head_dim;
    const uint d = c % args.head_dim;
    const uint64_t slot = (uint64_t)((args.pos0 + r) % args.cap);
    const uint64_t dst = ((uint64_t)kvh * args.cap + slot) * args.head_dim + d;
    ring_k[dst] = (bfloat)k[(uint64_t)r * kv_dim + c];
    ring_v[dst] = (bfloat)v[(uint64_t)r * kv_dim + c];
}

struct dflash_attn_args {
    uint rows;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint cap;
    uint block_pos;
    uint ctx_lo;
    uint n_ctx;
    uint window;
    float scale;
    uint causal;
};

kernel void kernel_dflash_attn_scores(
        constant dflash_attn_args &args,
        device const float *q,
        device const float *ring_k,
        device const float *block_k,
        device float       *scores,
        uint3 gid [[thread_position_in_grid]]) {
    const uint key = gid.x;
    const uint head = gid.y;
    const uint row = gid.z;
    const uint n_keys = args.n_ctx + args.rows;
    if (key >= n_keys || head >= args.n_heads || row >= args.rows) return;
    const uint kvh = head / (args.n_heads / args.n_kv_heads);
    const uint kv_dim = args.n_kv_heads * args.head_dim;
    device float *dst = scores + ((uint64_t)row * args.n_heads + head) * n_keys + key;
    device const float *k;
    if (key < args.n_ctx) {
        const uint kp = args.ctx_lo + key;
        const uint qp = args.block_pos + row;
        if (args.window != 0u && qp - kp >= args.window) {
            *dst = -INFINITY;
            return;
        }
        k = ring_k + (uint64_t)(kp % args.cap) * kv_dim + kvh * args.head_dim;
    } else {
        const uint bkey = key - args.n_ctx;
        if (args.causal != 0u && bkey > row) {
            *dst = -INFINITY;
            return;
        }
        k = block_k + (uint64_t)bkey * kv_dim + kvh * args.head_dim;
    }
    device const float4 *q4 = (device const float4 *)(q + ((uint64_t)row * args.n_heads + head) * args.head_dim);
    device const float4 *k4 = (device const float4 *)k;
    float acc = 0.0f;
    for (uint i = 0; i < args.head_dim / 4u; i++) acc += dot(q4[i], k4[i]);
    *dst = acc * args.scale;
}

kernel void kernel_dflash_attn_out(
        constant dflash_attn_args &args,
        device const float *scores,
        device const float *ring_v,
        device const float *block_v,
        device float       *out,
        threadgroup float  *scratch [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]],
        uint2 ntg2 [[threads_per_threadgroup]]) {
    const uint ntg = ntg2.x;
    const uint head = tg.x;
    const uint row = tg.y;
    const uint n_keys = args.n_ctx + args.rows;
    const uint kvh = head / (args.n_heads / args.n_kv_heads);
    const uint kv_dim = args.n_kv_heads * args.head_dim;
    device const float *s = scores + ((uint64_t)row * args.n_heads + head) * n_keys;

    float m = -INFINITY;
    for (uint i = tid; i < n_keys; i += ntg) m = max(m, s[i]);
    m = simd_max(m);
    if (lane == 0) scratch[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = -INFINITY;
    for (ushort i = 0; i < nsg; i++) m = max(m, scratch[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l = 0.0f;
    for (uint i = tid; i < n_keys; i += ntg) {
        const float sc = s[i];
        if (sc != -INFINITY) l += exp(sc - m);
    }
    l = simd_sum(l);
    if (lane == 0) scratch[sg] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    l = 0.0f;
    for (ushort i = 0; i < nsg; i++) l += scratch[i];

    for (uint d = tid; d < args.head_dim; d += ntg) {
        float acc = 0.0f;
        for (uint key = 0; key < n_keys; key++) {
            const float sc = s[key];
            if (sc == -INFINITY) continue;
            const float p = exp(sc - m);
            float v;
            if (key < args.n_ctx) {
                const uint kp = args.ctx_lo + key;
                v = ring_v[(uint64_t)(kp % args.cap) * kv_dim + kvh * args.head_dim + d];
            } else {
                v = block_v[(uint64_t)(key - args.n_ctx) * kv_dim + kvh * args.head_dim + d];
            }
            acc += p * v;
        }
        out[((uint64_t)row * args.n_heads + head) * args.head_dim + d] = acc / l;
    }
}

kernel void kernel_dflash_attn_out_fast(
        constant dflash_attn_args &args,
        device const float *scores,
        device const float *ring_v,
        device const float *block_v,
        device float       *out,
        threadgroup float  *scratch [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]],
        uint2 ntg2 [[threads_per_threadgroup]]) {
    constexpr uint TILE = 256u;
    const uint ntg = ntg2.x;
    const uint head = tg.x;
    const uint row = tg.y;
    const uint n_keys = args.n_ctx + args.rows;
    const uint kvh = head / (args.n_heads / args.n_kv_heads);
    const uint kv_dim = args.n_kv_heads * args.head_dim;
    device const float *s = scores + ((uint64_t)row * args.n_heads + head) * n_keys;

    float m = -INFINITY;
    for (uint i = tid; i < n_keys; i += ntg) m = max(m, s[i]);
    m = simd_max(m);
    if (lane == 0) scratch[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = -INFINITY;
    for (ushort i = 0; i < nsg; i++) m = max(m, scratch[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l = 0.0f;
    for (uint i = tid; i < n_keys; i += ntg) {
        const float sc = s[i];
        if (sc != -INFINITY) l += exp(sc - m);
    }
    l = simd_sum(l);
    if (lane == 0) scratch[sg] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    l = 0.0f;
    for (ushort i = 0; i < nsg; i++) l += scratch[i];

    threadgroup float *probs = scratch + 32u;
    device const float *rv_h = ring_v + (uint64_t)kvh * args.head_dim + tid;
    device const float *bv_h = block_v + (uint64_t)kvh * args.head_dim + tid;
    float acc = 0.0f;
    for (uint t0 = 0; t0 < n_keys; t0 += TILE) {
        const uint tn = min(TILE, n_keys - t0);
        for (uint j = tid; j < tn; j += ntg) {
            const float sc = s[t0 + j];
            probs[j] = sc == -INFINITY ? -1.0f : exp(sc - m);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < args.head_dim) {
            const uint ring_n = t0 < args.n_ctx ? min(tn, args.n_ctx - t0) : 0u;
            if (ring_n > 0u) {
                uint slot = (args.ctx_lo + t0) % args.cap;
                for (uint j = 0; j < ring_n; j++) {
                    const float p = probs[j];
                    if (p >= 0.0f) acc += p * rv_h[(uint64_t)slot * kv_dim];
                    if (++slot == args.cap) slot = 0u;
                }
            }
            for (uint j = ring_n; j < tn; j++) {
                const float p = probs[j];
                if (p >= 0.0f) acc += p * bv_h[(uint64_t)(t0 + j - args.n_ctx) * kv_dim];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < args.head_dim) out[((uint64_t)row * args.n_heads + head) * args.head_dim + tid] = acc / l;
}

struct dflash_attn_flash_args {
    uint rows;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint cap;
    uint block_pos;
    uint ctx_lo;
    uint n_ctx;
    uint window;
    float scale_log2;
    uint causal;
    uint n_splits;
};

template <typename KV, uint D, uint BT>
kernel void kernel_dflash_attn_flash_part_impl(
        constant dflash_attn_flash_args &args,
        device const float *q,
        device const KV    *ring_k,
        device const KV    *ring_v,
        device const float *block_k,
        device const float *block_v,
        device float       *out,
        device float       *part,
        uint3 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 8u;
    constexpr uint TK = 16u;
    constexpr uint NPT = D / 32u;
    constexpr uint D4 = D / 4u;
    constexpr uint ROWS_PER_STEP = 256u / D4;
    typedef vec<float, NPT> fvec;
    typedef vec<KV, 4> kv4_t;
    typedef vec<KV, NPT> kvvec;

    const uint tok0 = group.x * BT;
    const uint bt = min(BT, args.rows - tok0);
    const uint kvh = group.y % args.n_kv_heads;
    const uint q_group = group.y / args.n_kv_heads;
    const uint split = group.z;
    const uint gqa = args.n_heads / args.n_kv_heads;
    const uint g_local = q_group * NSG + (uint)sg;
    const bool active_q = g_local < gqa;
    const uint head = kvh * gqa + min(g_local, gqa - 1u);

    fvec qv[BT];
    fvec acc[BT];
    float m[BT];
    float l[BT];
#pragma unroll
    for (uint t = 0; t < BT; t++) {
        if (active_q && t < bt) {
            device const fvec *qp = (device const fvec *)(q + ((uint64_t)(tok0 + t) * args.n_heads + head) * D);
            qv[t] = qp[lane] * args.scale_log2;
        } else {
            qv[t] = fvec(0.0f);
        }
        acc[t] = fvec(0.0f);
        m[t] = -INFINITY;
        l[t] = 0.0f;
    }

    const uint n_keys = args.n_ctx + args.rows;
    const uint raw_chunk = (n_keys + args.n_splits - 1u) / args.n_splits;
    const uint chunk = args.n_splits > 1u ? ((raw_chunk + TK - 1u) / TK) * TK : n_keys;
    const uint s_lo = split * chunk;
    const uint s_hi = min(n_keys, s_lo + chunk);
    const uint r_hi = min(s_hi, args.n_ctx);
    const uint kv_dim = args.n_kv_heads * D;
    const uint kv_dim4 = kv_dim >> 2;
    const uint kvh_off4 = (kvh * D) >> 2;
    const uint64_t head_base4 = ((uint64_t)kvh * args.cap * D) >> 2;
    constexpr bool RING_HEAD_MAJOR = sizeof(KV) == 2u;

    device const kv4_t *rk4 = (device const kv4_t *)ring_k;
    device const kv4_t *rv4 = (device const kv4_t *)ring_v;
    threadgroup KV tg_k[TK * D];
    threadgroup KV tg_v[TK * D];
    threadgroup kv4_t *tgk4 = (threadgroup kv4_t *)tg_k;
    threadgroup kv4_t *tgv4 = (threadgroup kv4_t *)tg_v;

    const uint load_row0 = (uint)tid / D4;
    const uint load_col4 = (uint)tid % D4;
    uint cur_slot = s_lo < r_hi ? (args.ctx_lo + s_lo) % args.cap : 0u;

    for (uint t0 = s_lo; t0 < r_hi; t0 += TK) {
        const uint tk = min(TK, r_hi - t0);
#pragma unroll
        for (uint rs = 0; rs < TK; rs += ROWS_PER_STEP) {
            const uint k_in = rs + load_row0;
            if (k_in < tk) {
                uint slot = cur_slot + k_in;
                if (slot >= args.cap) slot = args.cap >= TK ? slot - args.cap : slot % args.cap;
                const uint64_t src4 = RING_HEAD_MAJOR
                    ? head_base4 + (uint64_t)slot * D4 + load_col4
                    : (uint64_t)slot * kv_dim4 + kvh_off4 + load_col4;
                const uint dst4 = k_in * D4 + load_col4;
                tgk4[dst4] = rk4[src4];
                tgv4[dst4] = rv4[src4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            const bool check_win = (args.window != 0u) &&
                ((args.block_pos + tok0 + bt - 1u) - (args.ctx_lo + t0) >= args.window);
#pragma unroll
            for (uint t = 0; t < BT; t++) {
                if (t < bt) {
                    const uint qp = args.block_pos + tok0 + t;
                    const fvec qt = qv[t];
                    float mt = m[t];
                    float lt = l[t];
                    fvec at = acc[t];
                    for (uint sub = 0; sub < tk; sub += 8u) {
                        const uint st = min(8u, tk - sub);
                        float sc[8];
                        float tile_max = -INFINITY;
                        if (st == 8u && !check_win) {
#pragma unroll
                            for (uint k = 0; k < 8u; k++) {
                                threadgroup const kvvec *kp = (threadgroup const kvvec *)(tg_k + (sub + k) * D);
                                const float s = simd_sum(dot(qt, fvec(kp[lane])));
                                sc[k] = s;
                                tile_max = max(tile_max, s);
                            }
                        } else {
#pragma unroll
                            for (uint k = 0; k < 8u; k++) {
                                if (k < st) {
                                    const uint key_idx = t0 + sub + k;
                                    if (check_win && (qp - (args.ctx_lo + key_idx) >= args.window)) {
                                        sc[k] = -INFINITY;
                                    } else {
                                        threadgroup const kvvec *kp = (threadgroup const kvvec *)(tg_k + (sub + k) * D);
                                        const float s = simd_sum(dot(qt, fvec(kp[lane])));
                                        sc[k] = s;
                                        tile_max = max(tile_max, s);
                                    }
                                } else {
                                    sc[k] = -INFINITY;
                                }
                            }
                        }
                        if (tile_max > -INFINITY) {
                            const float m_new = max(mt, tile_max);
                            const float corr = lt > 0.0f ? exp2(mt - m_new) : 0.0f;
                            at *= corr;
                            lt *= corr;
                            mt = m_new;
                            if (st == 8u && !check_win) {
#pragma unroll
                                for (uint k = 0; k < 8u; k++) {
                                    const float w = exp2(sc[k] - m_new);
                                    lt += w;
                                    threadgroup const kvvec *vp = (threadgroup const kvvec *)(tg_v + (sub + k) * D);
                                    at = fma(fvec(w), fvec(vp[lane]), at);
                                }
                            } else {
#pragma unroll
                                for (uint k = 0; k < 8u; k++) {
                                    if (k < st && sc[k] > -INFINITY) {
                                        const float w = exp2(sc[k] - m_new);
                                        lt += w;
                                        threadgroup const kvvec *vp = (threadgroup const kvvec *)(tg_v + (sub + k) * D);
                                        at = fma(fvec(w), fvec(vp[lane]), at);
                                    }
                                }
                            }
                        }
                    }
                    m[t] = mt;
                    l[t] = lt;
                    acc[t] = at;
                }
            }
        }
        cur_slot += TK;
        if (cur_slot >= args.cap) cur_slot = args.cap >= TK ? cur_slot - args.cap : cur_slot % args.cap;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q && s_hi > args.n_ctx) {
        const uint b_lo = s_lo > args.n_ctx ? s_lo - args.n_ctx : 0u;
        const uint b_hi = s_hi - args.n_ctx;
#pragma unroll
        for (uint t = 0; t < BT; t++) {
            if (t < bt) {
                const uint row = tok0 + t;
                const uint b_end = args.causal != 0u ? min(b_hi, row + 1u) : b_hi;
                const fvec qt = qv[t];
                float mt = m[t];
                float lt = l[t];
                fvec at = acc[t];
                for (uint bk_i = b_lo; bk_i < b_end; bk_i++) {
                    device const fvec *kp = (device const fvec *)(block_k + (uint64_t)bk_i * kv_dim + kvh * D);
                    device const fvec *vp = (device const fvec *)(block_v + (uint64_t)bk_i * kv_dim + kvh * D);
                    const float s = simd_sum(dot(qt, kp[lane]));
                    const float m_new = max(mt, s);
                    const float corr = lt > 0.0f ? exp2(mt - m_new) : 0.0f;
                    const float w = exp2(s - m_new);
                    lt = lt * corr + w;
                    at = fma(fvec(w), vp[lane], at * corr);
                    mt = m_new;
                }
                m[t] = mt;
                l[t] = lt;
                acc[t] = at;
            }
        }
    }

    if (active_q) {
        const uint stride = D + 2u;
#pragma unroll
        for (uint t = 0; t < BT; t++) {
            if (t < bt) {
                const uint row = tok0 + t;
                if (args.n_splits == 1u) {
                    const float inv = l[t] > 0.0f ? 1.0f / l[t] : 0.0f;
                    device fvec *dst = (device fvec *)(out + ((uint64_t)row * args.n_heads + head) * D);
                    dst[lane] = acc[t] * inv;
                } else {
                    device float *dst = part + (((uint64_t)row * args.n_heads + head) * args.n_splits + split) * stride;
                    if (lane == 0u) {
                        dst[0] = m[t];
                        dst[1] = l[t];
                    }
                    const fvec a = acc[t];
#pragma unroll
                    for (uint i = 0; i < NPT; i++) dst[2u + lane * NPT + i] = a[i];
                }
            }
        }
    }
}

#define DFLASH_FLASH_PART_INSTANCE(NAME_, KV_, D_, BT_) \
template [[host_name(NAME_)]] kernel void kernel_dflash_attn_flash_part_impl<KV_, D_, BT_>( \
        constant dflash_attn_flash_args &, device const float *, device const KV_ *, device const KV_ *, \
        device const float *, device const float *, device float *, device float *, uint3, ushort, ushort, ushort);
DFLASH_FLASH_PART_INSTANCE("kernel_dflash_attn_flash_part_f32_d64_b4", float, 64u, 4u)
DFLASH_FLASH_PART_INSTANCE("kernel_dflash_attn_flash_part_f32_d64_b8", float, 64u, 8u)
DFLASH_FLASH_PART_INSTANCE("kernel_dflash_attn_flash_part_f32_d128_b4", float, 128u, 4u)
DFLASH_FLASH_PART_INSTANCE("kernel_dflash_attn_flash_part_f32_d128_b8", float, 128u, 8u)
DFLASH_FLASH_PART_INSTANCE("kernel_dflash_attn_flash_part_bf16_d64_b4", bfloat, 64u, 4u)
DFLASH_FLASH_PART_INSTANCE("kernel_dflash_attn_flash_part_bf16_d64_b8", bfloat, 64u, 8u)
DFLASH_FLASH_PART_INSTANCE("kernel_dflash_attn_flash_part_bf16_d128_b4", bfloat, 128u, 4u)
DFLASH_FLASH_PART_INSTANCE("kernel_dflash_attn_flash_part_bf16_d128_b8", bfloat, 128u, 8u)
#undef DFLASH_FLASH_PART_INSTANCE

template <uint D>
kernel void kernel_dflash_attn_flash_reduce_impl(
        constant dflash_attn_flash_args &args,
        device const float *part,
        device float       *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint NPT = D / 32u;
    typedef vec<float, NPT> fvec;
    const uint head = group.x;
    const uint row = group.y;
    if (head >= args.n_heads || row >= args.rows) return;
    const uint stride = D + 2u;
    device const float *base = part + ((uint64_t)row * args.n_heads + head) * args.n_splits * stride;
    float m = -INFINITY;
    for (uint sp = 0; sp < args.n_splits; sp++) {
        const float ls = base[(uint64_t)sp * stride + 1u];
        if (ls > 0.0f) m = max(m, base[(uint64_t)sp * stride]);
    }
    float l = 0.0f;
    fvec o = fvec(0.0f);
    for (uint sp = 0; sp < args.n_splits; sp++) {
        const float ls = base[(uint64_t)sp * stride + 1u];
        if (ls > 0.0f) {
            const float sc = exp2(base[(uint64_t)sp * stride] - m);
            l += ls * sc;
            device const float *vp = base + (uint64_t)sp * stride + 2u + (uint)lane * NPT;
            fvec v;
#pragma unroll
            for (uint i = 0; i < NPT; i++) v[i] = vp[i];
            o = fma(fvec(sc), v, o);
        }
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    device fvec *dst = (device fvec *)(out + ((uint64_t)row * args.n_heads + head) * D);
    dst[lane] = o * inv;
}

template [[host_name("kernel_dflash_attn_flash_reduce_d64")]] kernel void kernel_dflash_attn_flash_reduce_impl<64u>(
        constant dflash_attn_flash_args &, device const float *, device float *, uint2, ushort);
template [[host_name("kernel_dflash_attn_flash_reduce_d128")]] kernel void kernel_dflash_attn_flash_reduce_impl<128u>(
        constant dflash_attn_flash_args &, device const float *, device float *, uint2, ushort);

#ifdef DS4_METAL_HAS_TENSOR
template <uint D>
kernel void kernel_dflash_attn_flash_nax_part_impl(
        constant dflash_attn_flash_args &args,
        device const float  *q,
        device const bfloat *ring_k,
        device const bfloat *ring_v,
        device const float  *block_k,
        device const float  *block_v,
        device float        *out,
        device float        *part,
        uint3 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint BKV = 32u;
    constexpr uint NC = D / 32u;
    constexpr uint VEC8 = D / 8u;
    const uint kvh = group.y;
    const uint split = group.z;
    const uint gqa = args.n_heads / args.n_kv_heads;
    const uint total_q = args.rows * gqa;
    const uint q_base = group.x * 64u;
    if (q_base >= total_q) return;
    const uint sg_q0 = q_base + (uint)simd * 16u;
    const bool sg_valid = sg_q0 < total_q;

    const ushort qid = lane >> 2;
    const ushort fm = (qid & 4u) | ((lane >> 1) & 3u);
    const ushort fn = ((qid & 2u) | (lane & 1u)) * 4u;

    const uint my_q[2] = { sg_q0 + (uint)fm, sg_q0 + (uint)fm + 8u };
    const bool my_live[2] = { my_q[0] < total_q, my_q[1] < total_q };
    const uint my_row[2] = {
        my_live[0] ? my_q[0] / gqa : 0u,
        my_live[1] ? my_q[1] / gqa : 0u,
    };
    const uint my_head[2] = {
        my_live[0] ? kvh * gqa + (my_q[0] % gqa) : 0u,
        my_live[1] ? kvh * gqa + (my_q[1] % gqa) : 0u,
    };
    const uint my_qp[2] = { args.block_pos + my_row[0], args.block_pos + my_row[1] };
    const uint64_t qoff[2] = {
        ((uint64_t)my_row[0] * args.n_heads + my_head[0]) * D,
        ((uint64_t)my_row[1] * args.n_heads + my_head[1]) * D,
    };

    alignas(16) threadgroup bfloat tg_q[64u * D];
    alignas(16) threadgroup bfloat tg_kv[BKV * D];

    for (uint idx = (uint)tid; idx < 64u * VEC8; idx += 128u) {
        const uint qr = idx / VEC8;
        const uint c8 = (idx % VEC8) * 8u;
        const uint qi = q_base + qr;
        if (qi < total_q) {
            const uint r = qi / gqa;
            const uint h = kvh * gqa + (qi % gqa);
            const uint64_t src = ((uint64_t)r * args.n_heads + h) * D + c8;
            *(threadgroup bfloat4 *)(tg_q + qr * D + c8) = bfloat4(*(device const float4 *)(q + src));
            *(threadgroup bfloat4 *)(tg_q + qr * D + c8 + 4u) = bfloat4(*(device const float4 *)(q + src + 4u));
        } else {
            *(threadgroup uint4 *)(tg_q + qr * D + c8) = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, D, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto tQ = tensor(tg_q + (uint)simd * 16u * D, dextents<int32_t, 2>((int32_t)D, 16));
    auto tKV = tensor(tg_kv, dextents<int32_t, 2>((int32_t)D, (int32_t)BKV));
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    auto tV_dummy = tensor((device bfloat *)ring_v, dextents<int32_t, 2>((int32_t)D, (int32_t)BKV));
    auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tV_dummy), float>();
    auto p_dst = qk_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tV_dummy), bfloat>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<pa_t, decltype(tV_dummy), float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pa_t, decltype(tV_dummy), float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pa_t, decltype(tV_dummy), float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pa_t, decltype(tV_dummy), float>();
#pragma unroll
    for (short i = 0; i < 16; ++i) {
        o0[i] = 0.0f;
        o1[i] = 0.0f;
        if (NC > 2u) {
            o2[i] = 0.0f;
            o3[i] = 0.0f;
        }
    }
    float max_s[2] = { -INFINITY, -INFINITY };
    float sum_s[2] = { 0.0f, 0.0f };

    const uint n_keys = args.n_ctx + args.rows;
    const uint raw_chunk = (n_keys + args.n_splits - 1u) / args.n_splits;
    const uint chunk = args.n_splits > 1u ? ((raw_chunk + BKV - 1u) / BKV) * BKV : n_keys;
    const uint s_lo = split * chunk;
    const uint s_hi = min(n_keys, s_lo + chunk);
    const uint kv_dim = args.n_kv_heads * D;
    const uint64_t kvh_off = (uint64_t)kvh * D;
    const uint64_t head_base = (uint64_t)kvh * args.cap * D;

    uint cur_slot = s_lo < args.n_ctx ? (args.ctx_lo + s_lo) % args.cap : 0u;
    for (uint j0 = s_lo; j0 < s_hi; j0 += BKV) {
        const uint j_cnt = min(BKV, s_hi - j0);
        const bool fast_tile = (j_cnt == BKV) && (j0 + BKV <= args.n_ctx) && (cur_slot + BKV <= args.cap);

        if (fast_tile) {
            if (sg_valid) {
                auto tK = tensor((device bfloat *)(ring_k + head_base + (uint64_t)cur_slot * D),
                                 dextents<int32_t, 2>((int32_t)D, (int32_t)BKV));
                qk_op.run(tQ, tK, s_ct);
            }
        } else {
            for (uint idx = (uint)tid; idx < BKV * VEC8; idx += 128u) {
                const uint t = idx / VEC8;
                const uint c8 = (idx % VEC8) * 8u;
                if (t < j_cnt) {
                    const uint key_idx = j0 + t;
                    if (key_idx < args.n_ctx) {
                        uint slot = cur_slot + t;
                        if (slot >= args.cap) slot = args.cap >= BKV ? slot - args.cap : slot % args.cap;
                        const uint64_t src = head_base + (uint64_t)slot * D + c8;
                        *(threadgroup uint4 *)(tg_kv + t * D + c8) = *(device const uint4 *)(ring_k + src);
                    } else {
                        const uint bkey = key_idx - args.n_ctx;
                        const uint64_t src = (uint64_t)bkey * kv_dim + kvh_off + c8;
                        *(threadgroup bfloat4 *)(tg_kv + t * D + c8) = bfloat4(*(device const float4 *)(block_k + src));
                        *(threadgroup bfloat4 *)(tg_kv + t * D + c8 + 4u) = bfloat4(*(device const float4 *)(block_k + src + 4u));
                    }
                } else {
                    *(threadgroup uint4 *)(tg_kv + t * D + c8) = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_valid) {
                qk_op.run(tQ, tKV, s_ct);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = (uint)tid; idx < BKV * VEC8; idx += 128u) {
                const uint t = idx / VEC8;
                const uint c8 = (idx % VEC8) * 8u;
                if (t < j_cnt) {
                    const uint key_idx = j0 + t;
                    if (key_idx < args.n_ctx) {
                        uint slot = cur_slot + t;
                        if (slot >= args.cap) slot = args.cap >= BKV ? slot - args.cap : slot % args.cap;
                        const uint64_t src = head_base + (uint64_t)slot * D + c8;
                        *(threadgroup uint4 *)(tg_kv + t * D + c8) = *(device const uint4 *)(ring_v + src);
                    } else {
                        const uint bkey = key_idx - args.n_ctx;
                        const uint64_t src = (uint64_t)bkey * kv_dim + kvh_off + c8;
                        *(threadgroup bfloat4 *)(tg_kv + t * D + c8) = bfloat4(*(device const float4 *)(block_v + src));
                        *(threadgroup bfloat4 *)(tg_kv + t * D + c8 + 4u) = bfloat4(*(device const float4 *)(block_v + src + 4u));
                    }
                } else {
                    *(threadgroup uint4 *)(tg_kv + t * D + c8) = uint4(0u);
                }
            }
        }

        if (sg_valid) {
            vec<float, 8> s[2];
#pragma unroll
            for (short i = 0; i < 8; ++i) {
                s[0][i] = s_ct[i] * args.scale_log2;
                s[1][i] = s_ct[8 + i] * args.scale_log2;
            }
            const bool need_mask = !fast_tile ||
                (args.window != 0u && ((args.block_pos + args.rows - 1u) - (args.ctx_lo + j0) >= args.window));
            bool kmask[2][2][4];
            if (!need_mask) {
#pragma unroll
                for (short r = 0; r < 2; ++r) {
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            kmask[r][f][j] = my_live[r];
                            if (!my_live[r]) s[f][4 * r + j] = -INFINITY;
                        }
                    }
                }
            } else {
#pragma unroll
                for (short r = 0; r < 2; ++r) {
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            const uint t = 16u * (uint)f + (uint)fn + (uint)j;
                            bool ok = my_live[r] && t < j_cnt;
                            if (ok) {
                                const uint key_idx = j0 + t;
                                if (key_idx < args.n_ctx) {
                                    if (args.window != 0u && my_qp[r] - (args.ctx_lo + key_idx) >= args.window) ok = false;
                                } else if (args.causal != 0u && (key_idx - args.n_ctx) > my_row[r]) {
                                    ok = false;
                                }
                            }
                            kmask[r][f][j] = ok;
                            if (!ok) s[f][4 * r + j] = -INFINITY;
                        }
                    }
                }
            }

            float factor[2] = { 1.0f, 1.0f };
#pragma unroll
            for (short r = 0; r < 2; ++r) {
                float m = -INFINITY;
#pragma unroll
                for (short f = 0; f < 2; ++f) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) m = fmax(m, s[f][4 * r + j]);
                }
                m = fmax(m, simd_shuffle_xor(m, 1));
                m = fmax(m, simd_shuffle_xor(m, 8));
                if (m > -INFINITY) {
                    const float m_new = fmax(max_s[r], m);
                    const float corr = sum_s[r] > 0.0f ? exp2(max_s[r] - m_new) : 0.0f;
                    float rs = 0.0f;
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            const float pv = kmask[r][f][j] ? exp2(s[f][4 * r + j] - m_new) : 0.0f;
                            s[f][4 * r + j] = pv;
                            rs += pv;
                        }
                    }
                    rs += simd_shuffle_xor(rs, 1);
                    rs += simd_shuffle_xor(rs, 8);
                    sum_s[r] = sum_s[r] * corr + rs;
                    max_s[r] = m_new;
                    factor[r] = corr;
                } else {
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) s[f][4 * r + j] = 0.0f;
                    }
                }
            }

            if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
#pragma unroll
                for (short hh = 0; hh < 2; ++hh) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) {
                        o0[8 * hh + j] *= factor[0];
                        o0[8 * hh + 4 + j] *= factor[1];
                        o1[8 * hh + j] *= factor[0];
                        o1[8 * hh + 4 + j] *= factor[1];
                        if (NC > 2u) {
                            o2[8 * hh + j] *= factor[0];
                            o2[8 * hh + 4 + j] *= factor[1];
                            o3[8 * hh + j] *= factor[0];
                            o3[8 * hh + 4 + j] *= factor[1];
                        }
                    }
                }
            }

#pragma unroll
            for (short i = 0; i < 8; ++i) {
                p_dst[i] = bfloat(s[0][i]);
                p_dst[8 + i] = bfloat(s[1][i]);
            }
            pa_ct = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(p_dst);
        }

        if (fast_tile) {
            if (sg_valid) {
                auto tV = tensor((device bfloat *)(ring_v + head_base + (uint64_t)cur_slot * D),
                                 dextents<int32_t, 2>((int32_t)D, (int32_t)BKV));
                auto v0 = tV.slice(0, 0);
                auto v1 = tV.slice(32, 0);
                pv_op.run(pa_ct, v0, o0);
                pv_op.run(pa_ct, v1, o1);
                if (NC > 2u) {
                    auto v2 = tV.slice(64, 0);
                    auto v3 = tV.slice(96, 0);
                    pv_op.run(pa_ct, v2, o2);
                    pv_op.run(pa_ct, v3, o3);
                }
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_valid) {
                auto v0 = tKV.slice(0, 0);
                auto v1 = tKV.slice(32, 0);
                pv_op.run(pa_ct, v0, o0);
                pv_op.run(pa_ct, v1, o1);
                if (NC > 2u) {
                    auto v2 = tKV.slice(64, 0);
                    auto v3 = tKV.slice(96, 0);
                    pv_op.run(pa_ct, v2, o2);
                    pv_op.run(pa_ct, v3, o3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (j0 < args.n_ctx) {
            cur_slot += BKV;
            if (cur_slot >= args.cap) cur_slot = args.cap >= BKV ? cur_slot - args.cap : cur_slot % args.cap;
        }
    }

    if (sg_valid) {
        const uint stride = D + 2u;
#pragma unroll
        for (short r = 0; r < 2; ++r) {
            if (!my_live[r]) continue;
            if (args.n_splits == 1u) {
                const float rr = sum_s[r] > 0.0f ? 1.0f / sum_s[r] : 0.0f;
#pragma unroll
                for (short cc = 0; cc < (short)NC; ++cc) {
                    const uint d0 = 32u * (uint)cc + (uint)fn;
                    const uint d1 = d0 + 16u;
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
                    *(device float4 *)(out + qoff[r] + d0) = e0 * rr;
                    *(device float4 *)(out + qoff[r] + d1) = e1 * rr;
                }
            } else {
                device float *dst = part + (((uint64_t)my_row[r] * args.n_heads + my_head[r]) * args.n_splits + split) * stride;
                if (fn == 0u) {
                    dst[0] = max_s[r];
                    dst[1] = sum_s[r];
                }
#pragma unroll
                for (short cc = 0; cc < (short)NC; ++cc) {
                    const uint d0 = 32u * (uint)cc + (uint)fn;
                    const uint d1 = d0 + 16u;
                    if (cc == 0) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            dst[2u + d0 + j] = o0[4 * r + j];
                            dst[2u + d1 + j] = o0[8 + 4 * r + j];
                        }
                    } else if (cc == 1) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            dst[2u + d0 + j] = o1[4 * r + j];
                            dst[2u + d1 + j] = o1[8 + 4 * r + j];
                        }
                    } else if (cc == 2) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            dst[2u + d0 + j] = o2[4 * r + j];
                            dst[2u + d1 + j] = o2[8 + 4 * r + j];
                        }
                    } else {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            dst[2u + d0 + j] = o3[4 * r + j];
                            dst[2u + d1 + j] = o3[8 + 4 * r + j];
                        }
                    }
                }
            }
        }
    }
}

template [[host_name("kernel_dflash_attn_flash_nax_part_d64")]] kernel void kernel_dflash_attn_flash_nax_part_impl<64u>(
        constant dflash_attn_flash_args &, device const float *, device const bfloat *, device const bfloat *,
        device const float *, device const float *, device float *, device float *, uint3, ushort, ushort, ushort);
template [[host_name("kernel_dflash_attn_flash_nax_part_d128")]] kernel void kernel_dflash_attn_flash_nax_part_impl<128u>(
        constant dflash_attn_flash_args &, device const float *, device const bfloat *, device const bfloat *,
        device const float *, device const float *, device float *, device float *, uint3, ushort, ushort, ushort);
#endif

struct dflash_topk_args {
    uint n;
    uint k;
};

kernel void kernel_dflash_topk(
        constant dflash_topk_args &args,
        device const float *x,
        device float       *values,
        device int         *indices,
        threadgroup float  *tg_val [[threadgroup(0)]],
        threadgroup int    *tg_idx [[threadgroup(1)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    constexpr uint KMAX = 16u;
    float lv[KMAX];
    int li[KMAX];
    for (uint i = 0; i < KMAX; i++) { lv[i] = -INFINITY; li[i] = 0x7fffffff; }
    device const float *src = x + (uint64_t)row * args.n;
    for (uint j = tid; j < args.n; j += ntg) {
        const float v = src[j];
        if (!(v > lv[args.k - 1u])) continue;
        uint p = args.k - 1u;
        while (p > 0 && v > lv[p - 1u]) {
            lv[p] = lv[p - 1u];
            li[p] = li[p - 1u];
            p--;
        }
        lv[p] = v;
        li[p] = (int)j;
    }
    uint head = 0;
    for (uint r = 0; r < args.k; r++) {
        float bv = head < args.k ? lv[head] : -INFINITY;
        int bi = head < args.k ? li[head] : 0x7fffffff;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { tg_val[sg] = bv; tg_idx[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = tg_val[0];
        int wi = tg_idx[0];
        for (ushort i = 1; i < nsg; i++) {
            if (tg_val[i] > wv || (tg_val[i] == wv && tg_idx[i] < wi)) {
                wv = tg_val[i];
                wi = tg_idx[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (head < args.k && li[head] == wi) head++;
        if (tid == 0) {
            values[(uint64_t)row * args.k + r] = wv;
            indices[(uint64_t)row * args.k + r] = wi;
        }
    }
}

struct dflash_topk_split_args {
    uint n;
    uint k;
    uint n_splits;
    uint chunk;
};

kernel void kernel_dflash_topk_split(
        constant dflash_topk_split_args &args,
        device const float *x,
        device float       *part_val,
        device int         *part_idx,
        threadgroup float  *tg_val [[threadgroup(0)]],
        threadgroup int    *tg_idx [[threadgroup(1)]],
        uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]],
        uint2 ntg2 [[threads_per_threadgroup]]) {
    constexpr uint KMAX = 16u;
    const uint ntg = ntg2.x;
    const uint split = tg.x;
    const uint row = tg.y;
    const uint j0 = split * args.chunk;
    const uint j1 = min(args.n, j0 + args.chunk);
    float lv[KMAX];
    int li[KMAX];
    for (uint i = 0; i < KMAX; i++) { lv[i] = -INFINITY; li[i] = 0x7fffffff; }
    device const float *src = x + (uint64_t)row * args.n;
    for (uint j = j0 + tid; j < j1; j += ntg) {
        const float v = src[j];
        if (!(v > lv[args.k - 1u])) continue;
        uint p = args.k - 1u;
        while (p > 0 && v > lv[p - 1u]) {
            lv[p] = lv[p - 1u];
            li[p] = li[p - 1u];
            p--;
        }
        lv[p] = v;
        li[p] = (int)j;
    }
    uint head = 0;
    const uint64_t dst_off = ((uint64_t)row * args.n_splits + split) * args.k;
    for (uint r = 0; r < args.k; r++) {
        float bv = head < args.k ? lv[head] : -INFINITY;
        int bi = head < args.k ? li[head] : 0x7fffffff;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { tg_val[sg] = bv; tg_idx[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = tg_val[0];
        int wi = tg_idx[0];
        for (ushort i = 1; i < nsg; i++) {
            if (tg_val[i] > wv || (tg_val[i] == wv && tg_idx[i] < wi)) {
                wv = tg_val[i];
                wi = tg_idx[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (head < args.k && li[head] == wi) head++;
        if (tid == 0) {
            part_val[dst_off + r] = wv;
            part_idx[dst_off + r] = wi;
        }
    }
}

kernel void kernel_dflash_topk_merge(
        constant dflash_topk_split_args &args,
        device const float *part_val,
        device const int   *part_idx,
        device float       *values,
        device int         *indices,
        threadgroup float  *tg_val [[threadgroup(0)]],
        threadgroup int    *tg_idx [[threadgroup(1)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    constexpr uint KMAX = 16u;
    const uint m = args.n_splits * args.k;
    float lv[KMAX];
    int li[KMAX];
    for (uint i = 0; i < KMAX; i++) { lv[i] = -INFINITY; li[i] = 0x7fffffff; }
    device const float *sv = part_val + (uint64_t)row * m;
    device const int *si = part_idx + (uint64_t)row * m;
    for (uint j = tid; j < m; j += ntg) {
        const float v = sv[j];
        const int idx = si[j];
        if (idx == 0x7fffffff) continue;
        if (!(v > lv[args.k - 1u] || (v == lv[args.k - 1u] && idx < li[args.k - 1u]))) continue;
        uint p = args.k - 1u;
        while (p > 0 && (v > lv[p - 1u] || (v == lv[p - 1u] && idx < li[p - 1u]))) {
            lv[p] = lv[p - 1u];
            li[p] = li[p - 1u];
            p--;
        }
        lv[p] = v;
        li[p] = idx;
    }
    uint head = 0;
    for (uint r = 0; r < args.k; r++) {
        float bv = head < args.k ? lv[head] : -INFINITY;
        int bi = head < args.k ? li[head] : 0x7fffffff;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { tg_val[sg] = bv; tg_idx[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = tg_val[0];
        int wi = tg_idx[0];
        for (ushort i = 1; i < nsg; i++) {
            if (tg_val[i] > wv || (tg_val[i] == wv && tg_idx[i] < wi)) {
                wv = tg_val[i];
                wi = tg_idx[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (head < args.k && li[head] == wi) head++;
        if (tid == 0) {
            values[(uint64_t)row * args.k + r] = wv;
            indices[(uint64_t)row * args.k + r] = wi;
        }
    }
}
