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
        k = block_k + (uint64_t)(key - args.n_ctx) * kv_dim + kvh * args.head_dim;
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
    for (uint i = tid; i < n_keys; i += ntg) l += exp(s[i] - m);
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
    for (uint i = tid; i < n_keys; i += ntg) l += exp(s[i] - m);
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
