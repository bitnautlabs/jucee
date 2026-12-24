struct ds4_metal_args_hy4_hc {
    uint32_t rows;
    uint32_t n_embd;
    uint32_t n_hc;
    float eps;
};

// layer: own: HY4-Flash's hyper-connection gates are two sigmoid pre and post gates, not a Sinkhorn split
kernel void kernel_hy4_hc_pre(
        constant ds4_metal_args_hy4_hc &args,
        device const float *mix,
        device const float *scale,
        device const float *base,
        device float *split,
        uint gid [[thread_position_in_grid]]) {
    const uint32_t row = gid / args.n_hc;
    const uint32_t s = gid % args.n_hc;
    if (row >= args.rows) return;
    const uint32_t hc = args.n_hc;
    const device float *m = mix + (uint64_t)row * 2u * hc;
    const float eps = args.eps;
    split[(uint64_t)row * 2u * hc + s] = 1.0f / (1.0f + exp(-(m[s] * scale[0] + base[s]))) + eps;
    split[(uint64_t)row * 2u * hc + hc + s] =
        2.0f / (1.0f + exp(-(m[hc + s] * scale[1] + base[hc + s]))) + eps;
}


// layer: own: HY4-Flash's head mixes the four streams through one sigmoid gate, not the block's two
kernel void kernel_hy4_hc_out(
        constant ds4_metal_args_hy4_hc &args,
        device const float *mix,
        device const float *scale,
        device const float *base,
        device float *gate,
        uint gid [[thread_position_in_grid]]) {
    const uint32_t row = gid / args.n_hc;
    const uint32_t s = gid % args.n_hc;
    if (row >= args.rows) return;
    const device float *m = mix + (uint64_t)row * args.n_hc;
    gate[(uint64_t)row * args.n_hc + s] =
        1.0f / (1.0f + exp(-(m[s] * scale[0] + base[s]))) + args.eps;
}

// layer: own: HY4-Flash's block write scales each of the four streams by its post gate
kernel void kernel_hy4_hc_post(
        constant ds4_metal_args_hy4_hc &args,
        device const float *value,
        device const float *split,
        device float *hc,
        uint gid [[thread_position_in_grid]]) {
    const uint32_t row = gid / args.n_embd;
    const uint32_t e = gid % args.n_embd;
    if (row >= args.rows) return;
    const uint32_t nstream = args.n_hc, E = args.n_embd;
    const float v = value[(uint64_t)row * E + e];
    device float *out = hc + (uint64_t)row * nstream * E;
    for (uint32_t s = 0; s < nstream; s++)
        out[(uint64_t)s * E + e] += split[(uint64_t)row * 2u * nstream + nstream + s] * v;
}

static inline float hy4_rms_scale(float sumf, threadgroup float *shmem, ushort sgitg, ushort tiisg, int32_t n,
                                  float eps) {
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) shmem[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = shmem[tiisg];
    sumf = simd_sum(sumf);
    const float mean = sumf / n;
    return 1.0f / sqrt(mean + eps);
}

struct ds4_metal_args_hy4_hc_norm {
    uint32_t rows;
    uint32_t n_embd;
    uint32_t n_hc;
    int32_t n;
    float eps;
};

// layer: own: HY4-Flash reads its four streams through the pre gates straight into the block's norm
kernel void kernel_hy4_hc_read_norm(
        constant ds4_metal_args_hy4_hc_norm &args,
        device const float *hc,
        device const float *split,
        device const float4 *w,
        device float *pre,
        device float *normed,
        threadgroup float *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    const uint32_t row = tgpig.x, E = args.n_embd, nstream = args.n_hc;
    device const float *x = hc + (uint64_t)row * nstream * E;
    device const float *g = split + (uint64_t)row * 2u * nstream;
    device float4 *p = (device float4 *)(pre + (uint64_t)row * E);
    const int n4 = args.n / 4;
    float sumf = 0.0f;
    for (int i = tpitg.x; i < n4; i += ntg.x) {
        float4 v;
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t d = 4u * (uint32_t)i + k;
            float acc = 0.0f;
            for (uint32_t s = 0; s < nstream; s++) {
                const float xv = x[(uint64_t)s * E + d];
                const float wv = g[s];
                acc += xv * wv;
            }
            v[k] = acc;
        }
        p[i] = v;
        sumf += dot(p[i], p[i]);
    }
    const float scale = hy4_rms_scale(sumf, shmem, sgitg, tiisg, args.n, args.eps);
    device float4 *y = (device float4 *)(normed + (uint64_t)row * E);
    for (int i = tpitg.x; i < n4; i += ntg.x) y[i] = (p[i] * scale) * w[i];
}

struct ds4_metal_args_hy4_hc_mix {
    uint32_t rows;
    uint32_t n;
    uint32_t slices;
    uint32_t width;
};

// layer: own: HY4-Flash mixes its four streams with one pass over them, the eight gate dots and the sum of squares together
kernel void kernel_hy4_hc_mix_part(
        constant ds4_metal_args_hy4_hc_mix &args,
        device const float *hc,
        device const float *fn,
        device float *part,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort2 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort2 ntg [[threads_per_threadgroup]]) {
    threadgroup float red[32 * 9];
    const uint32_t slice = tgpig.x, row = tgpig.y, n = args.n;
    device const float *x = hc + (uint64_t)row * n;
    const uint32_t lo = slice * args.width, hi = min(lo + args.width, n);
    float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = lo + tpitg.x; i < hi; i += ntg.x) {
        const float v = x[i];
        for (uint32_t k = 0; k < 8u; k++) acc[k] += fn[(uint64_t)k * n + i] * v;
        acc[8] += v * v;
    }
    for (uint32_t k = 0; k < 9u; k++) {
        const float s = simd_sum(acc[k]);
        if (tiisg == 0) red[sgitg * 9u + k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tpitg.x < 9u) {
        const uint32_t groups = (ntg.x + 31u) / 32u;
        float s = 0.0f;
        for (uint32_t g = 0; g < groups; g++) s += red[g * 9u + tpitg.x];
        part[((uint64_t)row * args.slices + slice) * 9u + tpitg.x] = s;
    }
}

struct ds4_metal_args_hy4_hc_pre_read {
    uint32_t rows;
    uint32_t n_embd;
    uint32_t slices;
    float rms_eps;
    float gate_eps;
};

// layer: own: HY4-Flash turns the stream mix into its pre and post gates and reads the streams through them into the block's norm in one pass
template <typename HcPtr, typename PartPtr, typename NormPtr>
static inline void hy4_hc_pre_read_row(
        constant ds4_metal_args_hy4_hc_pre_read &args,
        HcPtr hc,
        PartPtr part,
        device const float *scale,
        device const float *base,
        device const float4 *w,
        device float *split,
        device float *pre,
        NormPtr normed,
        threadgroup float *shmem,
        threadgroup float *raw,
        threadgroup float *gate,
        threadgroup float *parts,
        uint32_t row,
        uint tid,
        uint nth,
        ushort sgitg,
        ushort tiisg) {
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    const uint32_t E = args.n_embd, S = args.slices;
    auto p = part + (uint64_t)row * S * 9u;
    for (uint32_t i = tid; i < S * 9u; i += nth) parts[i] = p[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 9u) {
        float s = 0.0f;
        for (uint32_t j = 0; j < S; j++) s += parts[j * 9u + tid];
        raw[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        const uint32_t k = tid;
        const float inv = 1.0f / sqrt(raw[8] / (float)(4u * E) + args.rms_eps);
        const float m = raw[k] * inv;
        const float v = k < 4u ? 1.0f / (1.0f + exp(-(m * scale[0] + base[k]))) + args.gate_eps
                               : 2.0f / (1.0f + exp(-(m * scale[1] + base[k]))) + args.gate_eps;
        gate[k] = v;
        split[(uint64_t)row * 8u + k] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto x = hc + (uint64_t)row * 4u * E;
    device float4 *pv = (device float4 *)(pre + (uint64_t)row * E);
    const int n4 = (int)(E / 4u);
    float sumf = 0.0f;
    for (int i = (int)tid; i < n4; i += (int)nth) {
        float4 v;
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t d = 4u * (uint32_t)i + k;
            float acc = 0.0f;
            for (uint32_t s = 0; s < 4u; s++) acc += x[(uint64_t)s * E + d] * gate[s];
            v[k] = acc;
        }
        pv[i] = v;
        sumf += dot(v, v);
    }
    const float sc = hy4_rms_scale(sumf, shmem, sgitg, tiisg, (int32_t)E, args.rms_eps);
    auto y = normed + (uint64_t)row * E;
    for (int i = (int)tid; i < n4; i += (int)nth) {
        const float4 o = (pv[i] * sc) * w[i];
        for (uint32_t k = 0; k < 4u; k++) y[4u * (uint32_t)i + k] = o[k];
    }
}

// layer: own: HY4-Flash turns the stream mix into its pre and post gates and reads the streams through them into the block's norm in one pass
kernel void kernel_hy4_hc_pre_read(
        constant ds4_metal_args_hy4_hc_pre_read &args,
        device const float *hc,
        device const float *part,
        device const float *scale,
        device const float *base,
        device const float4 *w,
        device float *split,
        device float *pre,
        device float *normed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    threadgroup float shmem[32];
    threadgroup float raw[9];
    threadgroup float gate[8];
    threadgroup float parts[64u * 9u];
    hy4_hc_pre_read_row(args, hc, part, scale, base, w, split, pre, normed, shmem, raw, gate, parts, tgpig.x, tpitg.x,
                        ntg.x, sgitg, tiisg);
}

// layer: own: HY4-Flash norms the block's output straight into its four streams through the post gates
kernel void kernel_hy4_norm_hc_post(
        constant ds4_metal_args_hy4_hc_norm &args,
        device const float *value,
        device const float4 *w,
        device const float *split,
        device float *normed,
        device float *hc,
        threadgroup float *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    const uint32_t row = tgpig.x, E = args.n_embd, nstream = args.n_hc;
    device const float4 *x = (device const float4 *)(value + (uint64_t)row * E);
    const int n4 = args.n / 4;
    const bool reg_ok = n4 <= 4 * (int)ntg.x && (E & 3u) == 0u && nstream <= 4u;
    float4 vx[4];
    float sumf = 0.0f;
    if (reg_ok) {
        int idx = 0;
        for (int i = tpitg.x; i < n4; i += ntg.x, idx++) {
            const float4 xi = x[i];
            vx[idx] = xi;
            sumf += dot(xi, xi);
        }
    } else {
        for (int i = tpitg.x; i < n4; i += ntg.x) sumf += dot(x[i], x[i]);
    }
    const float scale = hy4_rms_scale(sumf, shmem, sgitg, tiisg, args.n, args.eps);
    device float4 *y = (device float4 *)(normed + (uint64_t)row * E);
    device float *out = hc + (uint64_t)row * nstream * E;
    device const float *g = split + (uint64_t)row * 2u * nstream + nstream;
    if (reg_ok) {
        const uint32_t E4 = E >> 2;
        device float4 *out4 = (device float4 *)out;
        float gs[4];
        for (uint32_t s = 0; s < nstream; s++) gs[s] = g[s];
        int idx = 0;
        for (int i = tpitg.x; i < n4; i += ntg.x, idx++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            const float4 v = (vx[idx] * scale) * w[i];
            y[i] = v;
            for (uint32_t s = 0; s < nstream; s++)
                out4[(uint64_t)s * E4 + (uint32_t)i] = fma(float4(gs[s]), v, out4[(uint64_t)s * E4 + (uint32_t)i]);
        }
        return;
    }
    for (int i = tpitg.x; i < n4; i += ntg.x) {
        y[i] = (x[i] * scale) * w[i];
        const float4 v = y[i];
        for (uint32_t k = 0; k < 4u; k++)
            for (uint32_t s = 0; s < nstream; s++)
                out[(uint64_t)s * E + 4u * (uint32_t)i + k] += g[s] * v[k];
    }
}

// layer: own: HY4-Flash adds its shared expert to the routed output as it norms the sum into its four streams
kernel void kernel_hy4_norm_hc_post_add(
        constant ds4_metal_args_hy4_hc_norm &args,
        device const float *value,
        device const float4 *w,
        device const float *split,
        device float *normed,
        device float *hc,
        device const float *value2,
        threadgroup float *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    const uint32_t row = tgpig.x, E = args.n_embd, nstream = args.n_hc;
    device const float4 *a = (device const float4 *)(value + (uint64_t)row * E);
    device const float4 *b = (device const float4 *)(value2 + (uint64_t)row * E);
    const int n4 = args.n / 4;
    const bool reg_ok = n4 <= 4 * (int)ntg.x && (E & 3u) == 0u && nstream <= 4u;
    float4 vx[4];
    float sumf = 0.0f;
    if (reg_ok) {
        int idx = 0;
        for (int i = tpitg.x; i < n4; i += ntg.x, idx++) {
            const float4 x = a[i] + b[i];
            vx[idx] = x;
            sumf += dot(x, x);
        }
    } else {
        for (int i = tpitg.x; i < n4; i += ntg.x) {
            const float4 x = a[i] + b[i];
            sumf += dot(x, x);
        }
    }
    const float scale = hy4_rms_scale(sumf, shmem, sgitg, tiisg, args.n, args.eps);
    device float4 *y = (device float4 *)(normed + (uint64_t)row * E);
    device float *out = hc + (uint64_t)row * nstream * E;
    device const float *g = split + (uint64_t)row * 2u * nstream + nstream;
    if (reg_ok) {
        const uint32_t E4 = E >> 2;
        device float4 *out4 = (device float4 *)out;
        float gs[4];
        for (uint32_t s = 0; s < nstream; s++) gs[s] = g[s];
        int idx = 0;
        for (int i = tpitg.x; i < n4; i += ntg.x, idx++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            const float4 v = (vx[idx] * scale) * w[i];
            y[i] = v;
            for (uint32_t s = 0; s < nstream; s++)
                out4[(uint64_t)s * E4 + (uint32_t)i] = fma(float4(gs[s]), v, out4[(uint64_t)s * E4 + (uint32_t)i]);
        }
        return;
    }
    for (int i = tpitg.x; i < n4; i += ntg.x) {
        y[i] = ((a[i] + b[i]) * scale) * w[i];
        const float4 v = y[i];
        for (uint32_t k = 0; k < 4u; k++)
            for (uint32_t s = 0; s < nstream; s++)
                out[(uint64_t)s * E + 4u * (uint32_t)i + k] += g[s] * v[k];
    }
}

struct ds4_metal_args_hy4_hc_post_mix {
    uint32_t rows;
    uint32_t n_embd;
    uint32_t n_hc;
    int32_t n;
    float eps;
    uint32_t slices;
    uint32_t width;
};

// layer: own: HY4-Flash norms the block's output into its four streams and sums the next block's stream mix from them on the mix's grid
template <bool ADD, typename HcPtr, typename PartPtr, typename NormPtr>
static inline void hy4_post_mix_slice(
        constant ds4_metal_args_hy4_hc_post_mix &args,
        device const float *value,
        device const float4 *w,
        device const float *split,
        NormPtr normed,
        HcPtr hc,
        device const float *value2,
        device const float *fn,
        PartPtr part,
        threadgroup float *shmem,
        threadgroup float *fresh,
        threadgroup float *red,
        uint3 tgpig,
        ushort3 tpitg,
        ushort sgitg,
        ushort tiisg,
        ushort3 ntg) {
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    const uint32_t slice = tgpig.x, row = tgpig.y, E = args.n_embd, nstream = args.n_hc, n = nstream * E;
    device const float4 *a = (device const float4 *)(value + (uint64_t)row * E);
    device const float4 *b = (device const float4 *)(value2 + (uint64_t)row * E);
    const int n4 = args.n / 4;
    float sumf = 0.0f;
    for (int i = tpitg.x; i < n4; i += ntg.x) {
        if (ADD) {
            const float4 x = a[i] + b[i];
            sumf += dot(x, x);
        } else {
            sumf += dot(a[i], a[i]);
        }
    }
    const float scale = hy4_rms_scale(sumf, shmem, sgitg, tiisg, args.n, args.eps);
    const uint32_t lo = slice * args.width, hi = min(lo + args.width, n), s = lo / E, d0 = lo % E;
    auto y = normed + (uint64_t)row * E;
    auto out = hc + (uint64_t)row * nstream * E;
    device const float *g = split + (uint64_t)row * 2u * nstream + nstream;
    for (uint32_t j = tpitg.x; j < args.width / 4u; j += ntg.x) {
        const int i = (int)(d0 / 4u + j);
        const float4 v = ADD ? ((a[i] + b[i]) * scale) * w[i] : (a[i] * scale) * w[i];
        if (s == 0u)
            for (uint32_t k = 0; k < 4u; k++) y[4u * (uint32_t)i + k] = v[k];
        for (uint32_t k = 0; k < 4u; k++) {
            out[(uint64_t)s * E + 4u * (uint32_t)i + k] += g[s] * v[k];
            fresh[4u * j + k] = out[(uint64_t)s * E + 4u * (uint32_t)i + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (tpitg.x < args.width) {
        for (uint32_t i = lo + tpitg.x; i < hi; i += args.width) {
            const float v = fresh[i - lo];
            for (uint32_t k = 0; k < 8u; k++) acc[k] += fn[(uint64_t)k * n + i] * v;
            acc[8] += v * v;
        }
    }
    const uint32_t groups = args.width / 32u;
    for (uint32_t k = 0; k < 9u; k++) {
        const float t = simd_sum(acc[k]);
        if (tiisg == 0 && sgitg < groups) red[sgitg * 9u + k] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tpitg.x < 9u) {
        float t = 0.0f;
        for (uint32_t q = 0; q < groups; q++) t += red[q * 9u + tpitg.x];
        part[((uint64_t)row * args.slices + slice) * 9u + tpitg.x] = t;
    }
}

// layer: own: HY4-Flash norms the block's output into its four streams and sums the next block's stream mix from them on the mix's grid
template <bool ADD>
kernel void kernel_hy4_norm_hc_post_mix_impl(
        constant ds4_metal_args_hy4_hc_post_mix &args,
        device const float *value,
        device const float4 *w,
        device const float *split,
        device float *normed,
        device float *hc,
        device const float *value2,
        device const float *fn,
        device float *part,
        threadgroup float *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    threadgroup float fresh[256];
    threadgroup float red[32 * 9];
    hy4_post_mix_slice<ADD>(args, value, w, split, normed, hc, value2, fn, part, shmem, fresh, red, tgpig, tpitg,
                            sgitg, tiisg, ntg);
}

typedef decltype(kernel_hy4_norm_hc_post_mix_impl<false>) kernel_hy4_norm_hc_post_mix_t;

template [[host_name("kernel_hy4_norm_hc_post_mix")]] kernel kernel_hy4_norm_hc_post_mix_t
    kernel_hy4_norm_hc_post_mix_impl<false>;

typedef decltype(kernel_hy4_norm_hc_post_mix_impl<true>) kernel_hy4_norm_hc_post_add_mix_t;

template [[host_name("kernel_hy4_norm_hc_post_add_mix")]] kernel kernel_hy4_norm_hc_post_add_mix_t
    kernel_hy4_norm_hc_post_mix_impl<true>;

// layer: own: HY4-Flash's post counts its row's slices in and the last one reads the four streams for the next block, so the read needs no dispatch of its own
template <bool ADD>
kernel void kernel_hy4_norm_hc_post_mix_read_impl(
        constant ds4_metal_args_hy4_hc_post_mix &args [[buffer(0)]],
        device const float *value [[buffer(1)]],
        device const float4 *w [[buffer(2)]],
        device float *split [[buffer(3)]],
        coherent(device) device float *normed [[buffer(4)]],
        coherent(device) device float *hc [[buffer(5)]],
        device const float *value2 [[buffer(6)]],
        device const float *fn [[buffer(7)]],
        coherent(device) device float *part [[buffer(8)]],
        constant ds4_metal_args_hy4_hc_pre_read &rargs [[buffer(9)]],
        device const float *rscale [[buffer(10)]],
        device const float *rbase [[buffer(11)]],
        device const float4 *rw [[buffer(12)]],
        device float *pre [[buffer(13)]],
        device atomic_uint *ctl [[buffer(14)]],
        threadgroup float *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    threadgroup float fresh[256];
    threadgroup float red[32 * 9];
    threadgroup float raw[9];
    threadgroup float gate[8];
    threadgroup float parts[64u * 9u];
    threadgroup uint32_t last;
    hy4_post_mix_slice<ADD>(args, value, w, split, normed, hc, value2, fn, part, shmem, fresh, red, tgpig, tpitg,
                            sgitg, tiisg, ntg);
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    if (tpitg.x == 0) {
        device atomic_uint *count = ctl + tgpig.y;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        last = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed) + 1u == args.slices ? 1u : 0u;
        if (last) atomic_store_explicit(count, 0u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    if (!last) return;
    hy4_hc_pre_read_row(rargs, hc, part, rscale, rbase, rw, split, pre, normed, shmem, raw, gate, parts, tgpig.y,
                        tpitg.x, ntg.x, sgitg, tiisg);
}

typedef decltype(kernel_hy4_norm_hc_post_mix_read_impl<false>) kernel_hy4_norm_hc_post_mix_read_t;

template [[host_name("kernel_hy4_norm_hc_post_mix_read")]] kernel kernel_hy4_norm_hc_post_mix_read_t
    kernel_hy4_norm_hc_post_mix_read_impl<false>;

typedef decltype(kernel_hy4_norm_hc_post_mix_read_impl<true>) kernel_hy4_norm_hc_post_add_mix_read_t;

template [[host_name("kernel_hy4_norm_hc_post_add_mix_read")]] kernel kernel_hy4_norm_hc_post_add_mix_read_t
    kernel_hy4_norm_hc_post_mix_read_impl<true>;

// layer: own: HY4-Flash updates four streams and mixes up to sixteen batch rows while reading fn once per slice without device atomics
template <bool ADD>
kernel void kernel_hy4_norm_hc_post_mix_rows_impl(
        constant ds4_metal_args_hy4_hc_post_mix &args [[buffer(0)]],
        device const float *value [[buffer(1)]],
        device const float4 *w [[buffer(2)]],
        device const float *split [[buffer(3)]],
        device float *normed [[buffer(4)]],
        device float *hc [[buffer(5)]],
        device const float *value2 [[buffer(6)]],
        device const float *fn [[buffer(7)]],
        device float *part [[buffer(8)]],
        threadgroup float *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    threadgroup float fresh[8][256];
    threadgroup float red[8][9 * 8];
    const uint32_t slice = tgpig.x, E = args.n_embd, nstream = args.n_hc, n = nstream * E;
    const uint32_t lo = slice * args.width, s = lo / E, d0 = lo % E;
    const int n4 = args.n / 4;
    const uint32_t q = tpitg.x >> 8u;
    const uint32_t lane256 = tpitg.x & 255u;
    const uint32_t qsg = lane256 >> 5u;
    const uint32_t k0 = 2u * q, k1 = k0 + 1u;
    const uint32_t idx = lo + lane256;
    const float f0 = fn[(uint64_t)k0 * n + idx];
    const float f1 = fn[(uint64_t)k1 * n + idx];
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    for (uint32_t r0 = 0; r0 < args.rows; r0 += 8u) {
        const uint32_t cn = min(8u, args.rows - r0);
        for (uint32_t j = 0; j < cn; j++) {
            const uint32_t row = r0 + j;
            device const float4 *a = (device const float4 *)(value + (uint64_t)row * E);
            device const float4 *b = (device const float4 *)(value2 + (uint64_t)row * E);
            float sumf = 0.0f;
            for (int i = tpitg.x; i < n4; i += ntg.x) {
                if (ADD) {
                    const float4 x = a[i] + b[i];
                    sumf += dot(x, x);
                } else {
                    sumf += dot(a[i], a[i]);
                }
            }
            const float scale = hy4_rms_scale(sumf, shmem, sgitg, tiisg, args.n, args.eps);
            if (tpitg.x < 64u) {
                device float *y = normed + (uint64_t)row * E;
                device float *out = hc + (uint64_t)row * nstream * E;
                device const float *g = split + (uint64_t)row * 2u * nstream + nstream;
                const int i = (int)(d0 / 4u + tpitg.x);
                const float4 v = ADD ? ((a[i] + b[i]) * scale) * w[i] : (a[i] * scale) * w[i];
                if (s == 0u)
                    for (uint32_t k = 0; k < 4u; k++) y[4u * (uint32_t)i + k] = v[k];
                for (uint32_t k = 0; k < 4u; k++) {
                    out[(uint64_t)s * E + 4u * (uint32_t)i + k] += g[s] * v[k];
                    fresh[j][4u * tpitg.x + k] = out[(uint64_t)s * E + 4u * (uint32_t)i + k];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint32_t j = 0; j < cn; j++) {
            const float v = fresh[j][lane256];
            const float t0 = simd_sum(0.0f + f0 * v);
            const float t1 = simd_sum(0.0f + f1 * v);
            if (tiisg == 0) {
                red[j][k0 * 8u + qsg] = t0;
                red[j][k1 * 8u + qsg] = t1;
            }
            if (q == 0u) {
                const float t8 = simd_sum(0.0f + v * v);
                if (tiisg == 0) red[j][8u * 8u + qsg] = t8;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tpitg.x < cn * 9u) {
            const uint32_t j = tpitg.x / 9u, ch = tpitg.x % 9u;
            float t = 0.0f;
            for (uint32_t g = 0; g < 8u; g++) t += red[j][ch * 8u + g];
            part[((uint64_t)(r0 + j) * args.slices + slice) * 9u + ch] = t;
        }
        if (r0 + 8u < args.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

typedef decltype(kernel_hy4_norm_hc_post_mix_rows_impl<false>) kernel_hy4_norm_hc_post_mix_rows_t;

template [[host_name("kernel_hy4_norm_hc_post_mix_rows")]] kernel kernel_hy4_norm_hc_post_mix_rows_t
    kernel_hy4_norm_hc_post_mix_rows_impl<false>;

typedef decltype(kernel_hy4_norm_hc_post_mix_rows_impl<true>) kernel_hy4_norm_hc_post_add_mix_rows_t;

template [[host_name("kernel_hy4_norm_hc_post_add_mix_rows")]] kernel kernel_hy4_norm_hc_post_add_mix_rows_t
    kernel_hy4_norm_hc_post_mix_rows_impl<true>;

// layer: own: HY4-Flash's attention carries a sink, a window and selected keys
struct ds4_metal_args_hy4_attn {
    uint32_t n_head;
    uint32_t n_head_run;
    uint32_t head0;
    uint32_t n_latent;
    uint32_t n_rot;
    uint32_t ring;
    uint32_t pos0;
    uint32_t rows;
    uint32_t window;
    uint32_t top_k;
    uint32_t sparse;
    uint32_t q_head;
    float scale;
};

enum : uint32_t {
    HY4_ATTN_THREADS = 256u,
    HY4_ATTN_SIMDS = HY4_ATTN_THREADS / 32u,
    HY4_ATTN_BLOCK = 64u,
    HY4_ATTN_TILE = 8u,
    HY4_ATTN_VCHUNK = 32u,
    HY4_ATTN_LAT = 512u,
    HY4_ATTN_ROT = 64u,
    HY4_ATTN_DEAD = 0xffffffffu,
};

static inline uint32_t hy4_attn_slot(constant ds4_metal_args_hy4_attn &args, device const uint *selected,
                                     uint32_t row, uint32_t p, uint32_t lo, uint32_t i) {
    const uint32_t t = args.sparse ? selected[(uint64_t)row * args.top_k + i] : lo + i;
    return t > p ? HY4_ATTN_DEAD : t % args.ring;
}

struct hy4_attn_mix {
    float m, keep, take;
};

static inline hy4_attn_mix hy4_attn_mix_of(float m, float block_max) {
#pragma clang fp reassociate(off) contract(off)
    const float mn = max(m, block_max);
    return { mn, precise::exp(m - mn), precise::exp(block_max - mn) };
}

static inline float hy4_attn_mixed(float x, float block_x, hy4_attn_mix f) {
#pragma clang fp reassociate(off) contract(off)
    return fma(x, f.keep, block_x * f.take);
}

static inline float hy4_attn_close(float m, float s, float sink) {
#pragma clang fp reassociate(off) contract(off)
    const float mf = max(m, sink);
    const float keep = precise::exp(m - mf);
    return precise::divide(keep, fma(s, keep, precise::exp(sink - mf)));
}

template <typename KT>
static inline float4 hy4_attn_key4(device const KT *ring_latent, device const KT *ring_rot, uint32_t slot,
                                   uint32_t dim, uint32_t L, uint32_t R, uint32_t KW) {
    if (slot == HY4_ATTN_DEAD || dim >= KW) return float4(0.0f);
    return dim < L ? float4(*(device const vec<KT, 4> *)(ring_latent + (uint64_t)slot * L + dim))
                   : float4(*(device const vec<KT, 4> *)(ring_rot + (uint64_t)slot * R + dim - L));
}

// layer: faster than core: HY4-Flash's keys are 512 latent plus 64 rotary floats over 512 latent values with a sink; the core's attention reads half keys equal to its values
template <uint32_t G, uint32_t C, typename KT>
kernel void kernel_hy4_attention_impl(
        constant ds4_metal_args_hy4_attn &args,
        device const float *q_abs,
        device const float *q,
        device const KT *ring_latent,
        device const KT *ring_rot,
        device const float *sinks,
        device const uint *selected,
        device float *heads,
        coherent(device) device float *part,
        device atomic_uint *ctl,
        uint3 tg [[threadgroup_position_in_grid]],
        uint3 ntg [[threadgroups_per_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    constexpr uint32_t T = HY4_ATTN_TILE, CV = HY4_ATTN_VCHUNK, B = HY4_ATTN_BLOCK, H = HY4_ATTN_SIMDS;
    constexpr uint32_t NB = G / H, KWMAX = HY4_ATTN_LAT + HY4_ATTN_ROT, DS = HY4_ATTN_LAT / H;
    constexpr uint32_t QK = T * C / 128u, QV = T * CV / 128u, C4 = C / 4u, CV4 = CV / 4u;
    threadgroup float qs[G == H ? H * KWMAX : 1u];
    threadgroup float4 stage[H][T * C / 4u];
    threadgroup float sc[G * B];
    threadgroup uint32_t slots[B];
    threadgroup float mix[G][2];
    threadgroup uint32_t merge;
    const uint32_t split = tg.x, row = tg.z, n_split = ntg.x, group0 = tg.y * G;
    const uint32_t p = args.pos0 + row;
    const uint32_t L = args.n_latent, R = args.n_rot, KW = L + R;
    const uint32_t lo = p + 1u > args.window ? p + 1u - args.window : 0u;
    const uint32_t n_list = args.sparse ? args.top_k : args.window;
    const uint32_t n_block = (n_list + B - 1u) / B;
    const uint32_t span = (n_block + n_split - 1u) / n_split * B;
    const uint32_t first = min(split * span, n_list);
    const uint32_t last = min(first + span, n_list);
    const uint64_t at0 = (uint64_t)row * args.n_head + args.head0 + group0;
    const uint32_t QH = args.q_head;
    device const float *qa = q_abs + at0 * L;
    device const float *qr = q + at0 * QH + (QH - R);
    if (G == H) {
        for (uint32_t x = tid; x < H * KW; x += HY4_ATTN_THREADS) {
            const uint32_t h = x / KW, i = x - h * KW, local = group0 + h;
            qs[h * KWMAX + i] = local >= args.n_head_run ? 0.0f : i < L ? qa[(uint64_t)h * L + i]
                                                                         : qr[(uint64_t)h * QH + i - L];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float4 *st4 = stage[sg];
    threadgroup float *st = (threadgroup float *)st4;
    float m[NB], s[NB];
    for (uint32_t nb = 0; nb < NB; nb++) {
        m[nb] = -FLT_MAX;
        s[nb] = 0.0f;
    }
    float acc[(DS / CV) * G];
    for (uint32_t k = 0; k < (DS / CV) * G; k++) acc[k] = 0.0f;
    for (uint32_t base = first; base < last; base += B) {
        const uint32_t count = min(B, last - base);
        if (tid < B) slots[tid] = tid < count ? hy4_attn_slot(args, selected, row, p, lo, base + tid) : HY4_ATTN_DEAD;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd_any(slots[lane] != HY4_ATTN_DEAD || slots[lane + 32u] != HY4_ATTN_DEAD)) {
            for (uint32_t nb = 0; nb < NB; nb++) {
                const hy4_attn_mix f = hy4_attn_mix_of(m[nb], -FLT_MAX);
                s[nb] = hy4_attn_mixed(s[nb], 0.0f, f);
                m[nb] = f.m;
                if (lane == 0) {
                    mix[nb * H + sg][0] = f.keep;
                    mix[nb * H + sg][1] = f.take;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t hf = 0; hf < DS / CV; hf++)
                for (uint32_t h = 0; h < G; h++) {
                    const hy4_attn_mix f = { 0.0f, mix[h][0], mix[h][1] };
                    acc[hf * G + h] = hy4_attn_mixed(acc[hf * G + h], 0.0f, f);
                }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        {
            simdgroup_float8x8 score[NB];
            for (uint32_t nb = 0; nb < NB; nb++) score[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            float4 next[QK];
            for (uint32_t q = 0; q < QK; q++) {
                const uint32_t idx = lane + 32u * q, kk = idx / C4;
                next[q] = hy4_attn_key4(ring_latent, ring_rot, slots[sg * T + kk], (idx - kk * C4) * 4u, L, R, KW);
            }
            for (uint32_t c = 0; c < KW; c += C) {
                for (uint32_t q = 0; q < QK; q++) st4[lane + 32u * q] = next[q];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (c + C < KW) {
                    for (uint32_t q = 0; q < QK; q++) {
                        const uint32_t idx = lane + 32u * q, kk = idx / C4;
                        next[q] = hy4_attn_key4(ring_latent, ring_rot, slots[sg * T + kk],
                                                c + C + (idx - kk * C4) * 4u, L, R, KW);
                    }
                }
                const uint32_t cw = min(C, KW - c);
                for (uint32_t k8 = 0; k8 < cw; k8 += 8u) {
                    simdgroup_float8x8 mk;
                    simdgroup_load(mk, st + k8, C, ulong2(0, 0), true);
                    for (uint32_t nb = 0; nb < NB; nb++) {
                        simdgroup_float8x8 mq;
                        const uint32_t d = c + k8;
                        if (G == H) simdgroup_load(mq, qs + d, KWMAX);
                        else if (d < L) simdgroup_load(mq, qa + (uint64_t)nb * H * L + d, L);
                        else simdgroup_load(mq, qr + (uint64_t)nb * H * QH + d - L, QH);
                        simdgroup_multiply_accumulate(score[nb], mq, mk, score[nb]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint32_t nb = 0; nb < NB; nb++) simdgroup_store(score[nb], sc + nb * H * B + sg * T, B);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t nb = 0; nb < NB; nb++)
                for (uint32_t q = 0; q < T * T / 32u; q++) {
                    const uint32_t idx = lane + 32u * q, h = idx / T, j = sg * T + idx - h * T;
                    threadgroup float *e = sc + (nb * H + h) * B + j;
                    *e = slots[j] != HY4_ATTN_DEAD ? *e * args.scale : -FLT_MAX;
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t nb = 0; nb < NB; nb++) {
            threadgroup float *sh = sc + (nb * H + sg) * B;
            float block_max = -FLT_MAX;
            for (uint32_t c = 0; c < B / 32u; c++) {
                const uint32_t j = c * 32u + lane;
                block_max = max(block_max, simd_max(slots[j] != HY4_ATTN_DEAD ? sh[j] : -FLT_MAX));
            }
            float block_sum = 0.0f;
            for (uint32_t c = 0; c < B / 32u; c++) {
                const uint32_t j = c * 32u + lane;
                const float e = slots[j] != HY4_ATTN_DEAD ? exp(sh[j] - block_max) : 0.0f;
                sh[j] = e;
                block_sum += simd_sum(e);
            }
            const hy4_attn_mix f = hy4_attn_mix_of(m[nb], block_max);
            s[nb] = hy4_attn_mixed(s[nb], block_sum, f);
            m[nb] = f.m;
            if (lane == 0) {
                mix[nb * H + sg][0] = f.keep;
                mix[nb * H + sg][1] = f.take;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t hf = 0; hf < DS / CV; hf++) {
            simdgroup_float8x8 vals[NB][CV / 8u];
            for (uint32_t nb = 0; nb < NB; nb++)
                for (uint32_t i = 0; i < CV / 8u; i++) vals[nb][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const KT *vsrc = ring_latent + sg * DS + hf * CV;
            float4 next[QV];
            for (uint32_t q = 0; q < QV; q++) {
                const uint32_t idx = lane + 32u * q, kk = idx / CV4, slot = slots[kk];
                next[q] = slot == HY4_ATTN_DEAD ? float4(0.0f)
                          : float4(*(device const vec<KT, 4> *)(vsrc + (uint64_t)slot * L + (idx - kk * CV4) * 4u));
            }
            for (uint32_t kt = 0; kt < B / T; kt++) {
                for (uint32_t q = 0; q < QV; q++) st4[lane + 32u * q] = next[q];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (kt + 1u < B / T) {
                    for (uint32_t q = 0; q < QV; q++) {
                        const uint32_t idx = lane + 32u * q, kk = idx / CV4, slot = slots[(kt + 1u) * T + kk];
                        next[q] = slot == HY4_ATTN_DEAD ? float4(0.0f)
                                  : float4(*(device const vec<KT, 4> *)(vsrc + (uint64_t)slot * L + (idx - kk * CV4) * 4u));
                    }
                }
                simdgroup_float8x8 mp[NB];
                for (uint32_t nb = 0; nb < NB; nb++) simdgroup_load(mp[nb], sc + nb * H * B + kt * T, B);
                for (uint32_t i = 0; i < CV / 8u; i++) {
                    simdgroup_float8x8 mv;
                    simdgroup_load(mv, st + i * 8u, CV);
                    for (uint32_t nb = 0; nb < NB; nb++)
                        simdgroup_multiply_accumulate(vals[nb][i], mp[nb], mv, vals[nb][i]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint32_t nb = 0; nb < NB; nb++) {
                for (uint32_t i = 0; i < CV / 8u; i++) simdgroup_store(vals[nb][i], st + i * 8u, CV);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t h = 0; h < H; h++) {
                    const uint32_t hh = nb * H + h;
                    const hy4_attn_mix f = { 0.0f, mix[hh][0], mix[hh][1] };
                    acc[hf * G + hh] = hy4_attn_mixed(acc[hf * G + hh], st[h * CV + lane], f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0)
        for (uint32_t nb = 0; nb < NB; nb++) {
            mix[nb * H + sg][0] = m[nb];
            mix[nb * H + sg][1] = s[nb];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t h = 0; h < G; h++) {
        const uint32_t local = group0 + h;
        if (local >= args.n_head_run) continue;
        const uint32_t head = args.head0 + local;
        if (n_split == 1u) {
            const float f = hy4_attn_close(mix[h][0], mix[h][1], sinks[head]);
            device float *out = heads + ((uint64_t)row * args.n_head + head) * L + sg * DS;
            for (uint32_t hf = 0; hf < DS / CV; hf++) out[hf * CV + lane] = acc[hf * G + h] * f;
            continue;
        }
        coherent(device) device float *pp = part + (((uint64_t)row * args.n_head_run + local) * n_split + split) * (L + 2u);
        if (sg == 0 && lane == 0) {
            pp[0] = mix[h][0];
            pp[1] = mix[h][1];
        }
        for (uint32_t hf = 0; hf < DS / CV; hf++) pp[2u + sg * DS + hf * CV + lane] = acc[hf * G + h];
    }
    if (n_split == 1u) return;
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    if (tid == 0) {
        device atomic_uint *count = ctl + (uint64_t)row * ntg.y + tg.y;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        merge = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed) + 1u == n_split ? 1u : 0u;
        if (merge) atomic_store_explicit(count, 0u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    if (!merge) return;
    constexpr uint32_t LN = HY4_ATTN_LAT / 32u;
    for (uint32_t h = sg; h < G; h += H) {
        const uint32_t local = group0 + h;
        if (local >= args.n_head_run) continue;
        const uint32_t head = args.head0 + local;
        coherent(device) device const float *pp = part + ((uint64_t)row * args.n_head_run + local) * n_split * (L + 2u);
        float mm = -FLT_MAX, ss = 0.0f;
        float a[LN];
        for (uint32_t k = 0; k < LN; k++) a[k] = 0.0f;
        for (uint32_t c = 0; c < n_split; c++) {
            coherent(device) device const float *pc = pp + (uint64_t)c * (L + 2u);
            const hy4_attn_mix f = hy4_attn_mix_of(mm, pc[0]);
            ss = hy4_attn_mixed(ss, pc[1], f);
            mm = f.m;
            for (uint32_t k = 0; k < LN; k++) a[k] = hy4_attn_mixed(a[k], pc[2u + lane + 32u * k], f);
        }
        const float f = hy4_attn_close(mm, ss, sinks[head]);
        device float *out = heads + ((uint64_t)row * args.n_head + head) * L;
        for (uint32_t k = 0; k < LN; k++) out[lane + 32u * k] = a[k] * f;
    }
}

typedef decltype(kernel_hy4_attention_impl<8u, 32u, float>) kernel_hy4_attention_t;

template [[host_name("kernel_hy4_attention")]] kernel kernel_hy4_attention_t kernel_hy4_attention_impl<8u, 32u, float>;

template [[host_name("kernel_hy4_attention16")]] kernel kernel_hy4_attention_t kernel_hy4_attention_impl<16u, 64u, float>;

typedef decltype(kernel_hy4_attention_impl<8u, 32u, half>) kernel_hy4_attention_h_t;

template [[host_name("kernel_hy4_attention_h")]] kernel kernel_hy4_attention_h_t kernel_hy4_attention_impl<8u, 32u, half>;

template [[host_name("kernel_hy4_attention16_h")]] kernel kernel_hy4_attention_h_t kernel_hy4_attention_impl<16u, 64u, half>;

#ifdef DS4_METAL_HAS_TENSOR
static inline half4 hy4_nax_key4(device const half *ring_latent, device const half *ring_rot, int slot, uint32_t dim,
                                 uint32_t L, uint32_t R) {
    if (slot < 0) return half4(0.0h);
    return dim < L ? *(device const half4 *)(ring_latent + (uint64_t)slot * L + dim)
                   : *(device const half4 *)(ring_rot + (uint64_t)slot * R + dim - L);
}

static inline float4 hy4_nax_query4(device const float *qa, device const float *qr, bool live, uint32_t dim,
                                    uint32_t L, float scale) {
    if (!live) return float4(0.0f);
    return (dim < L ? *(device const float4 *)(qa + dim) : *(device const float4 *)(qr + dim - L)) * scale;
}

// layer: faster than core: HY4-Flash's keys are 512 latent plus 64 rotary halves; fast FP16 NAX caches scaled half queries in threadgroup memory across all key tiles
kernel void kernel_hy4_attention_nax_f16(
        constant ds4_metal_args_hy4_attn &args,
        device const float *q_abs,
        device const float *q,
        device const half *ring_latent,
        device const half *ring_rot,
        device const float *sinks,
        device const uint *selected,
        device float *heads,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint32_t G = 16u, KT = 128u, KW_MAX = 576u;
    threadgroup half Qh[G * KW_MAX];
    threadgroup half Ph[G * KT];
    threadgroup int kpos[2][KT];
    threadgroup float Mx[4][G];
    threadgroup float Sm[4][G];
    threadgroup uint Open[2][4];
    const uint32_t row = tg.z, group0 = tg.y * G;
    const uint32_t p = args.pos0 + row;
    const uint32_t L = args.n_latent, R = args.n_rot, KW = L + R, QH = args.q_head;
    const uint32_t lo = p + 1u > args.window ? p + 1u - args.window : 0u;
    const uint32_t n_list = args.sparse ? args.top_k : args.window;
    const uint32_t n_tiles = (n_list + KT - 1u) / KT;
    const short2 fc = ds4_core_frag_coord(lane);
    const uint32_t r0 = (uint32_t)fc.y, r1 = r0 + 8u, fn = (uint32_t)fc.x;
    const uint32_t kq = (uint32_t)sg * 32u, dim4 = (uint32_t)sg * 32u;
    const uint32_t local_a = group0 + r0, local_b = group0 + r1;
    const bool live_a = local_a < args.n_head_run, live_b = local_b < args.n_head_run;

    const uint32_t kw4 = KW / 4u;
    for (uint32_t idx = (uint32_t)tid; idx < G * kw4; idx += 128u) {
        const uint32_t gh = idx / kw4;
        const uint32_t d = (idx - gh * kw4) * 4u;
        const uint32_t lh = group0 + gh;
        half4 hv = half4(0.0h);
        if (lh < args.n_head_run) {
            const uint64_t at = (uint64_t)row * args.n_head + args.head0 + lh;
            const float4 qv = d < L
                ? *(device const float4 *)(q_abs + at * L + d)
                : *(device const float4 *)(q + at * QH + (QH - R) + (d - L));
            hv = half4(qv * args.scale);
        }
        *(threadgroup half4 *)(Qh + gh * KW_MAX + d) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    vec<float, 8> O[4][2];
    FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short b = 0; b < 2; b++) O[a][b] = 0.0f;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        const uint32_t buf = tile & 1u, i = tile * KT + tid;
        int slot = -1;
        if (i < n_list) {
            const uint32_t t = args.sparse ? selected[(uint64_t)row * args.top_k + i] : lo + i;
            slot = t > p ? -1 : (int)(t % args.ring);
        }
        kpos[buf][tid] = slot;
        const bool any = simd_any(slot >= 0);
        if (lane == 0) Open[buf][sg] = any ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool open = (Open[buf][0] | Open[buf][1] | Open[buf][2] | Open[buf][3]) != 0u;

        if (open) {
            const int ka = kpos[buf][kq + r0], kb = kpos[buf][kq + r1];
            const int kc = kpos[buf][kq + 16u + r0], kd = kpos[buf][kq + 16u + r1];
            const bool va_k = ka >= 0, vb_k = kb >= 0, vc_k = kc >= 0, vd_k = kd >= 0;
            device const half *kla = ring_latent + (uint64_t)(va_k ? ka : 0) * L;
            device const half *klb = ring_latent + (uint64_t)(vb_k ? kb : 0) * L;
            device const half *klc = ring_latent + (uint64_t)(vc_k ? kc : 0) * L;
            device const half *kld = ring_latent + (uint64_t)(vd_k ? kd : 0) * L;
            device const half *kra = ring_rot + (uint64_t)(va_k ? ka : 0) * R;
            device const half *krb = ring_rot + (uint64_t)(vb_k ? kb : 0) * R;
            device const half *krc = ring_rot + (uint64_t)(vc_k ? kc : 0) * R;
            device const half *krd = ring_rot + (uint64_t)(vd_k ? kd : 0) * R;
            vec<float, 8> S0 = 0.0f, S1 = 0.0f;
            for (uint32_t k0 = 0; k0 < L; k0 += 16u) {
                const uint32_t d = k0 + fn;
                const half4 ha = *(threadgroup const half4 *)(Qh + r0 * KW_MAX + d);
                const half4 hb = *(threadgroup const half4 *)(Qh + r1 * KW_MAX + d);
                const half4 xa = va_k ? *(device const half4 *)(kla + d) : half4(0.0h);
                const half4 xb = vb_k ? *(device const half4 *)(klb + d) : half4(0.0h);
                const half4 xc = vc_k ? *(device const half4 *)(klc + d) : half4(0.0h);
                const half4 xd = vd_k ? *(device const half4 *)(kld + d) : half4(0.0h);
                vec<half, 8> ahi, b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    ahi[j] = ha[j]; ahi[4 + j] = hb[j];
                    b0[j] = xa[j]; b0[4 + j] = xb[j];
                    b1[j] = xc[j]; b1[4 + j] = xd[j];
                }
                ds4_core_frag_mma_t<true>(S0, S1, ahi, b0, b1);
            }
            for (uint32_t k0 = 0; k0 < R; k0 += 16u) {
                const uint32_t d = k0 + fn;
                const half4 ha = *(threadgroup const half4 *)(Qh + r0 * KW_MAX + L + d);
                const half4 hb = *(threadgroup const half4 *)(Qh + r1 * KW_MAX + L + d);
                const half4 xa = va_k ? *(device const half4 *)(kra + d) : half4(0.0h);
                const half4 xb = vb_k ? *(device const half4 *)(krb + d) : half4(0.0h);
                const half4 xc = vc_k ? *(device const half4 *)(krc + d) : half4(0.0h);
                const half4 xd = vd_k ? *(device const half4 *)(krd + d) : half4(0.0h);
                vec<half, 8> ahi, b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    ahi[j] = ha[j]; ahi[4 + j] = hb[j];
                    b0[j] = xa[j]; b0[4 + j] = xb[j];
                    b1[j] = xc[j]; b1[4 + j] = xd[j];
                }
                ds4_core_frag_mma_t<true>(S0, S1, ahi, b0, b1);
            }
            float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const bool live0 = kpos[buf][kq + fn + j] >= 0;
                const bool live1 = kpos[buf][kq + 16u + fn + j] >= 0;
                S0[j] = live0 ? S0[j] : -FLT_MAX;
                S0[4 + j] = live0 ? S0[4 + j] : -FLT_MAX;
                S1[j] = live1 ? S1[j] : -FLT_MAX;
                S1[4 + j] = live1 ? S1[4 + j] : -FLT_MAX;
                mx0 = max(mx0, max(S0[j], S1[j]));
                mx1 = max(mx1, max(S0[4 + j], S1[4 + j]));
            }
            mx0 = max(mx0, simd_shuffle_xor(mx0, 1)); mx0 = max(mx0, simd_shuffle_xor(mx0, 8));
            mx1 = max(mx1, simd_shuffle_xor(mx1, 1)); mx1 = max(mx1, simd_shuffle_xor(mx1, 8));
            if ((lane & 9) == 0) { Mx[sg][r0] = mx0; Mx[sg][r1] = mx1; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float t0 = max(max(Mx[0][r0], Mx[1][r0]), max(Mx[2][r0], Mx[3][r0]));
            const float t1 = max(max(Mx[0][r1], Mx[1][r1]), max(Mx[2][r1], Mx[3][r1]));
            const float n0 = max(m0, t0), n1 = max(m1, t1);
            const float a0 = (m0 > -FLT_MAX && n0 > -FLT_MAX) ? exp2((m0 - n0) * 1.4426950408889634f) : 0.0f;
            const float a1 = (m1 > -FLT_MAX && n1 > -FLT_MAX) ? exp2((m1 - n1) * 1.4426950408889634f) : 0.0f;
            float s0 = 0.0f, s1 = 0.0f;
            FOR_UNROLL (short f = 0; f < 2; f++) {
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    const float x0 = f ? S1[j] : S0[j];
                    const float x1 = f ? S1[4 + j] : S0[4 + j];
                    const float p0 = x0 > -FLT_MAX ? exp2((x0 - n0) * 1.4426950408889634f) : 0.0f;
                    const float p1 = x1 > -FLT_MAX ? exp2((x1 - n1) * 1.4426950408889634f) : 0.0f;
                    const half h0 = (half)p0, h1 = (half)p1;
                    const uint32_t at = kq + 16u * (uint32_t)f + fn + (uint32_t)j;
                    Ph[r0 * KT + at] = h0;
                    Ph[r1 * KT + at] = h1;
                    s0 += (float)h0;
                    s1 += (float)h1;
                }
            }
            s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 8);
            s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 8);
            if ((lane & 9) == 0) { Sm[sg][r0] = s0; Sm[sg][r1] = s1; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float u0 = (Sm[0][r0] + Sm[1][r0]) + (Sm[2][r0] + Sm[3][r0]);
            const float u1 = (Sm[0][r1] + Sm[1][r1]) + (Sm[2][r1] + Sm[3][r1]);
            l0 = l0 * a0 + u0; l1 = l1 * a1 + u1;
            m0 = n0; m1 = n1;
            FOR_UNROLL (short nc = 0; nc < 4; nc++) FOR_UNROLL (short b = 0; b < 2; b++) {
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    O[nc][b][j] *= a0;
                    O[nc][b][4 + j] *= a1;
                }
            }
            const uint32_t dbase = dim4 * 4u + fn;
            for (uint32_t kk = 0; kk < KT; kk += 16u) {
                const half4 pha = *(threadgroup const half4 *)(Ph + r0 * KT + kk + fn);
                const half4 phb = *(threadgroup const half4 *)(Ph + r1 * KT + kk + fn);
                vec<half, 8> ahi;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    ahi[j] = pha[j]; ahi[4 + j] = phb[j];
                }
                const int va = kpos[buf][kk + r0], vb = kpos[buf][kk + r1];
                const bool lva = va >= 0, lvb = vb >= 0;
                device const half *vpa = ring_latent + (uint64_t)(lva ? va : 0) * L + dbase;
                device const half *vpb = ring_latent + (uint64_t)(lvb ? vb : 0) * L + dbase;
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    const uint32_t off = 32u * (uint32_t)c;
                    const half4 v0 = lva ? *(device const half4 *)(vpa + off) : half4(0.0h);
                    const half4 v1 = lvb ? *(device const half4 *)(vpb + off) : half4(0.0h);
                    const half4 v2 = lva ? *(device const half4 *)(vpa + off + 16u) : half4(0.0h);
                    const half4 v3 = lvb ? *(device const half4 *)(vpb + off + 16u) : half4(0.0h);
                    vec<half, 8> b0, b1;
                    FOR_UNROLL (short j = 0; j < 4; j++) {
                        b0[j] = v0[j]; b0[4 + j] = v1[j];
                        b1[j] = v2[j]; b1[4 + j] = v3[j];
                    }
                    ds4_core_frag_mma_t<false>(O[c][0], O[c][1], ahi, b0, b1);
                }
            }
        }
    }
    const float ia = hy4_attn_close(m0, l0, sinks[args.head0 + (live_a ? local_a : 0u)]);
    const float ib = hy4_attn_close(m1, l1, sinks[args.head0 + (live_b ? local_b : 0u)]);
    FOR_UNROLL (short nc = 0; nc < 4; nc++) FOR_UNROLL (short f = 0; f < 2; f++) {
        const uint32_t d = (dim4 + 8u * (uint32_t)nc) * 4u + 16u * (uint32_t)f + fn;
        if (live_a)
            *(device float4 *)(heads + ((uint64_t)row * args.n_head + args.head0 + local_a) * L + d) =
                float4(O[nc][f][0] * ia, O[nc][f][1] * ia, O[nc][f][2] * ia, O[nc][f][3] * ia);
        if (live_b)
            *(device float4 *)(heads + ((uint64_t)row * args.n_head + args.head0 + local_b) * L + d) =
                float4(O[nc][f][4] * ib, O[nc][f][5] * ib, O[nc][f][6] * ib, O[nc][f][7] * ib);
    }
}

// layer: faster than core: HY4-Flash's keys are 512 latent plus 64 rotary halves and its query keeps a low half; the core's tensor-unit attention reads 512-wide keys against a half query
kernel void kernel_hy4_attention_nax(
        constant ds4_metal_args_hy4_attn &args,
        device const float *q_abs,
        device const float *q,
        device const half *ring_latent,
        device const half *ring_rot,
        device const float *sinks,
        device const uint *selected,
        device float *heads,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    constexpr uint32_t G = 16u, KT = 128u;
    threadgroup half Ph[G * KT];
    threadgroup half Pl[G * KT];
    threadgroup int kpos[2][KT];
    threadgroup float Mx[4][G];
    threadgroup float Sm[4][G];
    threadgroup uint Open[2][4];
    const uint32_t row = tg.z, group0 = tg.y * G;
    const uint32_t p = args.pos0 + row;
    const uint32_t L = args.n_latent, R = args.n_rot, KW = L + R, QH = args.q_head;
    const uint32_t lo = p + 1u > args.window ? p + 1u - args.window : 0u;
    const uint32_t n_list = args.sparse ? args.top_k : args.window;
    const uint32_t n_tiles = (n_list + KT - 1u) / KT;
    const short2 fc = ds4_core_frag_coord(lane);
    const uint32_t r0 = (uint32_t)fc.y, r1 = r0 + 8u, fn = (uint32_t)fc.x;
    const uint32_t kq = (uint32_t)sg * 32u, dim4 = (uint32_t)sg * 32u;
    const uint32_t local_a = group0 + r0, local_b = group0 + r1;
    const bool live_a = local_a < args.n_head_run, live_b = local_b < args.n_head_run;
    const uint64_t at_a = (uint64_t)row * args.n_head + args.head0 + (live_a ? local_a : 0u);
    const uint64_t at_b = (uint64_t)row * args.n_head + args.head0 + (live_b ? local_b : 0u);
    device const float *qa_a = q_abs + at_a * L, *qr_a = q + at_a * QH + (QH - R);
    device const float *qa_b = q_abs + at_b * L, *qr_b = q + at_b * QH + (QH - R);

    vec<float, 8> O[4][2];
    FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short b = 0; b < 2; b++) O[a][b] = 0.0f;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        const uint32_t buf = tile & 1u, i = tile * KT + tid;
        int slot = -1;
        if (i < n_list) {
            const uint32_t t = args.sparse ? selected[(uint64_t)row * args.top_k + i] : lo + i;
            slot = t > p ? -1 : (int)(t % args.ring);
        }
        kpos[buf][tid] = slot;
        const bool any = simd_any(slot >= 0);
        if (lane == 0) Open[buf][sg] = any ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool open = (Open[buf][0] | Open[buf][1] | Open[buf][2] | Open[buf][3]) != 0u;

        float t0 = -FLT_MAX, t1 = -FLT_MAX, u0 = 0.0f, u1 = 0.0f;
        if (open) {
            const int ka = kpos[buf][kq + r0], kb = kpos[buf][kq + r1];
            const int kc = kpos[buf][kq + 16u + r0], kd = kpos[buf][kq + 16u + r1];
            const bool va_k = ka >= 0, vb_k = kb >= 0, vc_k = kc >= 0, vd_k = kd >= 0;
            device const half *kla = ring_latent + (uint64_t)(va_k ? ka : 0) * L;
            device const half *klb = ring_latent + (uint64_t)(vb_k ? kb : 0) * L;
            device const half *klc = ring_latent + (uint64_t)(vc_k ? kc : 0) * L;
            device const half *kld = ring_latent + (uint64_t)(vd_k ? kd : 0) * L;
            device const half *kra = ring_rot + (uint64_t)(va_k ? ka : 0) * R;
            device const half *krb = ring_rot + (uint64_t)(vb_k ? kb : 0) * R;
            device const half *krc = ring_rot + (uint64_t)(vc_k ? kc : 0) * R;
            device const half *krd = ring_rot + (uint64_t)(vd_k ? kd : 0) * R;
            vec<float, 8> S0 = 0.0f, S1 = 0.0f;
            for (uint32_t k0 = 0; k0 < L; k0 += 16u) {
                const uint32_t d = k0 + fn;
                const float4 qa = live_a ? *(device const float4 *)(qa_a + d) * args.scale : float4(0.0f);
                const float4 qb = live_b ? *(device const float4 *)(qa_b + d) * args.scale : float4(0.0f);
                const half4 xa = va_k ? *(device const half4 *)(kla + d) : half4(0.0h);
                const half4 xb = vb_k ? *(device const half4 *)(klb + d) : half4(0.0h);
                const half4 xc = vc_k ? *(device const half4 *)(klc + d) : half4(0.0h);
                const half4 xd = vd_k ? *(device const half4 *)(kld + d) : half4(0.0h);
                const half4 ha = half4(qa), hb = half4(qb);
                const half4 ea = half4(qa - float4(ha)), eb = half4(qb - float4(hb));
                vec<half, 8> ahi, alo, b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    ahi[j] = ha[j]; ahi[4 + j] = hb[j];
                    alo[j] = ea[j]; alo[4 + j] = eb[j];
                    b0[j] = xa[j]; b0[4 + j] = xb[j];
                    b1[j] = xc[j]; b1[4 + j] = xd[j];
                }
                ds4_core_frag_mma_t<true>(S0, S1, ahi, b0, b1);
                ds4_core_frag_mma_t<true>(S0, S1, alo, b0, b1);
            }
            for (uint32_t k0 = 0; k0 < R; k0 += 16u) {
                const uint32_t d = k0 + fn;
                const float4 qa = live_a ? *(device const float4 *)(qr_a + d) * args.scale : float4(0.0f);
                const float4 qb = live_b ? *(device const float4 *)(qr_b + d) * args.scale : float4(0.0f);
                const half4 xa = va_k ? *(device const half4 *)(kra + d) : half4(0.0h);
                const half4 xb = vb_k ? *(device const half4 *)(krb + d) : half4(0.0h);
                const half4 xc = vc_k ? *(device const half4 *)(krc + d) : half4(0.0h);
                const half4 xd = vd_k ? *(device const half4 *)(krd + d) : half4(0.0h);
                const half4 ha = half4(qa), hb = half4(qb);
                const half4 ea = half4(qa - float4(ha)), eb = half4(qb - float4(hb));
                vec<half, 8> ahi, alo, b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    ahi[j] = ha[j]; ahi[4 + j] = hb[j];
                    alo[j] = ea[j]; alo[4 + j] = eb[j];
                    b0[j] = xa[j]; b0[4 + j] = xb[j];
                    b1[j] = xc[j]; b1[4 + j] = xd[j];
                }
                ds4_core_frag_mma_t<true>(S0, S1, ahi, b0, b1);
                ds4_core_frag_mma_t<true>(S0, S1, alo, b0, b1);
            }
            float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const bool live0 = kpos[buf][kq + fn + j] >= 0;
                const bool live1 = kpos[buf][kq + 16u + fn + j] >= 0;
                S0[j] = live0 ? S0[j] : -FLT_MAX;
                S0[4 + j] = live0 ? S0[4 + j] : -FLT_MAX;
                S1[j] = live1 ? S1[j] : -FLT_MAX;
                S1[4 + j] = live1 ? S1[4 + j] : -FLT_MAX;
                mx0 = max(mx0, max(S0[j], S1[j]));
                mx1 = max(mx1, max(S0[4 + j], S1[4 + j]));
            }
            mx0 = max(mx0, simd_shuffle_xor(mx0, 1)); mx0 = max(mx0, simd_shuffle_xor(mx0, 8));
            mx1 = max(mx1, simd_shuffle_xor(mx1, 1)); mx1 = max(mx1, simd_shuffle_xor(mx1, 8));
            if ((lane & 9) == 0) { Mx[sg][r0] = mx0; Mx[sg][r1] = mx1; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            t0 = max(max(Mx[0][r0], Mx[1][r0]), max(Mx[2][r0], Mx[3][r0]));
            t1 = max(max(Mx[0][r1], Mx[1][r1]), max(Mx[2][r1], Mx[3][r1]));
            const float n0 = max(m0, t0), n1 = max(m1, t1);
            const float a0 = (m0 > -FLT_MAX && n0 > -FLT_MAX) ? exp2((m0 - n0) * 1.4426950408889634f) : 0.0f;
            const float a1 = (m1 > -FLT_MAX && n1 > -FLT_MAX) ? exp2((m1 - n1) * 1.4426950408889634f) : 0.0f;
            float s0 = 0.0f, s1 = 0.0f;
            FOR_UNROLL (short f = 0; f < 2; f++) {
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    const float x0 = f ? S1[j] : S0[j];
                    const float x1 = f ? S1[4 + j] : S0[4 + j];
                    const float p0 = x0 > -FLT_MAX ? exp2((x0 - n0) * 1.4426950408889634f) : 0.0f;
                    const float p1 = x1 > -FLT_MAX ? exp2((x1 - n1) * 1.4426950408889634f) : 0.0f;
                    const half h0 = (half)p0, h1 = (half)p1;
                    const half e0 = (half)(p0 - (float)h0), e1 = (half)(p1 - (float)h1);
                    const uint32_t at = kq + 16u * (uint32_t)f + fn + (uint32_t)j;
                    Ph[r0 * KT + at] = h0; Pl[r0 * KT + at] = e0;
                    Ph[r1 * KT + at] = h1; Pl[r1 * KT + at] = e1;
                    s0 += (float)h0 + (float)e0;
                    s1 += (float)h1 + (float)e1;
                }
            }
            s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 8);
            s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 8);
            if ((lane & 9) == 0) { Sm[sg][r0] = s0; Sm[sg][r1] = s1; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            u0 = (Sm[0][r0] + Sm[1][r0]) + (Sm[2][r0] + Sm[3][r0]);
            u1 = (Sm[0][r1] + Sm[1][r1]) + (Sm[2][r1] + Sm[3][r1]);
            l0 = l0 * a0 + u0; l1 = l1 * a1 + u1;
            m0 = n0; m1 = n1;
            FOR_UNROLL (short nc = 0; nc < 4; nc++) FOR_UNROLL (short b = 0; b < 2; b++) {
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    O[nc][b][j] *= a0;
                    O[nc][b][4 + j] *= a1;
                }
            }
            const uint32_t dbase = dim4 * 4u + fn;
            for (uint32_t kk = 0; kk < KT; kk += 16u) {
                const half4 pha = *(threadgroup const half4 *)(Ph + r0 * KT + kk + fn);
                const half4 phb = *(threadgroup const half4 *)(Ph + r1 * KT + kk + fn);
                const half4 pla = *(threadgroup const half4 *)(Pl + r0 * KT + kk + fn);
                const half4 plb = *(threadgroup const half4 *)(Pl + r1 * KT + kk + fn);
                vec<half, 8> ahi, alo;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    ahi[j] = pha[j]; ahi[4 + j] = phb[j];
                    alo[j] = pla[j]; alo[4 + j] = plb[j];
                }
                const int va = kpos[buf][kk + r0], vb = kpos[buf][kk + r1];
                const bool lva = va >= 0, lvb = vb >= 0;
                device const half *vpa = ring_latent + (uint64_t)(lva ? va : 0) * L + dbase;
                device const half *vpb = ring_latent + (uint64_t)(lvb ? vb : 0) * L + dbase;
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    const uint32_t off = 32u * (uint32_t)c;
                    const half4 v0 = lva ? *(device const half4 *)(vpa + off) : half4(0.0h);
                    const half4 v1 = lvb ? *(device const half4 *)(vpb + off) : half4(0.0h);
                    const half4 v2 = lva ? *(device const half4 *)(vpa + off + 16u) : half4(0.0h);
                    const half4 v3 = lvb ? *(device const half4 *)(vpb + off + 16u) : half4(0.0h);
                    vec<half, 8> b0, b1;
                    FOR_UNROLL (short j = 0; j < 4; j++) {
                        b0[j] = v0[j]; b0[4 + j] = v1[j];
                        b1[j] = v2[j]; b1[4 + j] = v3[j];
                    }
                    ds4_core_frag_mma_t<false>(O[c][0], O[c][1], ahi, b0, b1);
                    ds4_core_frag_mma_t<false>(O[c][0], O[c][1], alo, b0, b1);
                }
            }
        }
    }
    const float ia = hy4_attn_close(m0, l0, sinks[args.head0 + (live_a ? local_a : 0u)]);
    const float ib = hy4_attn_close(m1, l1, sinks[args.head0 + (live_b ? local_b : 0u)]);
    FOR_UNROLL (short nc = 0; nc < 4; nc++) FOR_UNROLL (short f = 0; f < 2; f++) {
        const uint32_t d = (dim4 + 8u * (uint32_t)nc) * 4u + 16u * (uint32_t)f + fn;
        if (live_a)
            *(device float4 *)(heads + ((uint64_t)row * args.n_head + args.head0 + local_a) * L + d) =
                float4(O[nc][f][0] * ia, O[nc][f][1] * ia, O[nc][f][2] * ia, O[nc][f][3] * ia);
        if (live_b)
            *(device float4 *)(heads + ((uint64_t)row * args.n_head + args.head0 + local_b) * L + d) =
                float4(O[nc][f][4] * ib, O[nc][f][5] * ib, O[nc][f][6] * ib, O[nc][f][7] * ib);
    }
}

// layer: own: HY4-Flash's few-row attention gives each 32-key tile a threadgroup whose simdgroups split the 576 key dimensions
kernel void kernel_hy4_attention_nax_dec(
        constant ds4_metal_args_hy4_attn &args,
        device const float *q_abs,
        device const float *q,
        device const half *ring_latent,
        device const half *ring_rot,
        device const uint *selected,
        device float2 *meta,
        device float *vals,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    constexpr uint32_t G = 16u, KT = 32u, DS = 144u;
    threadgroup int kpos[KT];
    threadgroup float Sp[4][G * KT];
    threadgroup half Ph[G * KT];
    threadgroup half Pl[G * KT];
    threadgroup float tmax[G];
    threadgroup float tsum[G];
    threadgroup uint open_flag;
    const uint32_t tile = tg.x, row = tg.z, group0 = tg.y * G;
    const uint32_t p = args.pos0 + row;
    const uint32_t L = args.n_latent, R = args.n_rot, QH = args.q_head;
    const uint32_t lo = p + 1u > args.window ? p + 1u - args.window : 0u;
    const uint32_t n_list = args.sparse ? args.top_k : args.window;
    const uint32_t n_tiles = (n_list + KT - 1u) / KT;
    const short2 fc = ds4_core_frag_coord(lane);
    const uint32_t r0 = (uint32_t)fc.y, r1 = r0 + 8u, fn = (uint32_t)fc.x;
    const uint32_t local_a = group0 + r0, local_b = group0 + r1;
    const bool live_a = local_a < args.n_head_run, live_b = local_b < args.n_head_run;
    const uint64_t at_a = (uint64_t)row * args.n_head + args.head0 + (live_a ? local_a : 0u);
    const uint64_t at_b = (uint64_t)row * args.n_head + args.head0 + (live_b ? local_b : 0u);
    device const float *qa_a = q_abs + at_a * L, *qr_a = q + at_a * QH + (QH - R);
    device const float *qa_b = q_abs + at_b * L, *qr_b = q + at_b * QH + (QH - R);
    if (sg == 0) {
        const uint32_t i = tile * KT + lane;
        int slot = -1;
        if (i < n_list) {
            const uint32_t t = args.sparse ? selected[(uint64_t)row * args.top_k + i] : lo + i;
            slot = t > p ? -1 : (int)(t % args.ring);
        }
        kpos[lane] = slot;
        const bool any = simd_any(slot >= 0);
        if (lane == 0) open_flag = any ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool open = open_flag != 0u;
    if (open) {
        const int ka = kpos[r0], kb = kpos[r1], kc = kpos[16u + r0], kd = kpos[16u + r1];
        vec<float, 8> SH0 = 0.0f, SH1 = 0.0f, SL0 = 0.0f, SL1 = 0.0f;
        for (uint32_t kk = 0; kk < DS; kk += 16u) {
            const uint32_t d = (uint32_t)sg * DS + kk + fn;
            const float4 qa = hy4_nax_query4(qa_a, qr_a, live_a, d, L, args.scale);
            const float4 qb = hy4_nax_query4(qa_b, qr_b, live_b, d, L, args.scale);
            const half4 xa = hy4_nax_key4(ring_latent, ring_rot, ka, d, L, R);
            const half4 xb = hy4_nax_key4(ring_latent, ring_rot, kb, d, L, R);
            const half4 xc = hy4_nax_key4(ring_latent, ring_rot, kc, d, L, R);
            const half4 xd = hy4_nax_key4(ring_latent, ring_rot, kd, d, L, R);
            const half4 ha = half4(qa), hb = half4(qb);
            const half4 ea = half4(qa - float4(ha)), eb = half4(qb - float4(hb));
            vec<half, 8> ahi, alo, b0, b1;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                ahi[j] = ha[j]; ahi[4 + j] = hb[j];
                alo[j] = ea[j]; alo[4 + j] = eb[j];
                b0[j] = xa[j]; b0[4 + j] = xb[j];
                b1[j] = xc[j]; b1[4 + j] = xd[j];
            }
            ds4_core_frag_mma_t<true>(SH0, SH1, ahi, b0, b1);
            ds4_core_frag_mma_t<true>(SL0, SL1, alo, b0, b1);
        }
        threadgroup float *sp = Sp[sg];
        FOR_UNROLL (short j = 0; j < 4; j++) {
            sp[r0 * KT + fn + j] = SH0[j] + SL0[j];
            sp[r1 * KT + fn + j] = SH0[4 + j] + SL0[4 + j];
            sp[r0 * KT + 16u + fn + j] = SH1[j] + SL1[j];
            sp[r1 * KT + 16u + fn + j] = SH1[4 + j] + SL1[4 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t head = tid / 8u, k0 = (tid % 8u) * 4u;
    if (open) {
        float s[4], mx = -FLT_MAX;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const uint32_t at = head * KT + k0 + (uint32_t)j;
            const float v = (Sp[0][at] + Sp[1][at]) + (Sp[2][at] + Sp[3][at]);
            s[j] = kpos[k0 + (uint32_t)j] >= 0 ? v : -FLT_MAX;
            mx = max(mx, s[j]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
        mx = max(mx, simd_shuffle_xor(mx, 4));
        float sum = 0.0f;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const float pr = s[j] > -FLT_MAX ? exp(s[j] - mx) : 0.0f;
            const half hi = (half)pr, el = (half)(pr - (float)hi);
            Ph[head * KT + k0 + (uint32_t)j] = hi;
            Pl[head * KT + k0 + (uint32_t)j] = el;
            sum += (float)hi + (float)el;
        }
        sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
        if ((tid % 8u) == 0u) { tmax[head] = mx; tsum[head] = sum; }
    } else if ((tid % 8u) == 0u) {
        tmax[head] = -FLT_MAX;
        tsum[head] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint64_t m_a = ((uint64_t)row * args.n_head_run + local_a) * n_tiles + tile;
    const uint64_t m_b = ((uint64_t)row * args.n_head_run + local_b) * n_tiles + tile;
    if (sg == 0 && fn == 0) {
        if (live_a) meta[m_a] = float2(tmax[r0], tsum[r0]);
        if (live_b) meta[m_b] = float2(tmax[r1], tsum[r1]);
    }
    if (!open) return;
    device float *va_out = vals + m_a * L;
    device float *vb_out = vals + m_b * L;
    const uint32_t dim4 = (uint32_t)sg * 32u;
    FOR_UNROLL (short pair = 0; pair < 2; pair++) {
        vec<float, 8> T[2][2], TL[2][2];
        FOR_UNROLL (short c = 0; c < 2; c++) FOR_UNROLL (short b = 0; b < 2; b++) T[c][b] = TL[c][b] = 0.0f;
        if (open) {
            for (uint32_t kk = 0; kk < KT; kk += 16u) {
                const half4 pha = *(threadgroup const half4 *)(Ph + r0 * KT + kk + fn);
                const half4 phb = *(threadgroup const half4 *)(Ph + r1 * KT + kk + fn);
                const half4 pla = *(threadgroup const half4 *)(Pl + r0 * KT + kk + fn);
                const half4 plb = *(threadgroup const half4 *)(Pl + r1 * KT + kk + fn);
                vec<half, 8> ahi, alo;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    ahi[j] = pha[j]; ahi[4 + j] = phb[j];
                    alo[j] = pla[j]; alo[4 + j] = plb[j];
                }
                const int va = kpos[kk + r0], vb = kpos[kk + r1];
                FOR_UNROLL (short c = 0; c < 2; c++) {
                    const uint32_t dv = (dim4 + 8u * (uint32_t)(2 * pair + c)) * 4u + fn;
                    const half4 v0 = hy4_nax_key4(ring_latent, ring_rot, va, dv, L, R);
                    const half4 v1 = hy4_nax_key4(ring_latent, ring_rot, vb, dv, L, R);
                    const half4 v2 = hy4_nax_key4(ring_latent, ring_rot, va, dv + 16u, L, R);
                    const half4 v3 = hy4_nax_key4(ring_latent, ring_rot, vb, dv + 16u, L, R);
                    vec<half, 8> b0, b1;
                    FOR_UNROLL (short j = 0; j < 4; j++) {
                        b0[j] = v0[j]; b0[4 + j] = v1[j];
                        b1[j] = v2[j]; b1[4 + j] = v3[j];
                    }
                    ds4_core_frag_mma_t<false>(T[c][0], T[c][1], ahi, b0, b1);
                    ds4_core_frag_mma_t<false>(TL[c][0], TL[c][1], alo, b0, b1);
                }
            }
        }
        FOR_UNROLL (short c = 0; c < 2; c++) FOR_UNROLL (short b = 0; b < 2; b++) {
            const vec<float, 8> v = T[c][b] + TL[c][b];
            const uint32_t d = (dim4 + 8u * (uint32_t)(2 * pair + c)) * 4u + 16u * (uint32_t)b + fn;
            if (live_a) *(device float4 *)(va_out + d) = float4(v[0], v[1], v[2], v[3]);
            if (live_b) *(device float4 *)(vb_out + d) = float4(v[4], v[5], v[6], v[7]);
        }
    }
}

struct ds4_metal_hy4_attn_batch_args {
    uint32_t n_head;
    uint32_t n_head_run;
    uint32_t head0;
    uint32_t n_latent;
    uint32_t n_rot;
    uint32_t rows;
    uint32_t window;
    uint32_t sparse;
    uint32_t q_head;
    uint32_t sel_stride;
    float scale;
    uint32_t pad0;
};

struct ds4_metal_hy4_attn_row {
    uint64_t ring_latent;
    uint64_t ring_rot;
    uint32_t ring;
    uint32_t pos0;
    uint32_t top_k;
    uint32_t n_tiles;
    uint32_t part_tile0;
    uint32_t pad0;
};

static inline void hy4_attention_nax_dec_wide_body(
        uint32_t n_head, uint32_t n_head_run, uint32_t head0, uint32_t L, uint32_t R, uint32_t QH,
        uint32_t ring, uint32_t p, uint32_t window, uint32_t top_k, uint32_t sparse, float scale,
        uint32_t tile, uint32_t group0, uint32_t row, uint32_t sel_stride, uint32_t n_tiles,
        uint64_t part_head_base,
        device const float *q_abs,
        device const float *q,
        device const half *ring_latent,
        device const half *ring_rot,
        device const uint *selected,
        device float2 *meta,
        device float *vals,
        threadgroup int *kpos,
        threadgroup float (*Sp)[16u * 32u],
        threadgroup half *Ph,
        threadgroup half *Pl,
        threadgroup float *tmax,
        threadgroup float *tsum,
        threadgroup uint &open_flag,
        ushort tid,
        ushort lane,
        ushort sg) {
#pragma clang fp reassociate(off) contract(off)
    constexpr uint32_t G = 16u, KT = 32u, DS = 48u, NV = 8u, DV = 64u;
    const uint32_t lo = p + 1u > window ? p + 1u - window : 0u;
    const uint32_t n_list = sparse ? top_k : window;
    const short2 fc = ds4_core_frag_coord(lane);
    const uint32_t r0 = (uint32_t)fc.y, r1 = r0 + 8u, fn = (uint32_t)fc.x;
    const uint32_t local_a = group0 + r0, local_b = group0 + r1;
    const bool live_a = local_a < n_head_run, live_b = local_b < n_head_run;
    const uint64_t at_a = (uint64_t)row * n_head + head0 + (live_a ? local_a : 0u);
    const uint64_t at_b = (uint64_t)row * n_head + head0 + (live_b ? local_b : 0u);
    device const float *qa_a = q_abs + at_a * L, *qr_a = q + at_a * QH + (QH - R);
    device const float *qa_b = q_abs + at_b * L, *qr_b = q + at_b * QH + (QH - R);
    if (sg == 0) {
        const uint32_t i = tile * KT + lane;
        int slot = -1;
        if (i < n_list) {
            const uint32_t t = sparse ? selected[(uint64_t)row * sel_stride + i] : lo + i;
            slot = t > p ? -1 : (int)(t % ring);
        }
        kpos[lane] = slot;
        const bool any = simd_any(slot >= 0);
        if (lane == 0) open_flag = any ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool open = open_flag != 0u;
    if (open) {
        const int ka = kpos[r0], kb = kpos[r1], kc = kpos[16u + r0], kd = kpos[16u + r1];
        float4 qa[3], qb[3];
        half4 xa[3], xb[3], xc[3], xd[3];
        FOR_UNROLL (short s = 0; s < 3; s++) {
            const uint32_t d = (uint32_t)sg * DS + 16u * (uint32_t)s + fn;
            qa[s] = hy4_nax_query4(qa_a, qr_a, live_a, d, L, scale);
            qb[s] = hy4_nax_query4(qa_b, qr_b, live_b, d, L, scale);
            xa[s] = hy4_nax_key4(ring_latent, ring_rot, ka, d, L, R);
            xb[s] = hy4_nax_key4(ring_latent, ring_rot, kb, d, L, R);
            xc[s] = hy4_nax_key4(ring_latent, ring_rot, kc, d, L, R);
            xd[s] = hy4_nax_key4(ring_latent, ring_rot, kd, d, L, R);
        }
        vec<float, 8> SH0 = 0.0f, SH1 = 0.0f, SL0 = 0.0f, SL1 = 0.0f;
        FOR_UNROLL (short s = 0; s < 3; s++) {
            const half4 ha = half4(qa[s]), hb = half4(qb[s]);
            const half4 ea = half4(qa[s] - float4(ha)), eb = half4(qb[s] - float4(hb));
            vec<half, 8> ahi, alo, b0, b1;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                ahi[j] = ha[j]; ahi[4 + j] = hb[j];
                alo[j] = ea[j]; alo[4 + j] = eb[j];
                b0[j] = xa[s][j]; b0[4 + j] = xb[s][j];
                b1[j] = xc[s][j]; b1[4 + j] = xd[s][j];
            }
            ds4_core_frag_mma_t<true>(SH0, SH1, ahi, b0, b1);
            ds4_core_frag_mma_t<true>(SL0, SL1, alo, b0, b1);
        }
        threadgroup float *sp = Sp[sg];
        FOR_UNROLL (short j = 0; j < 4; j++) {
            sp[r0 * KT + fn + j] = SH0[j] + SL0[j];
            sp[r1 * KT + fn + j] = SH0[4 + j] + SL0[4 + j];
            sp[r0 * KT + 16u + fn + j] = SH1[j] + SL1[j];
            sp[r1 * KT + 16u + fn + j] = SH1[4 + j] + SL1[4 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < G * 8u) {
        const uint32_t head = tid / 8u, k0 = (tid % 8u) * 4u;
        if (open) {
            float s[4], mx = -FLT_MAX;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const uint32_t at = head * KT + k0 + (uint32_t)j;
                const float v = ((Sp[0][at] + Sp[1][at]) + (Sp[2][at] + Sp[3][at])) +
                                ((Sp[4][at] + Sp[5][at]) + (Sp[6][at] + Sp[7][at])) +
                                ((Sp[8][at] + Sp[9][at]) + (Sp[10][at] + Sp[11][at]));
                s[j] = kpos[k0 + (uint32_t)j] >= 0 ? v : -FLT_MAX;
                mx = max(mx, s[j]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            float sum = 0.0f;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const float pr = s[j] > -FLT_MAX ? exp(s[j] - mx) : 0.0f;
                const half hi = (half)pr, el = (half)(pr - (float)hi);
                Ph[head * KT + k0 + (uint32_t)j] = hi;
                Pl[head * KT + k0 + (uint32_t)j] = el;
                sum += (float)hi + (float)el;
            }
            sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
            if ((tid % 8u) == 0u) { tmax[head] = mx; tsum[head] = sum; }
        } else if ((tid % 8u) == 0u) {
            tmax[head] = -FLT_MAX;
            tsum[head] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= NV) return;
    const uint64_t m_a = part_head_base + (uint64_t)local_a * n_tiles + tile;
    const uint64_t m_b = part_head_base + (uint64_t)local_b * n_tiles + tile;
    if (sg == 0 && fn == 0) {
        if (live_a) meta[m_a] = float2(tmax[r0], tsum[r0]);
        if (live_b) meta[m_b] = float2(tmax[r1], tsum[r1]);
    }
    if (!open) return;
    device float *va_out = vals + m_a * L;
    device float *vb_out = vals + m_b * L;
    vec<float, 8> T[2][2], TL[2][2];
    FOR_UNROLL (short c = 0; c < 2; c++) FOR_UNROLL (short b = 0; b < 2; b++) T[c][b] = TL[c][b] = 0.0f;
    {
        half4 v[2][2][4];
        FOR_UNROLL (short h = 0; h < 2; h++) {
            const int va = kpos[16u * (uint32_t)h + r0], vb = kpos[16u * (uint32_t)h + r1];
            FOR_UNROLL (short c = 0; c < 2; c++) {
                const uint32_t dv = (uint32_t)sg * DV + 32u * (uint32_t)c + fn;
                v[h][c][0] = hy4_nax_key4(ring_latent, ring_rot, va, dv, L, R);
                v[h][c][1] = hy4_nax_key4(ring_latent, ring_rot, vb, dv, L, R);
                v[h][c][2] = hy4_nax_key4(ring_latent, ring_rot, va, dv + 16u, L, R);
                v[h][c][3] = hy4_nax_key4(ring_latent, ring_rot, vb, dv + 16u, L, R);
            }
        }
        FOR_UNROLL (short h = 0; h < 2; h++) {
            const uint32_t kk = 16u * (uint32_t)h;
            const half4 pha = *(threadgroup const half4 *)(Ph + r0 * KT + kk + fn);
            const half4 phb = *(threadgroup const half4 *)(Ph + r1 * KT + kk + fn);
            const half4 pla = *(threadgroup const half4 *)(Pl + r0 * KT + kk + fn);
            const half4 plb = *(threadgroup const half4 *)(Pl + r1 * KT + kk + fn);
            vec<half, 8> ahi, alo;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                ahi[j] = pha[j]; ahi[4 + j] = phb[j];
                alo[j] = pla[j]; alo[4 + j] = plb[j];
            }
            FOR_UNROLL (short c = 0; c < 2; c++) {
                vec<half, 8> b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    b0[j] = v[h][c][0][j]; b0[4 + j] = v[h][c][1][j];
                    b1[j] = v[h][c][2][j]; b1[4 + j] = v[h][c][3][j];
                }
                ds4_core_frag_mma_t<false>(T[c][0], T[c][1], ahi, b0, b1);
                ds4_core_frag_mma_t<false>(TL[c][0], TL[c][1], alo, b0, b1);
            }
        }
    }
    FOR_UNROLL (short c = 0; c < 2; c++) FOR_UNROLL (short b = 0; b < 2; b++) {
        const vec<float, 8> o = T[c][b] + TL[c][b];
        const uint32_t d = (uint32_t)sg * DV + 32u * (uint32_t)c + 16u * (uint32_t)b + fn;
        if (live_a) *(device float4 *)(va_out + d) = float4(o[0], o[1], o[2], o[3]);
        if (live_b) *(device float4 *)(vb_out + d) = float4(o[4], o[5], o[6], o[7]);
    }
}

// layer: own: HY4-Flash's few-row attention on twelve simdgroups: three key steps each, all their keys loaded before the products
kernel void kernel_hy4_attention_nax_dec_wide(
        constant ds4_metal_args_hy4_attn &args,
        device const float *q_abs,
        device const float *q,
        device const half *ring_latent,
        device const half *ring_rot,
        device const uint *selected,
        device float2 *meta,
        device float *vals,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int kpos[32u];
    threadgroup float Sp[12u][16u * 32u];
    threadgroup half Ph[16u * 32u];
    threadgroup half Pl[16u * 32u];
    threadgroup float tmax[16u];
    threadgroup float tsum[16u];
    threadgroup uint open_flag;
    const uint32_t n_list = args.sparse ? args.top_k : args.window;
    const uint32_t n_tiles = (n_list + 31u) / 32u;
    const uint64_t part_head_base = (uint64_t)tg.z * args.n_head_run * n_tiles;
    hy4_attention_nax_dec_wide_body(args.n_head, args.n_head_run, args.head0, args.n_latent, args.n_rot, args.q_head,
                                    args.ring, args.pos0 + tg.z, args.window, args.top_k, args.sparse, args.scale,
                                    tg.x, tg.y * 16u, tg.z, args.top_k, n_tiles, part_head_base,
                                    q_abs, q, ring_latent, ring_rot, selected, meta, vals,
                                    kpos, Sp, Ph, Pl, tmax, tsum, open_flag, tid, lane, sg);
}

// layer: own: HY4-Flash's batched few-row attention runs heterogeneous sessions side by side in one dispatch over their own half rings
kernel void kernel_hy4_attention_nax_dec_wide_batch(
        constant ds4_metal_hy4_attn_batch_args &args,
        constant ds4_metal_hy4_attn_row *desc,
        device const float *q_abs,
        device const float *q,
        device const uint *selected,
        device float2 *meta,
        device float *vals,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int kpos[32u];
    threadgroup float Sp[12u][16u * 32u];
    threadgroup half Ph[16u * 32u];
    threadgroup half Pl[16u * 32u];
    threadgroup float tmax[16u];
    threadgroup float tsum[16u];
    threadgroup uint open_flag;
    const uint32_t row = tg.z;
    if (row >= args.rows) return;
    const ds4_metal_hy4_attn_row ent = desc[row];
    if (tg.x >= ent.n_tiles) return;
    device const half *ring_latent = reinterpret_cast<device const half *>(ent.ring_latent);
    device const half *ring_rot = reinterpret_cast<device const half *>(ent.ring_rot);
    const uint64_t part_head_base = (uint64_t)ent.part_tile0 * args.n_head_run;
    hy4_attention_nax_dec_wide_body(args.n_head, args.n_head_run, args.head0, args.n_latent, args.n_rot, args.q_head,
                                    ent.ring, ent.pos0, args.window, ent.top_k, args.sparse, args.scale,
                                    tg.x, tg.y * 16u, row, args.sel_stride, ent.n_tiles, part_head_base,
                                    q_abs, q, ring_latent, ring_rot, selected, meta, vals,
                                    kpos, Sp, Ph, Pl, tmax, tsum, open_flag, tid, lane, sg);
}

constant constexpr uint32_t HY4_ATTN_DEC_MAX_TILES = 128u;

template <uint32_t NSG>
static inline void hy4_attention_nax_merge_body(
        uint32_t n_head, uint32_t n_head_run, uint32_t head0, uint32_t L, uint32_t n_tiles,
        uint32_t local, uint32_t row, uint32_t chunk_y, uint64_t part_head_base,
        device const float *sinks,
        device const float2 *meta,
        device const float *vals,
        device float *heads,
        threadgroup float *w,
        threadgroup float &fc_sh,
        ushort lane,
        ushort sg) {
#pragma clang fp reassociate(off) contract(off)
    if (local >= n_head_run) return;
    const uint64_t base = part_head_base + (uint64_t)local * n_tiles;
    device const float2 *mp = meta + base;
    device const float *vp = vals + base * L;
    if (sg == 0u) {
        float mx = -FLT_MAX;
        for (uint32_t t = lane; t < n_tiles; t += 32u) mx = max(mx, mp[t].x);
        mx = simd_max(mx);
        float s = 0.0f;
        for (uint32_t t = lane; t < n_tiles; t += 32u) {
            const float2 m = mp[t];
            const float wt = m.x > -FLT_MAX ? precise::exp(m.x - mx) : 0.0f;
            w[t] = wt;
            s = fma(wt, m.y, s);
        }
        s = simd_sum(s);
        if (lane == 0u) fc_sh = hy4_attn_close(mx, s, sinks[head0 + local]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t d = (chunk_y * NSG + (uint32_t)sg) * 128u + (uint32_t)lane * 4u;
    float4 a = float4(0.0f);
    device const float *vpd = vp + d;
    uint32_t t = 0u;
    for (; t + 3u < n_tiles; t += 4u) {
        const float w0 = w[t + 0u], w1 = w[t + 1u], w2 = w[t + 2u], w3 = w[t + 3u];
        const float4 v0 = w0 != 0.0f ? *(device const float4 *)(vpd + (uint64_t)(t + 0u) * L) : float4(0.0f);
        const float4 v1 = w1 != 0.0f ? *(device const float4 *)(vpd + (uint64_t)(t + 1u) * L) : float4(0.0f);
        const float4 v2 = w2 != 0.0f ? *(device const float4 *)(vpd + (uint64_t)(t + 2u) * L) : float4(0.0f);
        const float4 v3 = w3 != 0.0f ? *(device const float4 *)(vpd + (uint64_t)(t + 3u) * L) : float4(0.0f);
        if (w0 != 0.0f) a = fma(float4(w0), v0, a);
        if (w1 != 0.0f) a = fma(float4(w1), v1, a);
        if (w2 != 0.0f) a = fma(float4(w2), v2, a);
        if (w3 != 0.0f) a = fma(float4(w3), v3, a);
    }
    for (; t < n_tiles; t++) {
        const float wt = w[t];
        if (wt != 0.0f) a = fma(float4(wt), *(device const float4 *)(vpd + (uint64_t)t * L), a);
    }
    *(device float4 *)(heads + ((uint64_t)row * n_head + head0 + local) * L + d) = a * fc_sh;
}

// layer: own: HY4-Flash weighs its few-row attention's key tiles from contiguous tile metadata across one to four simdgroups per head
template <uint32_t NSG>
kernel void kernel_hy4_attention_nax_merge_impl(
        constant ds4_metal_args_hy4_attn &args,
        device const float *sinks,
        device const float2 *meta,
        device const float *vals,
        device float *heads,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float w[HY4_ATTN_DEC_MAX_TILES];
    threadgroup float fc_sh;
    const uint32_t n_list = args.sparse ? args.top_k : args.window;
    const uint32_t n_tiles = (n_list + 31u) / 32u;
    const uint64_t part_head_base = (uint64_t)tg.z * args.n_head_run * n_tiles;
    hy4_attention_nax_merge_body<NSG>(args.n_head, args.n_head_run, args.head0, args.n_latent, n_tiles,
                                      tg.x, tg.z, tg.y, part_head_base, sinks, meta, vals, heads, w, fc_sh, lane, sg);
}

typedef decltype(kernel_hy4_attention_nax_merge_impl<1u>) kernel_hy4_attention_nax_merge_t;
template [[host_name("kernel_hy4_attention_nax_merge_s1")]] kernel kernel_hy4_attention_nax_merge_t
    kernel_hy4_attention_nax_merge_impl<1u>;
template [[host_name("kernel_hy4_attention_nax_merge_s2")]] kernel kernel_hy4_attention_nax_merge_t
    kernel_hy4_attention_nax_merge_impl<2u>;
template [[host_name("kernel_hy4_attention_nax_merge_s4")]] kernel kernel_hy4_attention_nax_merge_t
    kernel_hy4_attention_nax_merge_impl<4u>;

// layer: own: HY4-Flash merges heterogeneous batch sessions' key tiles from contiguous tile metadata in one dispatch
template <uint32_t NSG>
kernel void kernel_hy4_attention_nax_merge_batch_impl(
        constant ds4_metal_hy4_attn_batch_args &args,
        constant ds4_metal_hy4_attn_row *desc,
        device const float *sinks,
        device const float2 *meta,
        device const float *vals,
        device float *heads,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float w[HY4_ATTN_DEC_MAX_TILES];
    threadgroup float fc_sh;
    const uint32_t row = tg.z;
    if (row >= args.rows) return;
    const ds4_metal_hy4_attn_row ent = desc[row];
    const uint64_t part_head_base = (uint64_t)ent.part_tile0 * args.n_head_run;
    hy4_attention_nax_merge_body<NSG>(args.n_head, args.n_head_run, args.head0, args.n_latent, ent.n_tiles,
                                      tg.x, row, tg.y, part_head_base, sinks, meta, vals, heads, w, fc_sh, lane, sg);
}

typedef decltype(kernel_hy4_attention_nax_merge_batch_impl<1u>) kernel_hy4_attention_nax_merge_batch_t;
template [[host_name("kernel_hy4_attention_nax_merge_batch_s1")]] kernel kernel_hy4_attention_nax_merge_batch_t
    kernel_hy4_attention_nax_merge_batch_impl<1u>;
template [[host_name("kernel_hy4_attention_nax_merge_batch_s2")]] kernel kernel_hy4_attention_nax_merge_batch_t
    kernel_hy4_attention_nax_merge_batch_impl<2u>;
template [[host_name("kernel_hy4_attention_nax_merge_batch_s4")]] kernel kernel_hy4_attention_nax_merge_batch_t
    kernel_hy4_attention_nax_merge_batch_impl<4u>;
#endif

struct ds4_metal_args_hy4_pool {
    uint32_t rows;
    uint32_t width;
    uint32_t pos0;
    uint32_t ratio;
    uint32_t first_pool;
    uint32_t n_new;
};

// layer: own: HY4-Flash's key pool sums four positions through its compressor
kernel void kernel_hy4_pool_write(
        constant ds4_metal_args_hy4_pool &args,
        device const float *value,
        device const float *gate,
        device const float *ape,
        device const float *carry,
        device float *pool,
        uint gid [[thread_position_in_grid]]) {
    const uint32_t k = gid / args.width;
    const uint32_t d = gid % args.width;
    if (k >= args.n_new || args.ratio > 64u) return;
    const uint32_t c = args.first_pool + k;
    const uint32_t first = c * args.ratio, W = args.width;
    float logits[64], vals[64];
    for (uint32_t i = 0; i < args.ratio; i++) {
        const uint32_t t = first + i;
        if (t >= args.pos0) {
            const uint64_t at = (uint64_t)(t - args.pos0) * W + d;
            logits[i] = gate[at];
            vals[i] = value[at];
        } else {
            const uint64_t at = (uint64_t)(t % args.ratio) * 2u * W;
            vals[i] = carry[at + d];
            logits[i] = carry[at + W + d];
        }
        logits[i] += ape[(uint64_t)i * W + d];
    }
    float mx = logits[0];
    for (uint32_t i = 1; i < args.ratio; i++) mx = max(mx, logits[i]);
    float sum = 0.0f;
    for (uint32_t i = 0; i < args.ratio; i++) {
        logits[i] = exp(logits[i] - mx);
        sum += logits[i];
    }
    const float inv = 1.0f / sum;
    float acc = 0.0f;
    for (uint32_t i = 0; i < args.ratio; i++) acc += logits[i] * inv * vals[i];
    pool[(uint64_t)c * W + d] = acc;
}

// layer: own: HY4-Flash keeps the members of its open key-pool group for the next step
kernel void kernel_hy4_pool_carry(
        constant ds4_metal_args_hy4_pool &args,
        device const float *value,
        device const float *gate,
        device float *carry,
        uint gid [[thread_position_in_grid]]) {
    const uint32_t keep = min(args.rows, args.ratio);
    const uint32_t k = gid / args.width;
    const uint32_t d = gid % args.width;
    if (k >= keep) return;
    const uint32_t r = args.rows - keep + k;
    const uint32_t t = args.pos0 + r;
    const uint32_t W = args.width;
    const uint64_t at = (uint64_t)(t % args.ratio) * 2u * W;
    carry[at + d] = value[(uint64_t)r * W + d];
    carry[at + W + d] = gate[(uint64_t)r * W + d];
}

struct ds4_metal_args_hy4_pool_norm {
    uint32_t first_pool;
    uint32_t n_new;
    uint32_t width;
    uint32_t n_rot;
    uint32_t ratio;
    float eps;
    float freq_base;
    float freq_scale;
    uint64_t norm_offset;
    uint32_t positioned;
    uint32_t n_h;
    uint32_t n_w;
};

static inline uint32_t hy4_mrope_plane(uint32_t i, uint32_t n_h, uint32_t n_w) {
    if (i % 3u == 1u && i < 3u * n_h) return 1u;
    if (i % 3u == 2u && i < 3u * n_w) return 2u;
    return 0u;
}

// layer: own: HY4-Flash norms its pooled key and rotates it at the group's first position
kernel void kernel_hy4_pool_norm_rope(
        constant ds4_metal_args_hy4_pool_norm &args,
        device float *pool,
        device const float *norm,
        device const uint32_t *pos3,
        uint pool_row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort n_sg [[simdgroups_per_threadgroup]]) {
    if (pool_row >= args.n_new) return;
    device float *row = pool + (uint64_t)(args.first_pool + pool_row) * args.width;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < args.width; i += 128) ss += row[i] * row[i];
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint32_t i = 0; i < n_sg; i++) ss += red[i];
    const float r = rsqrt(ss / (float)args.width + args.eps);
    for (uint32_t i = tid; i < args.width; i += 128) row[i] = row[i] * r * norm[i];
    threadgroup_barrier(mem_flags::mem_device);
    const uint32_t slot_pos = (args.first_pool + pool_row) * args.ratio;
    const uint32_t base = args.width - args.n_rot;
    const uint32_t n_half = args.n_rot / 2u;
    for (uint32_t i = tid; i < n_half; i += 128) {
        const uint32_t at = args.positioned ? pos3[pool_row * 3u + hy4_mrope_plane(i, args.n_h, args.n_w)] : slot_pos;
        const float theta = (float)at * args.freq_scale * pow(args.freq_base, -2.0f * (float)i / (float)args.n_rot);
        const float c = cos(theta), s = sin(theta);
        const float a = row[base + 2u * i], b = row[base + 2u * i + 1u];
        row[base + 2u * i] = a * c - b * s;
        row[base + 2u * i + 1u] = a * s + b * c;
    }
}

struct ds4_metal_args_hy4_pool_step_batch {
    uint32_t rows;
    uint32_t width;
    uint32_t n_rot;
    uint32_t ratio;
    uint32_t n_h;
    uint32_t n_w;
    float eps;
    float freq_base;
    float freq_scale;
    uint32_t pad0;
};

struct ds4_metal_hy4_pool_step_row {
    uint64_t pool;
    uint64_t carry;
    uint32_t pos0;
    uint32_t first_pool;
    uint32_t n_new;
    uint32_t positioned;
};

// layer: own: HY4-Flash compresses, carries, norms and rotates each batch session's key pool in one dispatch
kernel void kernel_hy4_pool_step_batch(
        constant ds4_metal_args_hy4_pool_step_batch &args,
        constant ds4_metal_hy4_pool_step_row *desc,
        device const float *value,
        device const float *gate,
        device const float *ape,
        device const float *norm,
        device const uint32_t *pos3,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort n_sg [[simdgroups_per_threadgroup]]) {
    if (row >= args.rows || args.ratio > 64u) return;
    const ds4_metal_hy4_pool_step_row ent = desc[row];
    device float *pool = reinterpret_cast<device float *>(ent.pool);
    device float *carry = reinterpret_cast<device float *>(ent.carry);
    const uint32_t W = args.width, ratio = args.ratio;
    device const float *val = value + (uint64_t)row * W;
    device const float *gat = gate + (uint64_t)row * W;
    if (ent.n_new != 0u) {
        const uint32_t c = ent.first_pool;
        const uint32_t first = c * ratio;
        for (uint32_t d = tid; d < W; d += 128u) {
            float logits[64], vals[64];
            for (uint32_t i = 0; i < ratio; i++) {
                const uint32_t t = first + i;
                if (t >= ent.pos0) {
                    logits[i] = gat[d];
                    vals[i] = val[d];
                } else {
                    const uint64_t at = (uint64_t)(t % ratio) * 2u * W;
                    vals[i] = carry[at + d];
                    logits[i] = carry[at + W + d];
                }
                logits[i] += ape[(uint64_t)i * W + d];
            }
            float mx = logits[0];
            for (uint32_t i = 1u; i < ratio; i++) mx = max(mx, logits[i]);
            float sum = 0.0f;
            for (uint32_t i = 0; i < ratio; i++) {
                logits[i] = exp(logits[i] - mx);
                sum += logits[i];
            }
            const float inv = 1.0f / sum;
            float acc = 0.0f;
            for (uint32_t i = 0; i < ratio; i++) acc += logits[i] * inv * vals[i];
            pool[(uint64_t)c * W + d] = acc;
        }
    }
    const uint64_t cat = (uint64_t)(ent.pos0 % ratio) * 2u * W;
    for (uint32_t d = tid; d < W; d += 128u) {
        carry[cat + d] = val[d];
        carry[cat + W + d] = gat[d];
    }
    if (ent.n_new == 0u) return;
    threadgroup_barrier(mem_flags::mem_device);
    device float *prow = pool + (uint64_t)ent.first_pool * W;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < W; i += 128u) ss += prow[i] * prow[i];
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint32_t i = 0; i < n_sg; i++) ss += red[i];
    const float r = rsqrt(ss / (float)W + args.eps);
    for (uint32_t i = tid; i < W; i += 128u) prow[i] = prow[i] * r * norm[i];
    threadgroup_barrier(mem_flags::mem_device);
    const uint32_t slot_pos = ent.first_pool * ratio;
    const uint32_t base = W - args.n_rot;
    const uint32_t n_half = args.n_rot / 2u;
    for (uint32_t i = tid; i < n_half; i += 128u) {
        const uint32_t at = ent.positioned ? pos3[row * 3u + hy4_mrope_plane(i, args.n_h, args.n_w)] : slot_pos;
        const float theta = (float)at * args.freq_scale * pow(args.freq_base, -2.0f * (float)i / (float)args.n_rot);
        const float cs = cos(theta), sn = sin(theta);
        const float a = prow[base + 2u * i], b = prow[base + 2u * i + 1u];
        prow[base + 2u * i] = a * cs - b * sn;
        prow[base + 2u * i + 1u] = a * sn + b * cs;
    }
}

struct ds4_metal_args_hy4_mrope {
    uint32_t rows;
    uint32_t heads;
    uint32_t head_dim;
    uint32_t n_rot;
    uint32_t n_h;
    uint32_t n_w;
    float freq_base;
};

// layer: own: HY4-Flash rotates each head's tail pairs by time, height and width planes in turn
kernel void kernel_hy4_mrope(
        constant ds4_metal_args_hy4_mrope &args,
        device float *x,
        device const uint32_t *pos3,
        uint gid [[thread_position_in_grid]]) {
    const uint32_t n_half = args.n_rot / 2u;
    const uint32_t i = gid % n_half, rh = gid / n_half;
    const uint32_t head = rh % args.heads, row = rh / args.heads;
    if (row >= args.rows) return;
    const float theta = (float)pos3[row * 3u + hy4_mrope_plane(i, args.n_h, args.n_w)] *
                        pow(args.freq_base, -2.0f * (float)i / (float)args.n_rot);
    device float *t = x + ((uint64_t)row * args.heads + head) * args.head_dim + (args.head_dim - args.n_rot);
    const float c = cos(theta), s = sin(theta);
    const float a = t[2u * i], b = t[2u * i + 1u];
    t[2u * i] = a * c - b * s;
    t[2u * i + 1u] = a * s + b * c;
}

struct ds4_metal_args_hy4_select {
    uint32_t rows;
    uint32_t n_pool;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t pos0;
    uint32_t ratio;
    float scale;
};

// layer: own: HY4-Flash scores its key pool through sixteen heads and a per-head weight
kernel void kernel_hy4_select_score(
        constant ds4_metal_args_hy4_select &args,
        device const float *query,
        device const float *pool,
        device const float *weights,
        device float *scores,
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint nsg [[simdgroups_per_threadgroup]],
        uint2 tgpig [[threadgroup_position_in_grid]]) {
    const uint32_t row = tgpig.y;
    const uint32_t c = tgpig.x * nsg + sg;
    if (row >= args.rows || c >= args.n_pool) return;
    device float *dst = scores + (uint64_t)row * args.n_pool + c;
    if (c >= (args.pos0 + row) / args.ratio) {
        if (lane == 0) *dst = -3.402823466e+38f;
        return;
    }
    float s = 0.0f, w = 0.0f;
    if (lane < args.n_head) {
        const device float *qh = query + ((uint64_t)row * args.n_head + lane) * args.head_dim;
        const device float *pc = pool + (uint64_t)c * args.head_dim;
        for (uint32_t d = 0; d < args.head_dim; d++)
            s += qh[d] * pc[d];
        w = weights[(uint64_t)row * args.n_head + lane];
    }
    float total = 0.0f;
    for (uint32_t h = 0; h < args.n_head; h++)
        total += simd_shuffle(w, (ushort)h) * args.scale * max(0.0f, simd_shuffle(s, (ushort)h));
    if (lane == 0) *dst = total;
}

#ifdef DS4_METAL_HAS_TENSOR
static inline float4 hy4_select_pool4(device const float *pool, uint32_t c, uint32_t n_pool, uint32_t head_dim,
                                      uint32_t d) {
    return c < n_pool ? *(device const float4 *)(pool + (uint64_t)c * head_dim + d) : float4(0.0f);
}

// layer: own: HY4-Flash scores its key pool through sixteen heads on the tensor units, each float split into two halves
kernel void kernel_hy4_select_score_nax(
        constant ds4_metal_args_hy4_select &args,
        device const float *query,
        device const float *pool,
        device const float *weights,
        device float *scores,
        uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row = tg.y, c0 = tg.x * 128u + (uint32_t)sg * 32u;
    if (row >= args.rows || c0 >= args.n_pool) return;
    const short2 fc = ds4_core_frag_coord(lane);
    const uint32_t r0 = (uint32_t)fc.y, r1 = r0 + 8u, fn = (uint32_t)fc.x;
    device const float *qa = query + ((uint64_t)row * args.n_head + r0) * args.head_dim;
    device const float *qb = query + ((uint64_t)row * args.n_head + r1) * args.head_dim;
    const uint32_t ca = c0 + r0, cb = c0 + r1, cc = c0 + 16u + r0, cd = c0 + 16u + r1;
    vec<float, 8> S0 = 0.0f, S1 = 0.0f;
    for (uint32_t kk = 0; kk < args.head_dim; kk += 16u) {
        const uint32_t d = kk + fn;
        const float4 xa = *(device const float4 *)(qa + d), xb = *(device const float4 *)(qb + d);
        const float4 pa = hy4_select_pool4(pool, ca, args.n_pool, args.head_dim, d);
        const float4 pb = hy4_select_pool4(pool, cb, args.n_pool, args.head_dim, d);
        const float4 pc = hy4_select_pool4(pool, cc, args.n_pool, args.head_dim, d);
        const float4 pd = hy4_select_pool4(pool, cd, args.n_pool, args.head_dim, d);
        const half4 ha = half4(xa), hb = half4(xb);
        const half4 la = half4(xa - float4(ha)), lb = half4(xb - float4(hb));
        const half4 hpa = half4(pa), hpb = half4(pb), hpc = half4(pc), hpd = half4(pd);
        const half4 lpa = half4(pa - float4(hpa)), lpb = half4(pb - float4(hpb));
        const half4 lpc = half4(pc - float4(hpc)), lpd = half4(pd - float4(hpd));
        vec<half, 8> ahi, alo, bh0, bh1, bl0, bl1;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            ahi[j] = ha[j]; ahi[4 + j] = hb[j];
            alo[j] = la[j]; alo[4 + j] = lb[j];
            bh0[j] = hpa[j]; bh0[4 + j] = hpb[j];
            bh1[j] = hpc[j]; bh1[4 + j] = hpd[j];
            bl0[j] = lpa[j]; bl0[4 + j] = lpb[j];
            bl1[j] = lpc[j]; bl1[4 + j] = lpd[j];
        }
        ds4_core_frag_mma_t<true>(S0, S1, ahi, bh0, bh1);
        ds4_core_frag_mma_t<true>(S0, S1, ahi, bl0, bl1);
        ds4_core_frag_mma_t<true>(S0, S1, alo, bh0, bh1);
    }
    const float wa = weights[(uint64_t)row * args.n_head + r0] * args.scale;
    const float wb = weights[(uint64_t)row * args.n_head + r1] * args.scale;
    float t0[4], t1[4];
    FOR_UNROLL (short j = 0; j < 4; j++) {
        t0[j] = wa * max(0.0f, S0[j]) + wb * max(0.0f, S0[4 + j]);
        t1[j] = wa * max(0.0f, S1[j]) + wb * max(0.0f, S1[4 + j]);
        t0[j] += simd_shuffle_xor(t0[j], 2); t0[j] += simd_shuffle_xor(t0[j], 4); t0[j] += simd_shuffle_xor(t0[j], 16);
        t1[j] += simd_shuffle_xor(t1[j], 2); t1[j] += simd_shuffle_xor(t1[j], 4); t1[j] += simd_shuffle_xor(t1[j], 16);
    }
    if (r0 != 0u) return;
    const uint32_t live = (args.pos0 + row) / args.ratio;
    device float *dst = scores + (uint64_t)row * args.n_pool;
    FOR_UNROLL (short j = 0; j < 4; j++) {
        const uint32_t c = c0 + fn + (uint32_t)j, e = c + 16u;
        if (c < args.n_pool) dst[c] = c < live ? t0[j] : -3.402823466e+38f;
        if (e < args.n_pool) dst[e] = e < live ? t1[j] : -3.402823466e+38f;
    }
}

struct ds4_metal_args_hy4_select_pf {
    uint32_t rows;
    uint32_t n_pool;
    uint32_t rows_pad;
    uint32_t pool_pad;
    uint32_t pos0;
    uint32_t ratio;
    float scale;
    uint32_t pad0;
};

// layer: own: HY4-Flash pack key-pool indexer queries and pool keys to contiguous half for direct NAX matmul2d
kernel void kernel_hy4_select_pack_half(
        constant ds4_metal_args_hy4_select_pf &args,
        device const float *query,
        device const float *pool,
        device half *q_h,
        device half *p_h,
        uint3 gid [[thread_position_in_grid]]) {
    const uint32_t d4 = gid.x * 4u;
    if (d4 >= 128u) return;
    if (gid.z == 0u) {
        const uint32_t h = gid.y / args.rows_pad;
        const uint32_t r = gid.y - h * args.rows_pad;
        if (h >= 16u) return;
        const half4 qv = r < args.rows
            ? half4(*(device const float4 *)(query + ((uint64_t)r * 16u + h) * 128u + d4))
            : half4(0.0h);
        *(device half4 *)(q_h + ((uint64_t)h * args.rows_pad + r) * 128u + d4) = qv;
    } else {
        const uint32_t c = gid.y;
        if (c >= args.pool_pad) return;
        const half4 pv = c < args.n_pool
            ? half4(*(device const float4 *)(pool + (uint64_t)c * 128u + d4))
            : half4(0.0h);
        *(device half4 *)(p_h + (uint64_t)c * 128u + d4) = pv;
    }
}

// layer: own: HY4-Flash prefill key-pool indexer scores via direct 64x128 NAX matmul2d with causal tile skip
kernel void kernel_hy4_select_score_nax_pf(
        constant ds4_metal_args_hy4_select_pf &args,
        device const half *q_h,
        device const half *p_h,
        device const float *weights,
        device float *scores,
        uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint32_t c0 = tg.x * 128u, r0 = tg.y * 64u;
    if (r0 >= args.rows || c0 >= args.n_pool) return;
    const uint32_t nr = min(64u, args.rows - r0);
    const uint32_t nc = min(128u, args.n_pool - c0);
    const uint32_t max_live = (args.pos0 + r0 + nr - 1u) / args.ratio;
    if (c0 >= max_live) {
        for (uint32_t idx = (uint32_t)tid; idx < nr * nc; idx += 128u) {
            const uint32_t dr = idx / nc, dc = idx % nc;
            scores[(uint64_t)(r0 + dr) * args.n_pool + (c0 + dc)] = -3.402823466e+38f;
        }
        return;
    }
    threadgroup float w_tg[16u * 64u];
    for (uint32_t idx = (uint32_t)tid; idx < 16u * 64u; idx += 128u) {
        const uint32_t h = idx >> 6u, dr = idx & 63u;
        w_tg[idx] = dr < nr ? weights[(uint64_t)(r0 + dr) * 16u + h] * args.scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto P_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(p_h + (uint64_t)c0 * 128u), dextents<int32_t, 2>(128, 128));
    auto Q0_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(q_h + (uint64_t)r0 * 128u), dextents<int32_t, 2>(128, 64));
    constexpr auto d_mul = matmul2d_descriptor(64, 128, 128, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
    matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    auto sT = op_mul.get_destination_cooperative_tensor<decltype(Q0_ten), decltype(P_ten), float>();
    auto dT = op_mul.get_destination_cooperative_tensor<decltype(Q0_ten), decltype(P_ten), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
        if (sT.is_valid_element(i)) sT[i] = 0.0f;
    }
    for (uint32_t h = 0u; h < 16u; h++) {
        auto Qh_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            (device half *)(q_h + ((uint64_t)h * args.rows_pad + r0) * 128u), dextents<int32_t, 2>(128, 64));
        op_mul.run(Qh_ten, P_ten, dT);
        const uint32_t wbase = h * 64u;
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < dT.get_capacity(); ++i) {
            if (dT.is_valid_element(i)) {
                auto idx = dT.get_multidimensional_index(i);
                sT[i] = fma(max(dT[i], 0.0f), w_tg[wbase + (uint32_t)idx[1]], sT[i]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
        if (sT.is_valid_element(i)) {
            auto idx = sT.get_multidimensional_index(i);
            const uint32_t dr = (uint32_t)idx[1], dc = (uint32_t)idx[0];
            const uint32_t live = (args.pos0 + r0 + dr) / args.ratio;
            sT[i] = (c0 + dc) < live ? sT[i] : -3.402823466e+38f;
        }
    }
    if (nr == 64u && nc == 128u) {
        auto S_ten = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            scores + (uint64_t)r0 * args.n_pool + c0, dextents<int32_t, 2>(128, 64),
            array<int, 2>({1, (int)args.n_pool}));
        sT.store(S_ten);
    } else {
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto idx = sT.get_multidimensional_index(i);
                const uint32_t dr = (uint32_t)idx[1], dc = (uint32_t)idx[0];
                if (dr < nr && dc < nc) scores[(uint64_t)(r0 + dr) * args.n_pool + (c0 + dc)] = sT[i];
            }
        }
    }
}

struct ds4_metal_args_hy4_select_batch {
    uint32_t rows;
    uint32_t scores_stride;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t ratio;
    float scale;
};

struct ds4_metal_hy4_select_row {
    uint64_t pool;
    uint32_t n_pool;
    uint32_t pos0;
};

// layer: own: HY4-Flash scores heterogeneous batch sessions' key pools through sixteen heads on the tensor units in one dispatch
kernel void kernel_hy4_select_score_nax_batch(
        constant ds4_metal_args_hy4_select_batch &args,
        constant ds4_metal_hy4_select_row *desc,
        device const float *query,
        device const float *weights,
        device float *scores,
        uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row = tg.y;
    if (row >= args.rows) return;
    const ds4_metal_hy4_select_row ent = desc[row];
    const uint32_t n_pool = ent.n_pool;
    const uint32_t c0 = tg.x * 128u + (uint32_t)sg * 32u;
    if (c0 >= n_pool) return;
    device const float *pool = reinterpret_cast<device const float *>(ent.pool);
    const short2 fc = ds4_core_frag_coord(lane);
    const uint32_t r0 = (uint32_t)fc.y, r1 = r0 + 8u, fn = (uint32_t)fc.x;
    device const float *qa = query + ((uint64_t)row * args.n_head + r0) * args.head_dim;
    device const float *qb = query + ((uint64_t)row * args.n_head + r1) * args.head_dim;
    const uint32_t ca = c0 + r0, cb = c0 + r1, cc = c0 + 16u + r0, cd = c0 + 16u + r1;
    vec<float, 8> S0 = 0.0f, S1 = 0.0f;
    for (uint32_t kk = 0; kk < args.head_dim; kk += 16u) {
        const uint32_t d = kk + fn;
        const float4 xa = *(device const float4 *)(qa + d), xb = *(device const float4 *)(qb + d);
        const float4 pa = hy4_select_pool4(pool, ca, n_pool, args.head_dim, d);
        const float4 pb = hy4_select_pool4(pool, cb, n_pool, args.head_dim, d);
        const float4 pc = hy4_select_pool4(pool, cc, n_pool, args.head_dim, d);
        const float4 pd = hy4_select_pool4(pool, cd, n_pool, args.head_dim, d);
        const half4 ha = half4(xa), hb = half4(xb);
        const half4 la = half4(xa - float4(ha)), lb = half4(xb - float4(hb));
        const half4 hpa = half4(pa), hpb = half4(pb), hpc = half4(pc), hpd = half4(pd);
        const half4 lpa = half4(pa - float4(hpa)), lpb = half4(pb - float4(hpb));
        const half4 lpc = half4(pc - float4(hpc)), lpd = half4(pd - float4(hpd));
        vec<half, 8> ahi, alo, bh0, bh1, bl0, bl1;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            ahi[j] = ha[j]; ahi[4 + j] = hb[j];
            alo[j] = la[j]; alo[4 + j] = lb[j];
            bh0[j] = hpa[j]; bh0[4 + j] = hpb[j];
            bh1[j] = hpc[j]; bh1[4 + j] = hpd[j];
            bl0[j] = lpa[j]; bl0[4 + j] = lpb[j];
            bl1[j] = lpc[j]; bl1[4 + j] = lpd[j];
        }
        ds4_core_frag_mma_t<true>(S0, S1, ahi, bh0, bh1);
        ds4_core_frag_mma_t<true>(S0, S1, ahi, bl0, bl1);
        ds4_core_frag_mma_t<true>(S0, S1, alo, bh0, bh1);
    }
    const float wa = weights[(uint64_t)row * args.n_head + r0] * args.scale;
    const float wb = weights[(uint64_t)row * args.n_head + r1] * args.scale;
    float t0[4], t1[4];
    FOR_UNROLL (short j = 0; j < 4; j++) {
        t0[j] = wa * max(0.0f, S0[j]) + wb * max(0.0f, S0[4 + j]);
        t1[j] = wa * max(0.0f, S1[j]) + wb * max(0.0f, S1[4 + j]);
        t0[j] += simd_shuffle_xor(t0[j], 2); t0[j] += simd_shuffle_xor(t0[j], 4); t0[j] += simd_shuffle_xor(t0[j], 16);
        t1[j] += simd_shuffle_xor(t1[j], 2); t1[j] += simd_shuffle_xor(t1[j], 4); t1[j] += simd_shuffle_xor(t1[j], 16);
    }
    if (r0 != 0u) return;
    const uint32_t live = ent.pos0 / args.ratio;
    device float *dst = scores + (uint64_t)row * args.scores_stride;
    FOR_UNROLL (short j = 0; j < 4; j++) {
        const uint32_t c = c0 + fn + (uint32_t)j, e = c + 16u;
        if (c < n_pool) dst[c] = c < live ? t0[j] : -3.402823466e+38f;
        if (e < n_pool) dst[e] = e < live ? t1[j] : -3.402823466e+38f;
    }
}
#endif

// layer: own: HY4-Flash attends the members of the pools its indexer picked
kernel void kernel_hy4_pool_expand(
        constant ds4_metal_args_hy4_select &args,
        device const uint32_t *picked,
        device uint32_t *selected,
        uint gid [[thread_position_in_grid]]) {
    const uint32_t row = gid / args.n_pool;
    const uint32_t i = gid % args.n_pool;
    if (row >= args.rows) return;
    const uint32_t c = picked[(uint64_t)row * args.n_pool + i];
    const uint32_t tail = (args.pos0 + row) / args.ratio;
    device uint32_t *dst = selected + (uint64_t)row * (args.n_pool * args.ratio + args.ratio);
    for (uint32_t k = 0; k < args.ratio; k++)
        dst[i * args.ratio + k] = c < tail ? c * args.ratio + k : 0xffffffffu;
    if (i == 0) {
        for (uint32_t k = 0; k < args.ratio; k++)
            dst[args.n_pool * args.ratio + k] = tail * args.ratio + k;
    }
}

struct ds4_metal_args_hy4_topk {
    uint32_t rows;
    uint32_t n_comp;
    uint32_t n_top;
    uint32_t pos0;
    uint32_t ratio;
};

static inline uint hy4_topk_key(float s) {
    if (isnan(s)) return 0u;
    uint b = as_type<uint>(s);
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static inline bool hy4_topk_before(uint ka, uint ia, uint kb, uint ib) {
    return ka > kb || (ka == kb && ia < ib);
}

static inline void hy4_topk_expand_body(
        device const float *src,
        device uint32_t *dst,
        uint n_comp,
        uint n_top,
        uint pos,
        uint ratio,
        threadgroup atomic_uint *hist,
        threadgroup uint *part_a,
        threadgroup uint *part_b,
        threadgroup uint *pick,
        threadgroup uint (*xs)[512],
        threadgroup uint (*xi)[512],
        ushort tid,
        ushort lane,
        ushort sg) {
    uint prefix = 0u, want = n_top;
    for (uint pass = 0; pass < 4u; pass++) {
        const uint shift = 24u - 8u * pass;
        const uint mask = pass == 0u ? 0u : 0xffffffffu << (shift + 8u);
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint run_d = 0u, run_n = 0u;
        for (uint i = tid; i < n_comp; i += 512u) {
            const uint k = hy4_topk_key(src[i]);
            if ((k & mask) != prefix) continue;
            const uint d = (k >> shift) & 255u;
            if (run_n != 0u && d != run_d) {
                atomic_fetch_add_explicit(&hist[run_d], run_n, memory_order_relaxed);
                run_n = 0u;
            }
            run_d = d;
            run_n++;
        }
        if (run_n != 0u) atomic_fetch_add_explicit(&hist[run_d], run_n, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint h = tid < 256u ? atomic_load_explicit(&hist[255u - tid], memory_order_relaxed) : 0u;
        const uint incl = simd_prefix_inclusive_sum(h);
        if (lane == 31u) part_a[sg] = incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) {
            uint hi = incl;
            for (ushort s = 0; s < sg; s++) hi += part_a[s];
            const uint lo = hi - h;
            if (lo < want && want <= hi) {
                pick[0] = prefix | ((255u - tid) << shift);
                pick[1] = want - lo;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = pick[0];
        want = pick[1];
    }

    const uint cut = prefix, above = n_top - want;
    uint gt_base = 0u, eq_base = 0u;
    for (uint base = 0; base < n_comp && gt_base + min(eq_base, want) < n_top; base += 512u) {
        const uint i = base + tid;
        const uint k = i < n_comp ? hy4_topk_key(src[i]) : 0u;
        const uint gt = i < n_comp && k > cut ? 1u : 0u;
        const uint eq = i < n_comp && k == cut ? 1u : 0u;
        const uint gt_x = simd_prefix_exclusive_sum(gt), eq_x = simd_prefix_exclusive_sum(eq);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 31u) {
            part_a[sg] = gt_x + gt;
            part_b[sg] = eq_x + eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gb = gt_base, eb = eq_base, gtot = 0u, etot = 0u;
        for (ushort s = 0; s < 16; s++) {
            if (s < sg) {
                gb += part_a[s];
                eb += part_b[s];
            }
            gtot += part_a[s];
            etot += part_b[s];
        }
        if (gt != 0u) {
            xs[0][gb + gt_x] = k;
            xi[0][gb + gt_x] = i;
        } else if (eq != 0u && eb + eq_x < want) {
            xs[0][above + eb + eq_x] = k;
            xi[0][above + eb + eq_x] = i;
        }
        gt_base += gtot;
        eq_base += etot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sv = tid < n_top ? xs[0][tid] : 0u;
    uint iv = tid < n_top ? xi[0][tid] : 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint k = 2u; k <= 512u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint ov, oi;
            if (j >= 32u) {
                xs[buf][tid] = sv;
                xi[buf][tid] = iv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ov = xs[buf][tid ^ j];
                oi = xi[buf][tid ^ j];
                buf ^= 1u;
            } else {
                ov = simd_shuffle_xor(sv, (ushort)j);
                oi = simd_shuffle_xor(iv, (ushort)j);
            }
            const bool lo = (tid & j) == 0u;
            const uint s_lo = lo ? sv : ov, s_hi = lo ? ov : sv;
            const uint i_lo = lo ? iv : oi, i_hi = lo ? oi : iv;
            const bool hi_first = hy4_topk_before(s_hi, i_hi, s_lo, i_lo);
            const bool lo_first = hy4_topk_before(s_lo, i_lo, s_hi, i_hi);
            if ((tid & k) == 0u ? hi_first : lo_first) {
                sv = ov;
                iv = oi;
            }
        }
    }

    const uint tail = pos / ratio;
    if (tid < n_top)
        for (uint k = 0; k < ratio; k++) dst[tid * ratio + k] = iv < tail ? iv * ratio + k : 0xffffffffu;
    if (tid == 0u)
        for (uint k = 0; k < ratio; k++) dst[n_top * ratio + k] = tail * ratio + k;
}

// layer: own: HY4-Flash picks its key pools by score then pool index and attends their members
kernel void kernel_hy4_topk_expand(
        constant ds4_metal_args_hy4_topk &args,
        device const float *scores,
        device uint32_t *selected,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint part_a[16];
    threadgroup uint part_b[16];
    threadgroup uint pick[2];
    threadgroup uint xs[2][512];
    threadgroup uint xi[2][512];
    if (row >= args.rows) return;
    device const float *src = scores + (uint64_t)row * args.n_comp;
    device uint32_t *dst = selected + (uint64_t)row * (args.n_top * args.ratio + args.ratio);
    hy4_topk_expand_body(src, dst, args.n_comp, args.n_top, args.pos0 + row, args.ratio,
                         hist, part_a, part_b, pick, xs, xi, tid, lane, sg);
}

struct ds4_metal_args_hy4_topk_batch {
    uint32_t rows;
    uint32_t scores_stride;
    uint32_t sel_stride;
    uint32_t ratio;
};

struct ds4_metal_hy4_topk_row {
    uint32_t n_comp;
    uint32_t n_top;
    uint32_t pos0;
    uint32_t pad0;
};

// layer: own: HY4-Flash selects and expands heterogeneous batch sessions' top key pools in one dispatch
kernel void kernel_hy4_topk_expand_batch(
        constant ds4_metal_args_hy4_topk_batch &args,
        constant ds4_metal_hy4_topk_row *desc,
        device const float *scores,
        device uint32_t *selected,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint part_a[16];
    threadgroup uint part_b[16];
    threadgroup uint pick[2];
    threadgroup uint xs[2][512];
    threadgroup uint xi[2][512];
    if (row >= args.rows) return;
    const ds4_metal_hy4_topk_row ent = desc[row];
    device const float *src = scores + (uint64_t)row * args.scores_stride;
    device uint32_t *dst = selected + (uint64_t)row * args.sel_stride;
    hy4_topk_expand_body(src, dst, ent.n_comp, ent.n_top, ent.pos0, args.ratio,
                         hist, part_a, part_b, pick, xs, xi, tid, lane, sg);
}

struct ds4_metal_args_hy4_engram_apply {
    uint32_t rows;
    uint32_t n_embd;
    uint32_t n_hc;
    float eps;
};

struct ds4_metal_args_hy4_engram_gather {
    uint64_t table_rows;
    uint32_t cols;
    uint32_t rows;
    uint32_t head_dim;
    uint32_t byte_bias;
};

// layer: own: HY4-Flash gathers its E4M3FN Engram rows from the resident table on the GPU, flagging OOB or NaN codes
kernel void kernel_hy4_engram_gather(
        constant ds4_metal_args_hy4_engram_gather &args,
        device const uint32_t *ids,
        device const uchar *table,
        device float *out,
        device atomic_uint *bad,
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 ntg [[threads_per_threadgroup]]) {
    const uint32_t col = tg.x;
    const uint32_t r = tg.y;
    if (col >= args.cols || r >= args.rows) return;
    const uint64_t slot = (uint64_t)r * args.cols + col;
    const uint32_t id = ids[slot];
    if ((uint64_t)id >= args.table_rows) {
        if (tid == 0u) atomic_store_explicit(bad, 1u, memory_order_relaxed);
        return;
    }
    device const uchar *src = table + (uint64_t)args.byte_bias + (uint64_t)id * args.head_dim;
    device float *dst = out + slot * args.head_dim;
    bool finite = true;
    for (uint32_t i = tid; i < args.head_dim; i += ntg.x) {
        const uint32_t code = (uint32_t)src[i];
        if ((code & 0x7fu) == 0x7fu) {
            finite = false;
            dst[i] = 0.0f;
            continue;
        }
        const uint32_t sign = (code & 0x80u) << 24;
        const uint32_t e = (code >> 3) & 15u;
        const uint32_t m = code & 7u;
        uint32_t bits;
        if (e != 0u) {
            bits = sign | ((e + 120u) << 23) | (m << 20);
        } else if (m == 0u) {
            bits = sign;
        } else {
            const uint32_t shift = clz(m) - 29u;
            bits = sign | ((120u - shift) << 23) | (((m << shift) & 3u) << 21);
        }
        dst[i] = as_type<float>(bits);
    }
    if (!finite) atomic_store_explicit(bad, 1u, memory_order_relaxed);
}

struct ds4_metal_args_hy4_engram_lookup {
    uint32_t rows;
    uint32_t cols;
    uint32_t head_dim;
    float eps;
};

// layer: own: HY4-Flash norms each looked-up Engram row under its own head weight
kernel void kernel_hy4_engram_lookup(
        constant ds4_metal_args_hy4_engram_lookup &args,
        device const float *rows_in,
        device const float *lookup_norm,
        device const float *valid,
        device float *out,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint32_t col = tgpig.x, r = tgpig.y;
    if (r >= args.rows || col >= args.cols) return;
    const uint32_t D = args.head_dim;
    const uint64_t base = ((uint64_t)r * args.cols + col) * D;
    const device float *row = rows_in + base;
    device float *dst = out + base;
    const float is_valid = valid[(uint64_t)r * args.cols + col];
    if (is_valid == 0.0f) {
        for (uint32_t d = lane; d < D; d += 32u) dst[d] = 0.0f;
        return;
    }
    const device float *ln = lookup_norm + (uint64_t)col * D;
    float sum = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) {
        const float v = row[d];
        sum += v * v;
    }
    sum = simd_sum(sum);
    const float rms = rsqrt(sum / (float)D + args.eps);
    for (uint32_t d = lane; d < D; d += 32u) {
        dst[d] = row[d] * rms * ln[d];
    }
}

struct ds4_metal_args_hy4_engram_gate {
    uint32_t rows;
    uint32_t n_embd;
    uint32_t n_hc;
    float eps;
    float inv_sqrt_embd;
};

// layer: own: HY4-Flash's Engram gate is sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
kernel void kernel_hy4_engram_gate(
        constant ds4_metal_args_hy4_engram_gate &args,
        device const float *x,
        device const float *kv,
        device const float *gate_w,
        device float *gate,
        uint tid [[thread_index_in_threadgroup]],
        uint2 ntg [[threads_per_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint nsg [[simdgroups_per_threadgroup]],
        uint2 tgpig [[threadgroup_position_in_grid]]) {
    threadgroup float red[3][8];
    const uint32_t h = tgpig.x;
    const uint32_t r = tgpig.y;
    if (r >= args.rows || h >= args.n_hc) return;
    const uint32_t E = args.n_embd, nt = ntg.x;
    const device float *xv = x + (uint64_t)r * args.n_hc * E + (uint64_t)h * E;
    const device float *kvh = kv + (uint64_t)r * (args.n_hc + 1u) * E + (uint64_t)h * E;
    const device float *gw = gate_w + (uint64_t)h * E;
    if ((E & 3u) == 0u && E <= 16u * nt) {
        const uint32_t E4 = E >> 2;
        const device float4 *x4 = (const device float4 *)xv;
        const device float4 *k4 = (const device float4 *)kvh;
        const device float4 *g4 = (const device float4 *)gw;
        float4 vx[4], vk[4];
        float sx = 0.0f, sk = 0.0f;
        uint32_t idx = 0u;
        for (uint32_t e = tid; e < E4; e += nt, idx++) {
            const float4 xa = x4[e], ka = k4[e];
            vx[idx] = xa;
            vk[idx] = ka;
            sx += dot(xa, xa);
            sk += dot(ka, ka);
        }
        sx = simd_sum(sx);
        sk = simd_sum(sk);
        if (lane == 0) { red[0][sg] = sx; red[1][sg] = sk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sx = 0.0f;
        sk = 0.0f;
        for (uint32_t i = 0; i < nsg; i++) { sx += red[0][i]; sk += red[1][i]; }
        const float rx = rsqrt(sx / (float)E + args.eps);
        const float rk = rsqrt(sk / (float)E + args.eps);
        const float rxk = rx * rk;
        float dp = 0.0f;
        idx = 0u;
        for (uint32_t e = tid; e < E4; e += nt, idx++) dp += dot((vx[idx] * vk[idx]) * rxk, g4[e]);
        dp = simd_sum(dp);
        if (lane == 0) red[2][sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid != 0) return;
        dp = 0.0f;
        for (uint32_t i = 0; i < nsg; i++) dp += red[2][i];
        dp *= args.inv_sqrt_embd;
        const float mag = sqrt(fmax(fabs(dp), 1e-6f));
        gate[(uint64_t)r * args.n_hc + h] = 1.0f / (1.0f + exp(-copysign(mag, dp)));
        return;
    }
    float sx = 0.0f, sk = 0.0f;
    for (uint32_t e = tid; e < E; e += nt) { sx += xv[e] * xv[e]; sk += kvh[e] * kvh[e]; }
    sx = simd_sum(sx);
    sk = simd_sum(sk);
    if (lane == 0) { red[0][sg] = sx; red[1][sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sx = 0.0f;
    sk = 0.0f;
    for (uint32_t i = 0; i < nsg; i++) { sx += red[0][i]; sk += red[1][i]; }
    const float rx = rsqrt(sx / (float)E + args.eps);
    const float rk = rsqrt(sk / (float)E + args.eps);
    float dot = 0.0f;
    for (uint32_t e = tid; e < E; e += nt)
        dot += xv[e] * rx * kvh[e] * rk * gw[e];
    dot = simd_sum(dot);
    if (lane == 0) red[2][sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    dot = 0.0f;
    for (uint32_t i = 0; i < nsg; i++) dot += red[2][i];
    dot *= args.inv_sqrt_embd;
    const float mag = sqrt(fmax(fabs(dot), 1e-6f));
    gate[(uint64_t)r * args.n_hc + h] = 1.0f / (1.0f + exp(-copysign(mag, dot)));
}

struct ds4_metal_args_hy4_engram_delta {
    uint32_t rows;
    uint32_t n_embd;
    uint32_t n_hc;
    float eps;
};

// layer: own: HY4-Flash adds the Engram value to all four streams
kernel void kernel_hy4_engram_delta(
        constant ds4_metal_args_hy4_engram_delta &args,
        device const float *kv,
        device const float *pre_gamma,
        device const float *hc_scale,
        device const float *gate,
        device const float *any_valid,
        device float *hc,
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint nsg [[simdgroups_per_threadgroup]],
        uint2 ntg [[threads_per_threadgroup]],
        uint2 tgpig [[threadgroup_position_in_grid]]) {
    threadgroup float red[32];
    const uint32_t r = tgpig.x;
    if (r >= args.rows) return;
    const float mask = any_valid[r] > 0.0f ? 1.0f : 0.0f;
    if (mask == 0.0f) return;
    const uint32_t E = args.n_embd, nt = ntg.x;
    const device float *value = kv + (uint64_t)r * (args.n_hc + 1u) * E + (uint64_t)args.n_hc * E;
    if ((E & 3u) == 0u && E <= 16u * nt && args.n_hc <= 4u) {
        const uint32_t E4 = E >> 2;
        const device float4 *v4 = (const device float4 *)value;
        const device float4 *pg4 = (const device float4 *)pre_gamma;
        const device float4 *hs4 = (const device float4 *)hc_scale;
        device float4 *out4 = (device float4 *)(hc + (uint64_t)r * args.n_hc * E);
        float4 vv[4];
        float sum = 0.0f;
        uint32_t idx = 0u;
        for (uint32_t i = tid; i < E4; i += nt, idx++) {
            const float4 vi = v4[i];
            vv[idx] = vi;
            sum += dot(vi, vi);
        }
        sum = simd_sum(sum);
        if (lane == 0) red[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = 0.0f;
        for (uint32_t i = 0; i < nsg; i++) sum += red[i];
        const float rms = rsqrt(sum / (float)E + args.eps);
        float gv[4];
        for (uint32_t s = 0; s < args.n_hc; s++) gv[s] = gate[(uint64_t)r * args.n_hc + s];
        idx = 0u;
        for (uint32_t e = tid; e < E4; e += nt, idx++) {
            const float4 signal = vv[idx] * rms * pg4[e];
            for (uint32_t s = 0; s < args.n_hc; s++) {
                const uint64_t se = (uint64_t)s * E4 + e;
                out4[se] = fma(signal, float4(gv[s]) + hs4[se], out4[se]);
            }
        }
        return;
    }
    float sum = 0.0f;
    for (uint32_t i = tid; i < E; i += nt) sum += value[i] * value[i];
    sum = simd_sum(sum);
    if (lane == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint32_t i = 0; i < nsg; i++) sum += red[i];
    const float rms = rsqrt(sum / (float)E + args.eps);
    device float *out = hc + (uint64_t)r * args.n_hc * E;
    for (uint32_t e = tid; e < E; e += nt) {
        const float signal = value[e] * rms * pre_gamma[e];
        for (uint32_t s = 0; s < args.n_hc; s++) {
            const float scale = gate[(uint64_t)r * args.n_hc + s] + hc_scale[(uint64_t)s * E + e];
            out[(uint64_t)s * E + e] += signal * scale * mask;
        }
    }
}


// layer: own: HY4-Flash's KV row is a 512-wide latent plus 64 rotary values
struct ds4_metal_args_hy4_kv_norm {
    uint32_t rows;
    uint32_t latent;
    uint32_t rot;
    int32_t n;
    float eps;
};

// layer: own: HY4-Flash's KV row is a 512-wide latent plus 64 rotary values, the latent normed as it leaves
kernel void kernel_hy4_kv_norm(
        constant ds4_metal_args_hy4_kv_norm &args,
        device const float *kv,
        device const float4 *w,
        device float *latent,
        device float *rot,
        threadgroup float *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    const uint32_t row = tgpig.x, total = args.latent + args.rot;
    device const float4 *x = (device const float4 *)(kv + (uint64_t)row * total);
    const int n4 = args.n / 4;
    float sumf = 0.0f;
    for (int i = tpitg.x; i < n4; i += ntg.x) sumf += dot(x[i], x[i]);
    const float scale = hy4_rms_scale(sumf, shmem, sgitg, tiisg, args.n, args.eps);
    device float4 *y = (device float4 *)(latent + (uint64_t)row * args.latent);
    for (int i = tpitg.x; i < n4; i += ntg.x) y[i] = (x[i] * scale) * w[i];
    for (uint32_t i = tpitg.x; i < args.rot; i += ntg.x)
        rot[(uint64_t)row * args.rot + i] = kv[(uint64_t)row * total + args.latent + i];
}

// layer: own: HY4-Flash keeps one latent ring and one rotary ring per layer
struct ds4_metal_args_hy4_store {
    uint32_t rows;
    uint32_t latent;
    uint32_t rot;
    uint32_t ring;
    uint32_t pos0;
};

// layer: own: HY4-Flash keeps its own ring of latent and rotary rows
template <typename KT>
kernel void kernel_hy4_kv_store_impl(
        constant ds4_metal_args_hy4_store &args,
        device const float *latent,
        device const float *rot,
        device KT *ring_latent,
        device KT *ring_rot,
        uint gid [[thread_position_in_grid]]) {
    const uint32_t width = args.latent + args.rot;
    const uint32_t row = gid / width;
    const uint32_t i = gid % width;
    if (row >= args.rows) return;
    const uint32_t slot = (args.pos0 + row) % args.ring;
    if (i < args.latent)
        ring_latent[(uint64_t)slot * args.latent + i] =
            KT(latent[(uint64_t)row * args.latent + i]);
    else
        ring_rot[(uint64_t)slot * args.rot + (i - args.latent)] =
            KT(rot[(uint64_t)row * args.rot + (i - args.latent)]);
}

typedef decltype(kernel_hy4_kv_store_impl<float>) kernel_hy4_kv_store_t;

template [[host_name("kernel_hy4_kv_store")]] kernel kernel_hy4_kv_store_t kernel_hy4_kv_store_impl<float>;

typedef decltype(kernel_hy4_kv_store_impl<half>) kernel_hy4_kv_store_h_t;

template [[host_name("kernel_hy4_kv_store_h")]] kernel kernel_hy4_kv_store_h_t kernel_hy4_kv_store_impl<half>;

// layer: own: HY4-Flash norms its KV latent, ropes its rotary values and stores both rows in one pass
template <typename KT>
static inline void hy4_kv_fold_one(
        uint32_t latent_w,
        uint32_t rot_w,
        uint32_t ring,
        uint32_t pos,
        constant ds4_metal_args_core_rope_affine_pair &rope,
        uint32_t rope_pos,
        device const float *kv,
        device const float4 *w,
        device float *latent,
        device float *rot,
        device KT *ring_latent,
        device KT *ring_rot,
        float eps,
        threadgroup float *shmem,
        uint32_t row,
        uint tid,
        uint nth,
        ushort sgitg,
        ushort tiisg) {
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    const uint32_t total = latent_w + rot_w;
    const uint32_t slot = pos % ring;
    device const float *src = kv + (uint64_t)row * total;
    device const float4 *x = (device const float4 *)src;
    const int n4 = (int)(latent_w / 4u);
    float sumf = 0.0f;
    for (int i = (int)tid; i < n4; i += (int)nth) sumf += dot(x[i], x[i]);
    const float scale = hy4_rms_scale(sumf, shmem, sgitg, tiisg, (int32_t)latent_w, eps);
    device float4 *y = (device float4 *)(latent + (uint64_t)row * latent_w);
    device KT *rl = ring_latent + (uint64_t)slot * latent_w;
    for (int i = (int)tid; i < n4; i += (int)nth) {
        const float4 v = (x[i] * scale) * w[i];
        y[i] = v;
        for (uint32_t k = 0; k < 4u; k++) rl[4u * (uint32_t)i + k] = KT(v[k]);
    }
    device float *r = rot + (uint64_t)row * rot_w;
    ds4_rope_tail_pair_affine_row(rope, (device const char *)(src + latent_w), (device char *)r,
                                  rope.head_dim - rope.n_dims, rope_pos, tid, nth);
    threadgroup_barrier(mem_flags::mem_device);
    device KT *rr = ring_rot + (uint64_t)slot * rot_w;
    for (uint32_t i = tid; i < rot_w; i += nth) rr[i] = KT(r[i]);
}

// layer: own: HY4-Flash norms its KV latent, ropes its rotary values and stores both rows in one pass
template <typename KT>
static inline void hy4_kv_fold_row(
        constant ds4_metal_args_hy4_store &args,
        constant ds4_metal_args_core_rope_affine_pair &rope,
        device const float *kv,
        device const float4 *w,
        device float *latent,
        device float *rot,
        device KT *ring_latent,
        device KT *ring_rot,
        float eps,
        threadgroup float *shmem,
        uint32_t row,
        uint tid,
        uint nth,
        ushort sgitg,
        ushort tiisg) {
    hy4_kv_fold_one<KT>(args.latent, args.rot, args.ring, args.pos0 + row, rope, rope.pos0 + row * rope.pos_step,
                        kv, w, latent, rot, ring_latent, ring_rot, eps, shmem, row, tid, nth, sgitg, tiisg);
}

// layer: own: HY4-Flash norms its KV latent, ropes its rotary values and stores both rows in one pass
template <typename KT>
kernel void kernel_hy4_kv_fold_impl(
        constant ds4_metal_args_hy4_store &args,
        constant ds4_metal_args_core_rope_affine_pair &rope,
        device const float *kv,
        device const float4 *w,
        device float *latent,
        device float *rot,
        device KT *ring_latent,
        device KT *ring_rot,
        constant float &eps,
        threadgroup float *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    hy4_kv_fold_row<KT>(args, rope, kv, w, latent, rot, ring_latent, ring_rot, eps, shmem, tgpig.x, tpitg.x, ntg.x,
                        sgitg, tiisg);
}

typedef decltype(kernel_hy4_kv_fold_impl<float>) kernel_hy4_kv_fold_t;

template [[host_name("kernel_hy4_kv_fold")]] kernel kernel_hy4_kv_fold_t kernel_hy4_kv_fold_impl<float>;

typedef decltype(kernel_hy4_kv_fold_impl<half>) kernel_hy4_kv_fold_h_t;

template [[host_name("kernel_hy4_kv_fold_h")]] kernel kernel_hy4_kv_fold_h_t kernel_hy4_kv_fold_impl<half>;

struct ds4_metal_hy4_kv_fold_row {
    uint64_t ring_latent;
    uint64_t ring_rot;
    uint32_t ring;
    uint32_t pos0;
    uint32_t rope_pos0;
    uint32_t pad0;
};

// layer: own: HY4-Flash norms, ropes and stores each batch session's KV row into its own ring in one dispatch
template <typename KT>
kernel void kernel_hy4_kv_fold_batch_impl(
        constant ds4_metal_args_hy4_store &args,
        constant ds4_metal_args_core_rope_affine_pair &rope,
        constant ds4_metal_hy4_kv_fold_row *desc,
        device const float *kv,
        device const float4 *w,
        device float *latent,
        device float *rot,
        constant float &eps,
        threadgroup float *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint32_t row = tgpig.x;
    if (row >= args.rows) return;
    const ds4_metal_hy4_kv_fold_row ent = desc[row];
    device KT *ring_latent = reinterpret_cast<device KT *>(ent.ring_latent);
    device KT *ring_rot = reinterpret_cast<device KT *>(ent.ring_rot);
    hy4_kv_fold_one<KT>(args.latent, args.rot, ent.ring, ent.pos0, rope, ent.rope_pos0, kv, w, latent, rot,
                        ring_latent, ring_rot, eps, shmem, row, tpitg.x, ntg.x, sgitg, tiisg);
}

typedef decltype(kernel_hy4_kv_fold_batch_impl<float>) kernel_hy4_kv_fold_batch_t;

template [[host_name("kernel_hy4_kv_fold_batch")]] kernel kernel_hy4_kv_fold_batch_t
    kernel_hy4_kv_fold_batch_impl<float>;

typedef decltype(kernel_hy4_kv_fold_batch_impl<half>) kernel_hy4_kv_fold_batch_h_t;

template [[host_name("kernel_hy4_kv_fold_batch_h")]] kernel kernel_hy4_kv_fold_batch_h_t
    kernel_hy4_kv_fold_batch_impl<half>;

// layer: own: HY4-Flash's q_b matvec carries the KV fold as one more threadgroup a row, the fold's own thread count
template <typename KT>
kernel void kernel_hy4_qb_kv_fold_impl(
        constant ds4_metal_args_mul_mv &mv [[buffer(0)]],
        device const char *src0 [[buffer(1)]],
        device const char *src1 [[buffer(2)]],
        device char *dst [[buffer(3)]],
        constant ds4_metal_args_hy4_store &args [[buffer(4)]],
        constant ds4_metal_args_core_rope_affine_pair &rope [[buffer(5)]],
        device const float *kv [[buffer(6)]],
        device const float4 *w [[buffer(7)]],
        device float *latent [[buffer(8)]],
        device float *rot [[buffer(9)]],
        device KT *ring_latent [[buffer(10)]],
        device KT *ring_rot [[buffer(11)]],
        constant float &eps [[buffer(12)]],
        threadgroup char *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint groups = ((uint)mv.ne01 + N_R0_Q8_0 - 1u) / N_R0_Q8_0;
    if (tgpig.x < groups) {
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(mv, src0, src1, dst, shmem, tgpig,
                                                                                 tiisg, sgitg);
        return;
    }
    hy4_kv_fold_row<KT>(args, rope, kv, w, latent, rot, ring_latent, ring_rot, eps, (threadgroup float *)shmem,
                        tgpig.x - groups, (uint)sgitg * 32u + tiisg, (uint)ntg.x * ntg.y, sgitg, tiisg);
}

// layer: own: HY4-Flash's q_b and indexer q_b join carries the KV fold as one more threadgroup a row
template <typename KT>
kernel void kernel_hy4_qb_join_kv_fold_impl(
        constant ds4_core_args_mv_join4 &join [[buffer(0)]],
        constant ds4_metal_args_mul_mv &a0 [[buffer(1)]], constant ds4_metal_args_mul_mv &a1 [[buffer(2)]],
        constant ds4_metal_args_mul_mv &a2 [[buffer(3)]], constant ds4_metal_args_mul_mv &a3 [[buffer(4)]],
        device const char *w0 [[buffer(5)]], device const char *w1 [[buffer(6)]],
        device const char *w2 [[buffer(7)]], device const char *w3 [[buffer(8)]],
        device const char *x0 [[buffer(9)]], device const char *x1 [[buffer(10)]],
        device const char *x2 [[buffer(11)]], device const char *x3 [[buffer(12)]],
        device char *o0 [[buffer(13)]], device char *o1 [[buffer(14)]],
        device char *o2 [[buffer(15)]], device char *o3 [[buffer(16)]],
        constant ds4_metal_args_hy4_store &args [[buffer(17)]],
        constant ds4_metal_args_core_rope_affine_pair &rope [[buffer(18)]],
        device const float *kv [[buffer(19)]],
        device const float4 *w [[buffer(20)]],
        device float *latent [[buffer(21)]],
        device float *rot [[buffer(22)]],
        device KT *ring_latent [[buffer(23)]],
        device KT *ring_rot [[buffer(24)]],
        constant float &eps [[buffer(25)]],
        threadgroup char *shared [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint at = group.x;
    if (at >= join.end[3]) {
        hy4_kv_fold_row<KT>(args, rope, kv, w, latent, rot, ring_latent, ring_rot, eps, (threadgroup float *)shared,
                            at - join.end[3], (uint)sg * 32u + lane, (uint)ntg.x * ntg.y, sg, lane);
        return;
    }
    const uint which = (at >= join.end[0] ? 1u : 0u) + (at >= join.end[1] ? 1u : 0u) + (at >= join.end[2] ? 1u : 0u);
    ds4_metal_args_mul_mv margs = a0;
    device const char *wq = w0;
    device const char *x = x0;
    device char *o = o0;
    if (which == 1u) { margs = a1; wq = w1; x = x1; o = o1; }
    else if (which == 2u) { margs = a2; wq = w2; x = x2; o = o2; }
    else if (which == 3u) { margs = a3; wq = w3; x = x3; o = o3; }
    const uint3 own = uint3(which ? at - join.end[which - 1u] : at, 0u, 0u);
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, ds4_metal_args_mul_mv>(margs, wq, x, o, shared, own, lane, sg);
}

typedef decltype(kernel_hy4_qb_kv_fold_impl<float>) kernel_hy4_qb_kv_fold_r2_t;
template [[host_name("kernel_hy4_qb_kv_fold_r2")]] kernel kernel_hy4_qb_kv_fold_r2_t
    kernel_hy4_qb_kv_fold_impl<float>;
typedef decltype(kernel_hy4_qb_kv_fold_impl<half>) kernel_hy4_qb_kv_fold_r2_h_t;
template [[host_name("kernel_hy4_qb_kv_fold_r2_h")]] kernel kernel_hy4_qb_kv_fold_r2_h_t
    kernel_hy4_qb_kv_fold_impl<half>;
typedef decltype(kernel_hy4_qb_join_kv_fold_impl<float>) kernel_hy4_qb_join_kv_fold_r2_t;
template [[host_name("kernel_hy4_qb_join_kv_fold_r2")]] kernel kernel_hy4_qb_join_kv_fold_r2_t
    kernel_hy4_qb_join_kv_fold_impl<float>;
typedef decltype(kernel_hy4_qb_join_kv_fold_impl<half>) kernel_hy4_qb_join_kv_fold_r2_h_t;
template [[host_name("kernel_hy4_qb_join_kv_fold_r2_h")]] kernel kernel_hy4_qb_join_kv_fold_r2_h_t
    kernel_hy4_qb_join_kv_fold_impl<half>;

// layer: own: HY4-Flash's k_b row dot carries q's rope as one more threadgroup a head; the dot reads only q's first 192 values of a head, the rope only its last 64
kernel void kernel_hy4_rowdot_q_rope(
        constant ds4_metal_args_core_head_rowdot &args [[buffer(0)]],
        device const char *weight [[buffer(1)]],
        device const char *q [[buffer(2)]],
        device char *qk_low [[buffer(3)]],
        constant ds4_metal_args_core_rope_affine_pair &rope [[buffer(4)]],
        device char *qr [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint jgroups = (args.kv_lora_dim + 2u * ntg_u.y - 1u) / (2u * ntg_u.y);
    if (tgpig.y < jgroups) {
        core_head_rowdot_sg_q8_0_at(args, weight, q, qk_low, tgpig.x, tgpig.y, tgpig.z, ntg_u.y, lane, sg);
        return;
    }
    device char *base = qr + (uint64_t)tgpig.z * rope.token_bytes + (uint64_t)tgpig.x * rope.row_bytes;
    ds4_rope_tail_pair_affine_row(rope, base, base, rope.head_dim - rope.n_dims, rope.pos0 + tgpig.z * rope.pos_step,
                                  (uint)sg * 32u + lane, (uint)ntg_u.x * ntg_u.y);
}

// layer: own: HY4-Flash's v_b row dot gates each output by its own sigmoid as it writes it, so the gate needs no dispatch
kernel void kernel_hy4_rowdot_gate(
        constant ds4_metal_args_core_head_rowdot &args [[buffer(0)]],
        device const char *weight [[buffer(1)]],
        device const char *x [[buffer(2)]],
        device char *out [[buffer(3)]],
        device const float *gate [[buffer(4)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    core_head_rowdot_sg_q8_0_at(args, weight, x, out, tgpig.x, tgpig.y, tgpig.z, ntg_u.y, lane, sg, gate);
}

// layer: own: HY4-Flash's v_b row dot reads its Q8_0 head weights once across up to eight rows and gates each output by its sigmoid
template <uint R>
kernel void kernel_hy4_rowdot_gate_rows_impl(
        constant ds4_metal_args_core_head_rowdot &args [[buffer(0)]],
        device const char *weight [[buffer(1)]],
        device const char *x [[buffer(2)]],
        device char *out [[buffer(3)]],
        device const float *gate [[buffer(4)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg_u [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    core_head_rowdot_sg_q8_0_rows_at<R>(args, weight, x, out, tgpig.x, tgpig.y, tgpig.z * R, ntg_u.y, lane, sg, gate);
}

typedef decltype(kernel_hy4_rowdot_gate_rows_impl<2u>) kernel_hy4_rowdot_gate_rows_t;
template [[host_name("kernel_hy4_rowdot_gate_t2")]] kernel kernel_hy4_rowdot_gate_rows_t kernel_hy4_rowdot_gate_rows_impl<2u>;
template [[host_name("kernel_hy4_rowdot_gate_t3")]] kernel kernel_hy4_rowdot_gate_rows_t kernel_hy4_rowdot_gate_rows_impl<3u>;
template [[host_name("kernel_hy4_rowdot_gate_t4")]] kernel kernel_hy4_rowdot_gate_rows_t kernel_hy4_rowdot_gate_rows_impl<4u>;
template [[host_name("kernel_hy4_rowdot_gate_t5")]] kernel kernel_hy4_rowdot_gate_rows_t kernel_hy4_rowdot_gate_rows_impl<5u>;
template [[host_name("kernel_hy4_rowdot_gate_t6")]] kernel kernel_hy4_rowdot_gate_rows_t kernel_hy4_rowdot_gate_rows_impl<6u>;
template [[host_name("kernel_hy4_rowdot_gate_t7")]] kernel kernel_hy4_rowdot_gate_rows_t kernel_hy4_rowdot_gate_rows_impl<7u>;
template [[host_name("kernel_hy4_rowdot_gate_t8")]] kernel kernel_hy4_rowdot_gate_rows_t kernel_hy4_rowdot_gate_rows_impl<8u>;

// layer: own: HY4-Flash gates each attention output element by its own sigmoid
struct ds4_metal_args_hy4_gate {
    uint32_t rows;
    uint32_t n_head;
    uint32_t width;
    uint32_t vec4;
};
// layer: own: HY4-Flash gates each attention output element by its own sigmoid
kernel void kernel_hy4_gate_mul(
        constant ds4_metal_args_hy4_gate &args,
        device const float *gate,
        device float *heads,
        uint gid [[thread_position_in_grid]]) {
    const uint64_t total = (uint64_t)args.rows * args.n_head * args.width;
    if (args.vec4) {
        const uint64_t n4 = total >> 2;
        if ((uint64_t)gid >= n4) return;
        const float4 g = ((device const float4 *)gate)[gid];
        const float4 s = float4(1.0f / (1.0f + exp(-g.x)), 1.0f / (1.0f + exp(-g.y)),
                                1.0f / (1.0f + exp(-g.z)), 1.0f / (1.0f + exp(-g.w)));
        ((device float4 *)heads)[gid] *= s;
        return;
    }
    const uint64_t i = (uint64_t)gid;
    if (i >= total) return;
    heads[i] *= 1.0f / (1.0f + exp(-gate[i]));
}

// layer: own: HY4-Flash applies per-session tail RoPE across heterogeneous batch rows in one dispatch
kernel void kernel_hy4_rope_tail_batch(
        constant ds4_metal_args_core_rope_affine_pair &rope [[buffer(0)]],
        constant uint32_t *row_pos [[buffer(1)]],
        device char *x [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const int n_nope = rope.head_dim - rope.n_dims;
    if (n_nope < 0) return;
    device char *base = x + (uint64_t)tgpig.y * rope.token_bytes + (uint64_t)tgpig.x * rope.row_bytes;
    ds4_rope_tail_pair_affine_row(rope, base, base, n_nope, row_pos[tgpig.y], tid, ntg.x);
}

#ifdef DS4_METAL_HAS_TENSOR
// layer: own: HY4-Flash projects its per-head v_b on the tensor units and fuses the attention sigmoid gate on store
template <int BM>
kernel void kernel_hy4_head_mm_staged_q8_0_gate_impl(
        constant ds4_metal_args_mul_mm &args [[buffer(0)]],
        device const char *srcA [[buffer(1)]],
        device const char *srcB [[buffer(2)]],
        device char *dst [[buffer(3)]],
        device const char *gate [[buffer(4)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BN = 64;
    constexpr int BK = BM == 16 ? 32 : 64;
    constexpr int BKP = BK + 8;
    constexpr int SM = 16;
    constexpr int WN = BM >= 64 ? 1 : 2;
    constexpr int SN = BN / WN;
    constexpr int NC = BK / 16;
    constexpr int TILE = BN * BKP;
    constexpr short nl = 2;
    threadgroup half Ws[2 * TILE];

    const int im = (int)tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;
    const int r1 = tgpig.x * BM;
    const int r0 = tgpig.y * BN;
    const int k1 = args.ne00;
    const uint64_t offset0 = (i12 / args.r2) * args.nb02 + (i13 / args.r3) * args.nb03;

    const int M = args.ne0;
    const int lrow = tiitg / NC;
    const int lc16 = tiitg % NC;
    const bool w0_ok = r0 + lrow < M;
    const bool w1_ok = r0 + lrow + 32 < M;
    device const block_q8_0 *wl0 = (device const block_q8_0 *)(srcA + offset0 + args.nb01 * (uint64_t)min(r0 + lrow, M - 1));
    device const block_q8_0 *wl1 = (device const block_q8_0 *)(srcA + offset0 + args.nb01 * (uint64_t)min(r0 + lrow + 32, M - 1));
    const int wd0 = lrow * BKP + lc16 * 16;
    const int wd1 = (lrow + 32) * BKP + lc16 * 16;
    ds4_core_stage_q8_0 st0, st1;

    const int ntok = args.ne1;
    const int sm = SM * ((int)sgitg / WN);
    const int sn = SN * ((int)sgitg % WN);
    const int rows = min(SM, ntok - r1 - sm);
    const short2 fc = ds4_core_frag_coord(lane);
    const int ldx = (int)(args.nb11 / sizeof(half));
    device const half *xb = (device const half *)(srcB + args.nb12 * i12 + args.nb13 * i13);
    const int t0 = min(r1 + sm + fc.y, ntok - 1);
    const int t1 = min(r1 + sm + fc.y + 8, ntok - 1);
    device const half *x0 = xb + (uint64_t)t0 * ldx + fc.x;
    device const half *x1 = xb + (uint64_t)t1 * ldx + fc.x;

    vec<float, 8> acc[SN / 16];
    FOR_UNROLL (short j = 0; j < SN / 16; j++) acc[j] = 0.0f;
    vec<half, 4> a_cur[NC][2];
    vec<half, 4> a_next[NC][2];

    {
        const int kp = lc16 * 16;
        threadgroup half4 *d0 = (threadgroup half4 *)(Ws + wd0);
        if (w0_ok) {
            st0.fetch(wl0 + kp / (16 * nl), (kp / 16) % nl);
            st0.store(d0);
        } else {
            FOR_UNROLL (short q = 0; q < 4; q++) d0[q] = half4(0);
        }
        threadgroup half4 *d1 = (threadgroup half4 *)(Ws + wd1);
        if (w1_ok) {
            st1.fetch(wl1 + kp / (16 * nl), (kp / 16) % nl);
            st1.store(d1);
        } else {
            FOR_UNROLL (short q = 0; q < 4; q++) d1[q] = half4(0);
        }
    }
    if (rows > 0) {
        FOR_UNROLL (short s = 0; s < NC; s++) {
            a_cur[s][0] = *(device const half4 *)(x0 + s * 16);
            a_cur[s][1] = *(device const half4 *)(x1 + s * 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0, it = 0; k < k1; k += BK, it++) {
        const bool more = k + BK < k1;
        if (more) {
            const int kp = k + BK + lc16 * 16;
            if (w0_ok) st0.fetch(wl0 + kp / (16 * nl), (kp / 16) % nl);
            if (w1_ok) st1.fetch(wl1 + kp / (16 * nl), (kp / 16) % nl);
        }
        if (rows > 0) {
            const int kn = more ? k + BK : k;
            FOR_UNROLL (short s = 0; s < NC; s++) {
                a_next[s][0] = *(device const half4 *)(x0 + kn + s * 16);
                a_next[s][1] = *(device const half4 *)(x1 + kn + s * 16);
            }
            threadgroup const half *ws = Ws + (it & 1) * TILE + (sn + fc.y) * BKP + fc.x;
            FOR_UNROLL (short s = 0; s < NC; s++) {
                vec<half, 8> a;
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    a[c]     = a_cur[s][0][c];
                    a[4 + c] = a_cur[s][1][c];
                }
                FOR_UNROLL (short j = 0; j < SN / 16; j += 2) {
                    threadgroup const half *p0 = ws + (j * 16) * BKP + s * 16;
                    threadgroup const half *p1 = p0 + 16 * BKP;
                    vec<half, 8> b0, b1;
                    FOR_UNROLL (short c = 0; c < 4; c++) {
                        b0[c]     = p0[c];
                        b0[4 + c] = p0[8 * BKP + c];
                        b1[c]     = p1[c];
                        b1[4 + c] = p1[8 * BKP + c];
                    }
                    ds4_core_frag_mma(acc[j], acc[j + 1], a, b0, b1);
                }
            }
            FOR_UNROLL (short s = 0; s < NC; s++) {
                a_cur[s][0] = a_next[s][0];
                a_cur[s][1] = a_next[s][1];
            }
        }
        if (more) {
            threadgroup half *wn = Ws + ((it + 1) & 1) * TILE;
            threadgroup half4 *d0 = (threadgroup half4 *)(wn + wd0);
            if (w0_ok) st0.store(d0);
            else { FOR_UNROLL (short q = 0; q < 4; q++) d0[q] = half4(0); }
            threadgroup half4 *d1 = (threadgroup half4 *)(wn + wd1);
            if (w1_ok) st1.store(d1);
            else { FOR_UNROLL (short q = 0; q < 4; q++) d1[q] = half4(0); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rows <= 0) return;
    const uint64_t batch_off = args.dst_nb1 ? (uint64_t)im * args.dst_nb2 : (uint64_t)im * ntok * M;
    const uint64_t ldd = args.dst_nb1 ? args.dst_nb1 : (uint64_t)M;
    const bool row0 = fc.y < rows;
    const bool row1 = fc.y + 8 < rows;
    const int col_base = r0 + sn + fc.x;
    const uint64_t base_idx = batch_off + (uint64_t)(r1 + sm + fc.y) * ldd + col_base;
    device float *d = (device float *)dst + base_idx;
    device const float *g = (device const float *)gate + base_idx;
    FOR_UNROLL (short j = 0; j < SN / 16; j++) {
        FOR_UNROLL (short c = 0; c < 4; c++) {
            if (col_base + j * 16 + c < M) {
                if (row0) {
                    const float gv0 = g[j * 16 + c];
                    d[j * 16 + c] = acc[j][c] * (1.0f / (1.0f + exp(-gv0)));
                }
                if (row1) {
                    const float gv1 = g[8 * ldd + j * 16 + c];
                    d[8 * ldd + j * 16 + c] = acc[j][4 + c] * (1.0f / (1.0f + exp(-gv1)));
                }
            }
        }
    }
}

typedef decltype(kernel_hy4_head_mm_staged_q8_0_gate_impl<64>) kernel_hy4_head_mm_staged_q8_0_gate_t;
template [[host_name("kernel_hy4_head_mm_staged_q8_0_gate")]] kernel kernel_hy4_head_mm_staged_q8_0_gate_t kernel_hy4_head_mm_staged_q8_0_gate_impl<64>;
template [[host_name("kernel_hy4_head_mm_staged_bm32_q8_0_gate")]] kernel kernel_hy4_head_mm_staged_q8_0_gate_t kernel_hy4_head_mm_staged_q8_0_gate_impl<32>;
template [[host_name("kernel_hy4_head_mm_staged_bm16_q8_0_gate")]] kernel kernel_hy4_head_mm_staged_q8_0_gate_t kernel_hy4_head_mm_staged_q8_0_gate_impl<16>;
#endif

constant constexpr uint HY4_MOE_QK_K = 256u;

// layer: faster than core: HY4-Flash 1536-wide (nb=6) grouped T=2..8 Q4_K gate+up pair computes 2 rows per half-simdgroup (2x core's 1 row) with count==1 fast path and non-unrolled m loop to prevent register spill
kernel void kernel_hy4_moe_q4k_pair_grouped_nr2(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const ds4_core_moe_few_group_buf *grp_buf,
        device const float *weights,
        device float *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = ((uint)tgpig.x * 2u + (uint)sgitg) * 4u;
    const uint u = tgpig.y;
    if (row0 >= args.mid_dim || u >= grp_buf->n_groups) return;

    device const ds4_core_moe_few_group_entry &entry = grp_buf->entries[u];
    const int expert = entry.expert;
    const uint count = entry.count;
    if (expert < 0) {
        if (tiisg == 0u) {
            for (uint m = 0u; m < count; m++) {
                const uint p = (uint)entry.tok_slot[m];
                const uint tok = p / args.n_expert_used, slot = p - tok * args.n_expert_used;
                const uint64_t mbase = (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim;
                for (uint r = 0u; r < 4u && row0 + r < args.mid_dim; r++) mid[mbase + row0 + r] = 0.0f;
            }
        }
        return;
    }

    const short ix = tiisg / 8, it = tiisg % 8, iq = it / 4, ir = it % 4;
    const short rp = ix >> 1, bh = ix & 1;
    const int half_nb = (args.in_dim / (int)HY4_MOE_QK_K) / 2;
    const uint rbase = row0 + (uint)rp * 2u;
    const uint64_t expert_gate = (uint64_t)(uint)expert * args.gate_expert_bytes;
    const uint64_t expert_up = (uint64_t)(uint)expert * args.up_expert_bytes;

    if (count == 1u) {
        const uint p0 = (uint)entry.tok_slot[0];
        const uint tok0 = p0 / args.n_expert_used, slot0 = p0 - tok0 * args.n_expert_used;
        const uint64_t mbase0 = (uint64_t)tok0 * args.mid_token_stride + (uint64_t)slot0 * args.mid_dim;
        device const float *yb0 = x + (uint64_t)tok0 * args.in_dim + 64 * iq + 8 * ir;
        float g0[2] = {0.f, 0.f}, u0[2] = {0.f, 0.f};
        if (rbase < args.mid_dim) {
            for (int k = 0; k < half_nb; k++) {
                const int ib = bh * half_nb + k;
                float yl[16], yh[16];
                float4 sumy;
                core_moe_q4_K_load_y(yb0 + (uint64_t)ib * HY4_MOE_QK_K, yl, yh, sumy);
                FOR_UNROLL (short j = 0; j < 2; j++) {
                    const uint row = rbase + (uint)j;
                    if (row < args.mid_dim) {
                        device const block_q4_K *bg =
                            (device const block_q4_K *)(gate + expert_gate + (uint64_t)row * args.gate_row_bytes) + ib;
                        device const block_q4_K *bu =
                            (device const block_q4_K *)(up + expert_up + (uint64_t)row * args.up_row_bytes) + ib;
                        g0[j] += core_moe_q4_K_block_dot(bg, iq, ir, yl, yh, sumy);
                        u0[j] += core_moe_q4_K_block_dot(bu, iq, ir, yl, yh, sumy);
                    }
                }
            }
        }
        FOR_UNROLL (short j = 0; j < 2; j++) {
            float gv = g0[j], uv = u0[j];
            gv += simd_shuffle_xor(gv, 1); gv += simd_shuffle_xor(gv, 2);
            gv += simd_shuffle_xor(gv, 4); gv += simd_shuffle_xor(gv, 8);
            uv += simd_shuffle_xor(uv, 1); uv += simd_shuffle_xor(uv, 2);
            uv += simd_shuffle_xor(uv, 4); uv += simd_shuffle_xor(uv, 8);
            const uint row = rbase + (uint)j;
            if ((tiisg & 15u) == 0u && row < args.mid_dim)
                mid[mbase0 + row] = core_moe_pair_swiglu(gv, uv, args.swiglu_clamp) * weights[p0];
        }
        return;
    }

    for (uint m0 = 0u; m0 < count; m0 += 4u) {
        const uint mc = min(4u, count - m0);
        uint pm[4];
        uint64_t mbase[4];
        device const float *yb_base[4];
        FOR_UNROLL (short m = 0; m < 4; ++m) {
            const uint p = (uint)m < mc ? (uint)entry.tok_slot[m0 + (uint)m] : (uint)entry.tok_slot[m0];
            const uint tok = p / args.n_expert_used, slot = p - tok * args.n_expert_used;
            pm[m] = p;
            mbase[m] = (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim;
            yb_base[m] = x + (uint64_t)tok * args.in_dim + 64 * iq + 8 * ir;
        }
        float g[4][2] = {}, ua[4][2] = {};
        if (rbase < args.mid_dim) {
            for (int k = 0; k < half_nb; k++) {
                const int ib = bh * half_nb + k;
                const uint64_t boff = (uint64_t)ib * HY4_MOE_QK_K;
                core_moe_q4_K_block_unpacked wg[2], wu[2];
                FOR_UNROLL (short j = 0; j < 2; j++) {
                    const uint row = min(rbase + (uint)j, args.mid_dim - 1u);
                    core_moe_q4_K_block_load((device const block_q4_K *)(gate + expert_gate + (uint64_t)row * args.gate_row_bytes) + ib, iq, ir, wg[j]);
                    core_moe_q4_K_block_load((device const block_q4_K *)(up + expert_up + (uint64_t)row * args.up_row_bytes) + ib, iq, ir, wu[j]);
                }
                #pragma nounroll
                for (uint m = 0u; m < mc; ++m) {
                    float yl[16], yh[16];
                    float4 sumy;
                    core_moe_q4_K_load_y(yb_base[m] + boff, yl, yh, sumy);
                    FOR_UNROLL (short j = 0; j < 2; j++) {
                        core_moe_q4_K_block_accum_unpacked(g[m][j], wg[j], yl, yh, sumy);
                        core_moe_q4_K_block_accum_unpacked(ua[m][j], wu[j], yl, yh, sumy);
                    }
                }
            }
        }
        #pragma nounroll
        for (uint m = 0u; m < mc; ++m) {
            FOR_UNROLL (short j = 0; j < 2; j++) {
                float gv = g[m][j], uv = ua[m][j];
                gv += simd_shuffle_xor(gv, 1); gv += simd_shuffle_xor(gv, 2);
                gv += simd_shuffle_xor(gv, 4); gv += simd_shuffle_xor(gv, 8);
                uv += simd_shuffle_xor(uv, 1); uv += simd_shuffle_xor(uv, 2);
                uv += simd_shuffle_xor(uv, 4); uv += simd_shuffle_xor(uv, 8);
                const uint row = rbase + (uint)j;
                if ((tiisg & 15u) == 0u && row < args.mid_dim)
                    mid[mbase[m] + row] = core_moe_pair_swiglu(gv, uv, args.swiglu_clamp) * weights[pm[m]];
            }
        }
    }
}

// layer: faster than core: HY4-Flash 1536-wide (nb=6) grouped T=2..8 Q4_K down computes 2 rows per half-simdgroup (2x fewer mid reads than core's 1 row) with non-unrolled m loop to prevent register spill
kernel void kernel_hy4_moe_q4k_down_grouped_nr2(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const ds4_core_moe_few_group_buf *grp_buf,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = ((uint)tgpig.x * 2u + (uint)sgitg) * 4u;
    const uint u = tgpig.y;
    if (row0 >= args.out_dim || u >= grp_buf->n_groups) return;

    device const ds4_core_moe_few_group_entry &entry = grp_buf->entries[u];
    const int expert = entry.expert;
    if (expert < 0) return;
    const uint count = entry.count;

    const short ix = tiisg / 8, it = tiisg % 8, iq = it / 4, ir = it % 4;
    const short rp = ix >> 1, bh = ix & 1;
    const int half_nb = (args.mid_dim / (int)HY4_MOE_QK_K) / 2;
    const uint rbase = row0 + (uint)rp * 2u;
    device const char *base = down + (uint64_t)(uint)expert * args.down_expert_bytes;

    if (count == 1u) {
        const uint p0 = (uint)entry.tok_slot[0];
        const uint tok0 = p0 / args.n_expert_used, slot0 = p0 - tok0 * args.n_expert_used;
        device const float *yb0 = mid + (uint64_t)tok0 * args.mid_token_stride + (uint64_t)slot0 * args.mid_dim + 64 * iq + 8 * ir;
        float acc0[2] = {0.f, 0.f};
        if (rbase < args.out_dim) {
            for (int k = 0; k < half_nb; k++) {
                const int ib = bh * half_nb + k;
                float yl[16], yh[16];
                float4 sumy;
                core_moe_q4_K_load_y(yb0 + (uint64_t)ib * HY4_MOE_QK_K, yl, yh, sumy);
                FOR_UNROLL (short j = 0; j < 2; j++) {
                    const uint row = rbase + (uint)j;
                    if (row < args.out_dim) {
                        device const block_q4_K *xd =
                            (device const block_q4_K *)(base + (uint64_t)row * args.down_row_bytes) + ib;
                        acc0[j] += core_moe_q4_K_block_dot(xd, iq, ir, yl, yh, sumy);
                    }
                }
            }
        }
        FOR_UNROLL (short j = 0; j < 2; j++) {
            float rv = acc0[j];
            rv += simd_shuffle_xor(rv, 1); rv += simd_shuffle_xor(rv, 2);
            rv += simd_shuffle_xor(rv, 4); rv += simd_shuffle_xor(rv, 8);
            const uint row = rbase + (uint)j;
            if ((tiisg & 15u) == 0u && row < args.out_dim)
                part[(uint64_t)p0 * args.out_dim + row] = rv;
        }
        return;
    }

    for (uint m0 = 0u; m0 < count; m0 += 4u) {
        const uint mc = min(4u, count - m0);
        uint pm[4];
        device const float *yb_base[4];
        FOR_UNROLL (short m = 0; m < 4; ++m) {
            const uint p = (uint)m < mc ? (uint)entry.tok_slot[m0 + (uint)m] : (uint)entry.tok_slot[m0];
            const uint tok = p / args.n_expert_used, slot = p - tok * args.n_expert_used;
            pm[m] = p;
            yb_base[m] = mid + (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim + 64 * iq + 8 * ir;
        }
        float acc[4][2] = {};
        if (rbase < args.out_dim) {
            for (int k = 0; k < half_nb; k++) {
                const int ib = bh * half_nb + k;
                const uint64_t boff = (uint64_t)ib * HY4_MOE_QK_K;
                core_moe_q4_K_block_unpacked w[2];
                FOR_UNROLL (short j = 0; j < 2; j++) {
                    const uint row = min(rbase + (uint)j, args.out_dim - 1u);
                    core_moe_q4_K_block_load((device const block_q4_K *)(base + (uint64_t)row * args.down_row_bytes) + ib, iq, ir, w[j]);
                }
                #pragma nounroll
                for (uint m = 0u; m < mc; ++m) {
                    float yl[16], yh[16];
                    float4 sumy;
                    core_moe_q4_K_load_y(yb_base[m] + boff, yl, yh, sumy);
                    FOR_UNROLL (short j = 0; j < 2; j++) {
                        core_moe_q4_K_block_accum_unpacked(acc[m][j], w[j], yl, yh, sumy);
                    }
                }
            }
        }
        #pragma nounroll
        for (uint m = 0u; m < mc; ++m) {
            FOR_UNROLL (short j = 0; j < 2; j++) {
                float rv = acc[m][j];
                rv += simd_shuffle_xor(rv, 1); rv += simd_shuffle_xor(rv, 2);
                rv += simd_shuffle_xor(rv, 4); rv += simd_shuffle_xor(rv, 8);
                const uint row = rbase + (uint)j;
                if ((tiisg & 15u) == 0u && row < args.out_dim)
                    part[(uint64_t)pm[m] * args.out_dim + row] = rv;
            }
        }
    }
}

// layer: faster than core: HY4-Flash 1536-wide (nb=6) grouped T=2..8 Q6_K down puts block loop outside 2-row inner loop with count==1 fast path and non-unrolled m loop
kernel void kernel_hy4_moe_q6k_down_grouped_nr2(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const ds4_core_moe_few_group_buf *grp_buf,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint NR = 2u;
    constexpr uint kmask1 = 0x03u, kmask2 = 0x0Cu, kmask3 = 0x30u, kmask4 = 0xC0u;
    const uint row0 = ((uint)tgpig.x * 2u + (uint)sgitg) * NR;
    const uint u = tgpig.y;
    if (row0 >= args.out_dim || u >= grp_buf->n_groups) return;

    device const ds4_core_moe_few_group_entry &entry = grp_buf->entries[u];
    const int expert = entry.expert;
    if (expert < 0) return;
    const uint count = entry.count;

    const int nb = args.mid_dim / (int)HY4_MOE_QK_K;
    const short tid = tiisg / 2, ix = tiisg % 2;
    const short ip = tid / 8, il = tid % 8, l0 = 4 * il, is = 8 * ip + l0 / 16;
    const short y_offset = 128 * ip + l0, q_offset_l = 64 * ip + l0, q_offset_h = 32 * ip + l0;
    device const char *base = down + (uint64_t)(uint)expert * args.down_expert_bytes;

    if (count == 1u) {
        const uint p0 = (uint)entry.tok_slot[0];
        const uint t0 = p0 / args.n_expert_used, s0 = p0 - t0 * args.n_expert_used;
        device const float *yy0 = mid + (uint64_t)t0 * args.mid_token_stride + (uint64_t)s0 * args.mid_dim + y_offset;
        device const block_q6_K *x0 = (device const block_q6_K *)(base + (uint64_t)row0 * args.down_row_bytes);
        float a0[NR] = {0.f, 0.f};
        for (int ib = ix; ib < nb; ib += 2) {
            device const uchar *q1 = x0[ib].ql + q_offset_l;
            device const uchar *q2 = q1 + 32;
            device const uchar *qh = x0[ib].qh + q_offset_h;
            device const char *sc = x0[ib].scales + is;
            device const half *dh = &x0[ib].d;
            device const float *y = yy0 + (uint64_t)ib * HY4_MOE_QK_K;
            float4 y0, y1, y2, y3;
            FOR_UNROLL (short l = 0; l < 4; ++l) {
                y0[l] = y[l + 0]; y1[l] = y[l + 32]; y2[l] = y[l + 64]; y3[l] = y[l + 96];
            }
            FOR_UNROLL (short row = 0; row < (short)NR; row++) {
                if (row0 + (uint)row < args.out_dim) {
                    half4 w0, w1, w2, w3;
                    FOR_UNROLL (short l = 0; l < 4; ++l) {
                        const uint h = (uint)qh[l];
                        w0[l] = (half)((int)((q1[l] & 0x0Fu) | ((h & kmask1) << 4u)) - 32);
                        w1[l] = (half)((int)((q2[l] & 0x0Fu) | ((h & kmask2) << 2u)) - 32);
                        w2[l] = (half)((int)((q1[l] >> 4u) | (h & kmask3)) - 32);
                        w3[l] = (half)((int)((q2[l] >> 4u) | ((h & kmask4) >> 2u)) - 32);
                    }
                    a0[row] = core_moe_q6_K_unpacked_acc(a0[row], (float)dh[0], (float)sc[0], (float)sc[2],
                                                         (float)sc[4], (float)sc[6], w0, w1, w2, w3, y0, y1, y2, y3);
                }
                q1 += args.down_row_bytes;
                q2 += args.down_row_bytes;
                qh += args.down_row_bytes;
                sc += args.down_row_bytes;
                dh += args.down_row_bytes / 2;
            }
        }
        FOR_UNROLL (short row = 0; row < (short)NR; row++) {
            const float r0 = simd_sum(a0[row]);
            if (tiisg == 0u && row0 + (uint)row < args.out_dim)
                part[(uint64_t)p0 * args.out_dim + row0 + (uint)row] = r0;
        }
        return;
    }

    for (uint m0 = 0u; m0 < count; m0 += 4u) {
        const uint mc = min(4u, count - m0);
        uint pm[4];
        device const float *yy[4];
        FOR_UNROLL (short m = 0; m < 4; ++m) {
            const uint p = (uint)m < mc ? (uint)entry.tok_slot[m0 + (uint)m] : (uint)entry.tok_slot[m0];
            const uint tok = p / args.n_expert_used, slot = p - tok * args.n_expert_used;
            pm[m] = p;
            yy[m] = mid + (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim + y_offset;
        }
        device const block_q6_K *x0 = (device const block_q6_K *)(base + (uint64_t)row0 * args.down_row_bytes);
        float acc[4][NR] = {};
        for (int ib = ix; ib < nb; ib += 2) {
            const uint64_t boff = (uint64_t)ib * HY4_MOE_QK_K;
            float d_r[NR];
            float4 sc_r[NR];
            half4 w0_r[NR], w1_r[NR], w2_r[NR], w3_r[NR];
            device const uchar *q1 = x0[ib].ql + q_offset_l;
            device const uchar *q2 = q1 + 32;
            device const uchar *qh = x0[ib].qh + q_offset_h;
            device const char *sc = x0[ib].scales + is;
            device const half *dh = &x0[ib].d;
            FOR_UNROLL (short row = 0; row < (short)NR; row++) {
                if (row0 + (uint)row < args.out_dim) {
                    d_r[row] = (float)dh[0];
                    sc_r[row] = float4((float)sc[0], (float)sc[2], (float)sc[4], (float)sc[6]);
                    FOR_UNROLL (short l = 0; l < 4; ++l) {
                        const uint h = (uint)qh[l];
                        w0_r[row][l] = (half)((int)((q1[l] & 0x0Fu) | ((h & kmask1) << 4u)) - 32);
                        w1_r[row][l] = (half)((int)((q2[l] & 0x0Fu) | ((h & kmask2) << 2u)) - 32);
                        w2_r[row][l] = (half)((int)((q1[l] >> 4u) | (h & kmask3)) - 32);
                        w3_r[row][l] = (half)((int)((q2[l] >> 4u) | ((h & kmask4) >> 2u)) - 32);
                    }
                }
                q1 += args.down_row_bytes;
                q2 += args.down_row_bytes;
                qh += args.down_row_bytes;
                sc += args.down_row_bytes;
                dh += args.down_row_bytes / 2;
            }
            #pragma nounroll
            for (uint m = 0u; m < mc; ++m) {
                device const float *y = yy[m] + boff;
                float4 y0, y1, y2, y3;
                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    y0[l] = y[l + 0]; y1[l] = y[l + 32]; y2[l] = y[l + 64]; y3[l] = y[l + 96];
                }
                FOR_UNROLL (short row = 0; row < (short)NR; row++) {
                    if (row0 + (uint)row < args.out_dim) {
                        acc[m][row] = core_moe_q6_K_unpacked_acc(acc[m][row], d_r[row], sc_r[row][0], sc_r[row][1],
                                                                 sc_r[row][2], sc_r[row][3], w0_r[row], w1_r[row],
                                                                 w2_r[row], w3_r[row], y0, y1, y2, y3);
                    }
                }
            }
        }
        #pragma nounroll
        for (uint m = 0u; m < mc; ++m) {
            FOR_UNROLL (short row = 0; row < (short)NR; row++) {
                const float rv = simd_sum(acc[m][row]);
                if (tiisg == 0u && row0 + (uint)row < args.out_dim)
                    part[(uint64_t)pm[m] * args.out_dim + row0 + (uint)row] = rv;
            }
        }
    }
}
