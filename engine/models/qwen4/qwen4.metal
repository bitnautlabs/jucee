static inline float qwen4_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

struct ds4_metal_args_qwen4_hc_norm {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_inject;
    float    eps;
    uint32_t write_half;
    uint32_t skip_f32_rows;
    uint32_t pad2;
};

#define QWEN4_HC_CHUNKS 8

struct qwen4_w_f16 {
    device const half *p;
    qwen4_w_f16(device const char *base) : p((device const half *)base) {}
    float at(uint64_t i) const { return (float)p[i]; }
};
struct qwen4_w_f32 {
    device const float *p;
    qwen4_w_f32(device const char *base) : p((device const float *)base) {}
    float at(uint64_t i) const { return p[i]; }
};
struct qwen4_w_q8 {
    device const char *p;
    qwen4_w_q8(device const char *base) : p(base) {}
    float at(uint64_t i) const {
        device const char *b = p + (i >> 5) * 34;
        return (float)(*(device const half *)b) * (float)b[2 + (i & 31u)];
    }
};

template <typename W, typename S>
kernel void kernel_qwen4_hc_norm(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const S     *R,
        device const float *gamma,
        device const char  *w_inject,
        device float       *xn,
        device float       *inj_part,
        device half        *xn_h,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x / QWEN4_HC_CHUNKS;
    const uint chunk = tgpig.x % QWEN4_HC_CHUNKS;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[5][32];
    device const S *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    device half *oh = xn_h + ((uint64_t)tok * args.n_hc + s) * E;
    const W w(w_inject);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    const uint i0 = chunk * per, i1 = min(E, i0 + per);
    if constexpr (metal::is_same_v<W, qwen4_w_f16>) {
        if (args.pad2 && (E & 3u) == 0u && (per & 3u) == 0u) {
            const uint E4 = E >> 2, c0 = i0 >> 2, c1 = i1 >> 2;
            device const float4 *g4 = (device const float4 *)g;
            device float4 *o4 = (device float4 *)o;
            device half4 *oh4 = (device half4 *)oh;
            device const half4 *w4 = (device const half4 *)w_inject;
            const uint dim4 = dim >> 2, se4 = (s * E) >> 2;
            float ss = 0.0f;
            for (uint k = tid; k < E4; k += nth) {
                float4 rv;
                if constexpr (metal::is_same_v<S, float>) rv = ((device const float4 *)r)[k];
                else rv = float4(((device const bfloat4 *)r)[k]);
                ss += dot(rv, rv);
            }
            ss = simd_sum(ss);
            if (tiisg == 0) red[0][sgitg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint q = 0; q < nsg; q++) tot += red[0][q];
            const float inv = rsqrt(tot / (float)E + args.eps);
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint k = c0 + tid; k < c1; k += nth) {
                float4 rv;
                if constexpr (metal::is_same_v<S, float>) rv = ((device const float4 *)r)[k];
                else rv = float4(((device const bfloat4 *)r)[k]);
                const float4 v = rv * inv * g4[k];
                if (tok >= args.skip_f32_rows) o4[k] = v;
                if (args.write_half) oh4[k] = half4(v);
                for (uint j = 0; j < 4; j++) {
                    if (j < args.n_inject) acc[j] += dot(float4(w4[(uint64_t)j * dim4 + se4 + k]), v);
                }
            }
            for (uint j = 0; j < 4; j++) {
                if (j >= args.n_inject) break;
                const float a = simd_sum(acc[j]);
                if (tiisg == 0) red[1 + j][sgitg] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < args.n_inject) {
                float a = 0.0f;
                for (uint q = 0; q < nsg; q++) a += red[1 + tid][q];
                inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
            }
            return;
        }
    }
    float ss = 0.0f;
#ifndef DS4_METAL_DISABLE_HC_PRELOAD
    for (uint i0 = tid; i0 < E; i0 += 8u * nth) {
        float v[8];
        for (uint k = 0; k < 8u; k++) v[k] = (float)r[min(i0 + k * nth, E - 1u)];
        for (uint k = 0; k < 8u; k++) if (i0 + k * nth < E) ss += v[k] * v[k];
    }
#else
    for (uint i = tid; i < E; i += nth) ss += (float)r[i] * (float)r[i];
#endif
    ss = simd_sum(ss);
    if (tiisg == 0) red[0][sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[0][q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = i0 + tid; i < i1; i += nth) {
        const float v = (float)r[i] * inv * g[i];
        if (tok >= args.skip_f32_rows) o[i] = v;
        if (args.write_half) oh[i] = (half)v;
        for (uint j = 0; j < 4; j++) {
            if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
        }
    }
    for (uint j = 0; j < 4; j++) {
        if (j >= args.n_inject) break;
        const float a = simd_sum(acc[j]);
        if (tiisg == 0) red[1 + j][sgitg] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < args.n_inject) {
        float a = 0.0f;
        for (uint q = 0; q < nsg; q++) a += red[1 + tid][q];
        inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
    }
}

#define QWEN4_HC_NORM_INSTANCE(SUFFIX, W, S) \
template [[host_name("kernel_qwen4_hc_norm_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_norm<W, S>(constant ds4_metal_args_qwen4_hc_norm &, device const S *, \
        device const float *, device const char *, device float *, device float *, device half *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_NORM_INSTANCE(f16, qwen4_w_f16, float)
QWEN4_HC_NORM_INSTANCE(f32, qwen4_w_f32, float)
QWEN4_HC_NORM_INSTANCE(q8, qwen4_w_q8, float)
QWEN4_HC_NORM_INSTANCE(f16_sbf16, qwen4_w_f16, bfloat)
QWEN4_HC_NORM_INSTANCE(f32_sbf16, qwen4_w_f32, bfloat)
QWEN4_HC_NORM_INSTANCE(q8_sbf16, qwen4_w_q8, bfloat)

template <typename W, typename S>
kernel void kernel_qwen4_hc_norm_reuse(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const S     *R,
        device const float *gamma,
        device const char  *w_inject,
        device float       *xn,
        device float       *inj_part,
        device half        *xn_h,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[32];
    threadgroup float inject_red[QWEN4_HC_CHUNKS][4][4];
    device const S *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    device half *oh = xn_h + ((uint64_t)tok * args.n_hc + s) * E;
    const W w(w_inject);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    if constexpr (metal::is_same_v<W, qwen4_w_f16>) {
        if (args.pad2 && (E & 3u) == 0u && (per & 3u) == 0u) {
            const uint E4 = E >> 2;
            device const float4 *g4 = (device const float4 *)g;
            device float4 *o4 = (device float4 *)o;
            device half4 *oh4 = (device half4 *)oh;
            device const half4 *w4 = (device const half4 *)w_inject;
            const uint dim4 = dim >> 2, se4 = (s * E) >> 2;
            float ss = 0.0f;
            for (uint k = tid; k < E4; k += nth) {
                float4 rv;
                if constexpr (metal::is_same_v<S, float>) rv = ((device const float4 *)r)[k];
                else rv = float4(((device const bfloat4 *)r)[k]);
                ss += dot(rv, rv);
            }
            ss = simd_sum(ss);
            if (tiisg == 0) red[sgitg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint q = 0; q < nsg; q++) tot += red[q];
            const float inv = rsqrt(tot / (float)E + args.eps);
            for (uint chunk = 0; chunk < QWEN4_HC_CHUNKS; chunk++) {
                const uint c0 = (chunk * per) >> 2, c1 = min(E, chunk * per + per) >> 2;
                float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (uint k = c0 + tid; k < c1; k += nth) {
                    float4 rv;
                    if constexpr (metal::is_same_v<S, float>) rv = ((device const float4 *)r)[k];
                    else rv = float4(((device const bfloat4 *)r)[k]);
                    const float4 v = rv * inv * g4[k];
                    if (tok >= args.skip_f32_rows) o4[k] = v;
                    if (args.write_half) oh4[k] = half4(v);
                    for (uint j = 0; j < 4; j++) {
                        if (j < args.n_inject) acc[j] += dot(float4(w4[(uint64_t)j * dim4 + se4 + k]), v);
                    }
                }
                for (uint j = 0; j < 4; j++) {
                    if (j >= args.n_inject) break;
                    const float a = simd_sum(acc[j]);
                    if (tiisg == 0) inject_red[chunk][j][sgitg] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (args.n_inject && tid < QWEN4_HC_CHUNKS * args.n_inject) {
                const uint chunk = tid / args.n_inject;
                const uint j = tid % args.n_inject;
                float a = 0.0f;
                for (uint q = 0; q < nsg; q++) a += inject_red[chunk][j][q];
                inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + j] = a;
            }
            return;
        }
    }
    float ss = 0.0f;
#ifndef DS4_METAL_DISABLE_HC_PRELOAD
    for (uint i0 = tid; i0 < E; i0 += 8u * nth) {
        float v[8];
        for (uint k = 0; k < 8u; k++) v[k] = (float)r[min(i0 + k * nth, E - 1u)];
        for (uint k = 0; k < 8u; k++) if (i0 + k * nth < E) ss += v[k] * v[k];
    }
#else
    for (uint i = tid; i < E; i += nth) ss += (float)r[i] * (float)r[i];
#endif
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    for (uint chunk = 0; chunk < QWEN4_HC_CHUNKS; chunk++) {
        const uint i0 = chunk * per, i1 = min(E, i0 + per);
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint i = i0 + tid; i < i1; i += nth) {
            const float v = (float)r[i] * inv * g[i];
            if (tok >= args.skip_f32_rows) o[i] = v;
            if (args.write_half) oh[i] = (half)v;
            for (uint j = 0; j < 4; j++) {
                if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
            }
        }
        for (uint j = 0; j < 4; j++) {
            if (j >= args.n_inject) break;
            const float a = simd_sum(acc[j]);
            if (tiisg == 0) inject_red[chunk][j][sgitg] = a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (args.n_inject && tid < QWEN4_HC_CHUNKS * args.n_inject) {
        const uint chunk = tid / args.n_inject;
        const uint j = tid % args.n_inject;
        float a = 0.0f;
        for (uint q = 0; q < nsg; q++) a += inject_red[chunk][j][q];
        inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + j] = a;
    }
}

#define QWEN4_HC_NORM_REUSE_INSTANCE(SUFFIX, W, S) \
template [[host_name("kernel_qwen4_hc_norm_reuse_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_norm_reuse<W, S>(constant ds4_metal_args_qwen4_hc_norm &, device const S *, \
        device const float *, device const char *, device float *, device float *, device half *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_NORM_REUSE_INSTANCE(f16, qwen4_w_f16, float)
QWEN4_HC_NORM_REUSE_INSTANCE(f32, qwen4_w_f32, float)
QWEN4_HC_NORM_REUSE_INSTANCE(q8, qwen4_w_q8, float)
QWEN4_HC_NORM_REUSE_INSTANCE(f16_sbf16, qwen4_w_f16, bfloat)
QWEN4_HC_NORM_REUSE_INSTANCE(f32_sbf16, qwen4_w_f32, bfloat)
QWEN4_HC_NORM_REUSE_INSTANCE(q8_sbf16, qwen4_w_q8, bfloat)

static inline float qwen4_hc_inject_weight(device const float *inj_part, uint hc, uint s) {
    float a = 0.0f;
#ifndef DS4_METAL_DISABLE_HC_PRELOAD
    const uint n = hc * QWEN4_HC_CHUNKS;
    for (uint src0 = 0; src0 < n; src0 += 16u) {
        float v[16];
        for (uint k = 0; k < 16u; k++) v[k] = inj_part[min(src0 + k, n - 1u) * hc + s];
        for (uint k = 0; k < 16u && src0 + k < n; k++) a += v[k];
    }
#else
    for (uint src = 0; src < hc * QWEN4_HC_CHUNKS; src++) a += inj_part[src * hc + s];
#endif
    return 2.0f * core_moe_sigmoid(a / (float)hc);
}

struct ds4_metal_args_qwen4_hc_gate_mix {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_rank;
};

template <typename W>
kernel void kernel_qwen4_hc_gate_mix(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char  *w_up,
        device float       *mixed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hc = args.n_hc;
    const uint E = args.n_embd;
    const uint nsg = ntg.x / 32;
    const uint d = tgpig.x * nsg + sgitg;
    const uint tok = tgpig.y;
    if (d >= E || tok >= args.n_tokens) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const float *l = lo + (uint64_t)tok * args.n_rank;
    const W w(w_up);
    const uint64_t row = (uint64_t)(s * E + d) * args.n_rank;
    float acc = 0.0f;
    for (uint r = lane; r < args.n_rank; r += 8) acc += w.at(row + r) * core_moe_silu(l[r] / (float)hc);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float g = core_moe_sigmoid(acc) * xn[(uint64_t)tok * E * hc + s * E + d];
    g += simd_shuffle_xor(g, 8);
    g += simd_shuffle_xor(g, 16);
    if (tiisg == 0) mixed[(uint64_t)tok * E + d] = g / (float)hc;
}

#define QWEN4_HC_MIX_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_gate_mix_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_gate_mix<W>(constant ds4_metal_args_qwen4_hc_gate_mix &, device const float *, \
        device const float *, device const char *, device float *, uint3, ushort3, ushort, ushort);
QWEN4_HC_MIX_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_MIX_INSTANCE(f32, qwen4_w_f32)
QWEN4_HC_MIX_INSTANCE(q8, qwen4_w_q8)

kernel void kernel_qwen4_hc_gate_mix_f16_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char  *w_up,
        device float       *mixed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hc = args.n_hc;
    const uint E = args.n_embd;
    const uint nsg = ntg.x / 32;
    const uint d = tgpig.x * nsg + sgitg;
    const uint tok = tgpig.y;
    if (d >= E || tok >= args.n_tokens) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const float *l = lo + (uint64_t)tok * args.n_rank;
    device const half *wr = (device const half *)w_up + (uint64_t)(s * E + d) * args.n_rank;
    const float inv_hc = 1.0f / (float)hc;
    float acc = 0.0f;
    uint r = lane;
    for (; r + 56u < args.n_rank; r += 64u) {
        float wv[8], lv[8];
        for (uint i = 0; i < 8; i++) { wv[i] = (float)wr[r + 8u * i]; lv[i] = l[r + 8u * i]; }
        for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            const float x = lv[i] * inv_hc;
            const float sig = core_moe_sigmoid(x);
            const float t = x * wv[i];
            const float u = t * sig;
            acc = acc + u;
        }
    }
    for (; r < args.n_rank; r += 8u) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        const float x = l[r] * inv_hc;
        const float sig = core_moe_sigmoid(x);
        const float t = x * (float)wr[r];
        const float u = t * sig;
        acc = acc + u;
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float g = core_moe_sigmoid(acc) * xn[(uint64_t)tok * E * hc + s * E + d];
    g += simd_shuffle_xor(g, 8);
    g += simd_shuffle_xor(g, 16);
    if (tiisg == 0) mixed[(uint64_t)tok * E + d] = g / (float)hc;
}

kernel void kernel_qwen4_hc_gate_mix_q8_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char  *w_up,
        device float       *mixed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hc = args.n_hc;
    const uint E = args.n_embd;
    const uint nsg = ntg.x / 32;
    const uint d = tgpig.x * nsg + sgitg;
    const uint tok = tgpig.y;
    if (d >= E || tok >= args.n_tokens) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const float *l = lo + (uint64_t)tok * args.n_rank;
    device const char *wr = w_up + (uint64_t)(s * E + d) * (args.n_rank / 32u) * 34u;
    const float inv_hc = 1.0f / (float)hc;
    float acc = 0.0f;
    uint r = lane;
    for (; r + 56u < args.n_rank; r += 64u) {
        float wv[8], lv[8];
        for (uint i = 0; i < 8; i++) {
            const uint k = r + 8u * i;
            device const char *b = wr + (k >> 5) * 34u;
            wv[i] = (float)(*(device const half *)b) * (float)b[2 + (k & 31u)];
            lv[i] = l[k];
        }
        for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            const float x = lv[i] * inv_hc;
            const float sig = core_moe_sigmoid(x);
            const float t = x * wv[i];
            const float u = t * sig;
            acc = acc + u;
        }
    }
    for (; r < args.n_rank; r += 8u) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        device const char *b = wr + (r >> 5) * 34u;
        const float w = (float)(*(device const half *)b) * (float)b[2 + (r & 31u)];
        const float x = l[r] * inv_hc;
        const float sig = core_moe_sigmoid(x);
        const float t = x * w;
        const float u = t * sig;
        acc = acc + u;
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float g = core_moe_sigmoid(acc) * xn[(uint64_t)tok * E * hc + s * E + d];
    g += simd_shuffle_xor(g, 8);
    g += simd_shuffle_xor(g, 16);
    if (tiisg == 0) mixed[(uint64_t)tok * E + d] = g / (float)hc;
}

template <typename W>
kernel void kernel_qwen4_hc_gate_mix_pair(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        threadgroup float4 *activated [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    for (uint r = tid; r < rank; r += ntg.x) {
        const float x0 = lo[r] / (float)hc, x1 = lo[rank + r] / (float)hc;
        activated[r] = float4(x0, x1, core_moe_sigmoid(x0), core_moe_sigmoid(x1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    const W w(w_up);
    const uint64_t row = (uint64_t)(s * E + d) * rank;
    float2 acc = 0.0f;
    for (uint r = lane; r < rank; r += 8) {
        const float4 a = activated[r];
        const float wv = w.at(row + r);
        {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            acc.x = acc.x + (a.x * wv) * a.z;
            acc.y = acc.y + (a.y * wv) * a.w;
        }
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float2 v = float2(core_moe_sigmoid(acc.x) * xn[s * E + d],
                      core_moe_sigmoid(acc.y) * xn[E * hc + s * E + d]);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 16);
    if (tiisg == 0) {
        mixed[d] = v.x / (float)hc;
        mixed[E + d] = v.y / (float)hc;
    }
}

kernel void kernel_qwen4_hc_gate_mix_pair_f16_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        threadgroup float4 *activated [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    for (uint r = tid; r < rank; r += ntg.x) {
        const float x0 = lo[r] / (float)hc, x1 = lo[rank + r] / (float)hc;
        activated[r] = float4(x0, x1, core_moe_sigmoid(x0), core_moe_sigmoid(x1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const half *wr = (device const half *)w_up + (uint64_t)(s * E + d) * rank;
    float2 acc = 0.0f;
    uint r = lane;
    for (; r + 56u < rank; r += 64u) {
        float wv[8];
        float4 av[8];
        for (uint i = 0; i < 8; i++) { wv[i] = (float)wr[r + 8u * i]; av[i] = activated[r + 8u * i]; }
        for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            acc.x = acc.x + (av[i].x * wv[i]) * av[i].z;
            acc.y = acc.y + (av[i].y * wv[i]) * av[i].w;
        }
    }
    for (; r < rank; r += 8u) {
        const float4 a = activated[r];
        const float wv = (float)wr[r];
        {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            acc.x = acc.x + (a.x * wv) * a.z;
            acc.y = acc.y + (a.y * wv) * a.w;
        }
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float2 v = float2(core_moe_sigmoid(acc.x) * xn[s * E + d],
                      core_moe_sigmoid(acc.y) * xn[E * hc + s * E + d]);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 16);
    if (tiisg == 0) {
        mixed[d] = v.x / (float)hc;
        mixed[E + d] = v.y / (float)hc;
    }
}

#define QWEN4_HC_MIX_PAIR_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_gate_mix_pair_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_gate_mix_pair<W>(constant ds4_metal_args_qwen4_hc_gate_mix &, device const float *, \
        device const float *, device const char *, device float *, threadgroup float4 *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_MIX_PAIR_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_MIX_PAIR_INSTANCE(f32, qwen4_w_f32)
QWEN4_HC_MIX_PAIR_INSTANCE(q8, qwen4_w_q8)

kernel void kernel_qwen4_hc_gate_mix_quad_f16_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        threadgroup float4 *activated [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    for (uint r = tid; r < rank; r += ntg.x) {
        const float x0 = lo[r] / (float)hc, x1 = lo[rank + r] / (float)hc;
        const float x2 = lo[2u * rank + r] / (float)hc, x3 = lo[3u * rank + r] / (float)hc;
        activated[r] = float4(x0, x1, x2, x3);
        activated[rank + r] = float4(core_moe_sigmoid(x0), core_moe_sigmoid(x1),
                                     core_moe_sigmoid(x2), core_moe_sigmoid(x3));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const half *wr = (device const half *)w_up +
        (uint64_t)(s * E + d) * rank;
    float4 acc = 0.0f;
    uint r = lane;
    for (; r + 56u < rank; r += 64u) {
        float wv[8];
        float4 ax[8], as[8];
        for (uint i = 0; i < 8; i++) {
            wv[i] = (float)wr[r + 8u * i];
            ax[i] = activated[r + 8u * i];
            as[i] = activated[rank + r + 8u * i];
        }
        for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            acc.x = acc.x + (ax[i].x * wv[i]) * as[i].x;
            acc.y = acc.y + (ax[i].y * wv[i]) * as[i].y;
            acc.z = acc.z + (ax[i].z * wv[i]) * as[i].z;
            acc.w = acc.w + (ax[i].w * wv[i]) * as[i].w;
        }
    }
    for (; r < rank; r += 8u) {
        const float4 ax = activated[r], as = activated[rank + r];
        const float wv = (float)wr[r];
        {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            acc.x = acc.x + (ax.x * wv) * as.x;
            acc.y = acc.y + (ax.y * wv) * as.y;
            acc.z = acc.z + (ax.z * wv) * as.z;
            acc.w = acc.w + (ax.w * wv) * as.w;
        }
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float4 v = float4(core_moe_sigmoid(acc.x) * xn[s * E + d],
                      core_moe_sigmoid(acc.y) * xn[E * hc + s * E + d],
                      core_moe_sigmoid(acc.z) * xn[2u * E * hc + s * E + d],
                      core_moe_sigmoid(acc.w) * xn[3u * E * hc + s * E + d]);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 16);
    if (tiisg == 0) {
        mixed[d] = v.x / (float)hc;
        mixed[E + d] = v.y / (float)hc;
        mixed[2u * E + d] = v.z / (float)hc;
        mixed[3u * E + d] = v.w / (float)hc;
    }
}

template <short T>
kernel void kernel_qwen4_hc_gate_mix_rows_f16_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        threadgroup float *activated [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    for (uint r = tid; r < rank; r += ntg.x) {
        for (short t = 0; t < T; t++) {
            const float x = lo[(uint)t * rank + r] / (float)hc;
            activated[r * T + t] = x;
            activated[rank * T + r * T + t] = core_moe_sigmoid(x);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const half *wr = (device const half *)w_up + (uint64_t)(s * E + d) * rank;
    float acc[T];
    for (short t = 0; t < T; t++) acc[t] = 0.0f;
    uint r = lane;
    for (; r + 56u < rank; r += 64u) {
        float wv[8];
        for (uint i = 0; i < 8; i++) wv[i] = (float)wr[r + 8u * i];
        for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            for (short t = 0; t < T; t++) {
                const uint at = (r + 8u * i) * T + t;
                acc[t] = acc[t] + (activated[at] * wv[i]) * activated[rank * T + at];
            }
        }
    }
    for (; r < rank; r += 8u) {
        const float w = (float)wr[r];
        {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            for (short t = 0; t < T; t++) {
                const uint at = r * T + t;
                acc[t] = acc[t] + (activated[at] * w) * activated[rank * T + at];
            }
        }
    }
    for (short t = 0; t < T; t++) {
        acc[t] += simd_shuffle_xor(acc[t], 1);
        acc[t] += simd_shuffle_xor(acc[t], 2);
        acc[t] += simd_shuffle_xor(acc[t], 4);
    }
    float v[T];
    for (short t = 0; t < T; t++) {
        v[t] = core_moe_sigmoid(acc[t]) * xn[(uint64_t)t * E * hc + s * E + d];
        v[t] += simd_shuffle_xor(v[t], 8);
        v[t] += simd_shuffle_xor(v[t], 16);
    }
    if (tiisg == 0) {
        for (short t = 0; t < T; t++) mixed[(uint64_t)t * E + d] = v[t] / (float)hc;
    }
}
template [[host_name("kernel_qwen4_hc_gate_mix_tri_f16_pf")]]
kernel void kernel_qwen4_hc_gate_mix_rows_f16_pf<3>(constant ds4_metal_args_qwen4_hc_gate_mix &,
        device const float *, device const float *, device const char *, device float *,
        threadgroup float *, uint3, ushort, ushort3, ushort, ushort);
#define QWEN4_HC_MIX_ROWS_INSTANCE(T_) \
template [[host_name("kernel_qwen4_hc_gate_mix_rows" #T_ "_f16_pf")]] \
kernel void kernel_qwen4_hc_gate_mix_rows_f16_pf<T_>(constant ds4_metal_args_qwen4_hc_gate_mix &, \
        device const float *, device const float *, device const char *, device float *, \
        threadgroup float *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_MIX_ROWS_INSTANCE(5) QWEN4_HC_MIX_ROWS_INSTANCE(6) QWEN4_HC_MIX_ROWS_INSTANCE(7)
QWEN4_HC_MIX_ROWS_INSTANCE(8)

static inline float qwen4_hc_dot4(float acc, float4 w, float4 a) {
    acc = fma(w.x, a.x, acc);
    acc = fma(w.y, a.y, acc);
    acc = fma(w.z, a.z, acc);
    acc = fma(w.w, a.w, acc);
    return acc;
}

/* layer: own: Qwen3.8's vectorized F16 hyper-connection gate mix, coalesced half4 loads and precomputed SiLU */
kernel void kernel_qwen4_hc_gate_mix_vec4_one(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char  *w_up,
        device float       *mixed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    const uint n4 = rank >> 2;
    const float inv_hc = 1.0f / (float)hc;
    device const float4 *lo4 = (device const float4 *)(lo + (uint64_t)tok * rank);
    threadgroup float4 silu_sh[128];
    const bool use_sh = n4 <= 128u;
    if (use_sh) {
        for (uint i = tid; i < n4; i += ntg.x) {
            const float4 lv = lo4[i] * inv_hc;
            silu_sh[i] = float4(lv.x * core_moe_sigmoid(lv.x), lv.y * core_moe_sigmoid(lv.y),
                                lv.z * core_moe_sigmoid(lv.z), lv.w * core_moe_sigmoid(lv.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint d = tgpig.x * (ntg.x / 32u) + sgitg;
    if (d >= E) return;
    const uint s = tiisg >> 3, lane = tiisg & 7u;
    device const half4 *wr4 = (device const half4 *)((device const half *)w_up + (uint64_t)(s * E + d) * rank);
    float acc = 0.0f;
    uint idx = lane;
    if (use_sh) {
        for (; idx + 8u < n4; idx += 16u) {
            acc = qwen4_hc_dot4(acc, float4(wr4[idx]), silu_sh[idx]);
            acc = qwen4_hc_dot4(acc, float4(wr4[idx + 8u]), silu_sh[idx + 8u]);
        }
        if (idx < n4) acc = qwen4_hc_dot4(acc, float4(wr4[idx]), silu_sh[idx]);
    } else {
        for (; idx + 8u < n4; idx += 16u) {
            const float4 w0 = float4(wr4[idx]);
            const float4 w1 = float4(wr4[idx + 8u]);
            const float4 l0 = lo4[idx] * inv_hc;
            const float4 l1 = lo4[idx + 8u] * inv_hc;
            const float4 a0 = float4(l0.x * core_moe_sigmoid(l0.x), l0.y * core_moe_sigmoid(l0.y),
                                     l0.z * core_moe_sigmoid(l0.z), l0.w * core_moe_sigmoid(l0.w));
            const float4 a1 = float4(l1.x * core_moe_sigmoid(l1.x), l1.y * core_moe_sigmoid(l1.y),
                                     l1.z * core_moe_sigmoid(l1.z), l1.w * core_moe_sigmoid(l1.w));
            acc = qwen4_hc_dot4(acc, w0, a0);
            acc = qwen4_hc_dot4(acc, w1, a1);
        }
        if (idx < n4) {
            const float4 w0 = float4(wr4[idx]);
            const float4 l0 = lo4[idx] * inv_hc;
            const float4 a0 = float4(l0.x * core_moe_sigmoid(l0.x), l0.y * core_moe_sigmoid(l0.y),
                                     l0.z * core_moe_sigmoid(l0.z), l0.w * core_moe_sigmoid(l0.w));
            acc = qwen4_hc_dot4(acc, w0, a0);
        }
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float g = core_moe_sigmoid(acc) * xn[(uint64_t)tok * E * hc + s * E + d];
    g += simd_shuffle_xor(g, 8);
    g += simd_shuffle_xor(g, 16);
    if (tiisg == 0) mixed[(uint64_t)tok * E + d] = g * inv_hc;
}

/* layer: own: Qwen3.8's vectorized F16 hyper-connection gate mix across 2 to 8 rows sharing each half4 weight read */
template <short T>
kernel void kernel_qwen4_hc_gate_mix_vec4_rows(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char  *w_up,
        device float       *mixed,
        threadgroup float4 *silu_sh [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint n4 = rank >> 2;
    const float inv_hc = 1.0f / (float)hc;
    device const float4 *lo4 = (device const float4 *)lo;
    const uint total4 = (uint)T * n4;
    for (uint i = tid; i < total4; i += ntg.x) {
        const float4 x = lo4[i] * inv_hc;
        silu_sh[i] = float4(x.x * core_moe_sigmoid(x.x), x.y * core_moe_sigmoid(x.y),
                            x.z * core_moe_sigmoid(x.z), x.w * core_moe_sigmoid(x.w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = tgpig.x * (ntg.x / 32u) + sgitg;
    if (d >= E) return;
    const uint s = tiisg >> 3, lane = tiisg & 7u;
    device const half4 *wr4 = (device const half4 *)((device const half *)w_up + (uint64_t)(s * E + d) * rank);
    float acc[T];
#pragma unroll
    for (short t = 0; t < T; t++) acc[t] = 0.0f;
    uint idx = lane;
    for (; idx + 8u < n4; idx += 16u) {
        const float4 w0 = float4(wr4[idx]);
        const float4 w1 = float4(wr4[idx + 8u]);
#pragma unroll
        for (short t = 0; t < T; t++) {
            acc[t] = qwen4_hc_dot4(acc[t], w0, silu_sh[(uint)t * n4 + idx]);
            acc[t] = qwen4_hc_dot4(acc[t], w1, silu_sh[(uint)t * n4 + idx + 8u]);
        }
    }
    if (idx < n4) {
        const float4 w0 = float4(wr4[idx]);
#pragma unroll
        for (short t = 0; t < T; t++) {
            acc[t] = qwen4_hc_dot4(acc[t], w0, silu_sh[(uint)t * n4 + idx]);
        }
    }
#pragma unroll
    for (short t = 0; t < T; t++) {
        acc[t] += simd_shuffle_xor(acc[t], 1);
        acc[t] += simd_shuffle_xor(acc[t], 2);
        acc[t] += simd_shuffle_xor(acc[t], 4);
    }
    float v[T];
#pragma unroll
    for (short t = 0; t < T; t++) {
        v[t] = core_moe_sigmoid(acc[t]) * xn[(uint64_t)t * E * hc + s * E + d];
        v[t] += simd_shuffle_xor(v[t], 8);
        v[t] += simd_shuffle_xor(v[t], 16);
    }
    if (tiisg == 0) {
#pragma unroll
        for (short t = 0; t < T; t++) mixed[(uint64_t)t * E + d] = v[t] * inv_hc;
    }
}

#define QWEN4_HC_MIX_VEC4_ROWS_INSTANCE(T_) \
template [[host_name("kernel_qwen4_hc_gate_mix_vec4_rows" #T_)]] \
kernel void kernel_qwen4_hc_gate_mix_vec4_rows<T_>(constant ds4_metal_args_qwen4_hc_gate_mix &, \
        device const float *, device const float *, device const char *, device float *, \
        threadgroup float4 *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_MIX_VEC4_ROWS_INSTANCE(2) QWEN4_HC_MIX_VEC4_ROWS_INSTANCE(3) QWEN4_HC_MIX_VEC4_ROWS_INSTANCE(4)
QWEN4_HC_MIX_VEC4_ROWS_INSTANCE(5) QWEN4_HC_MIX_VEC4_ROWS_INSTANCE(6) QWEN4_HC_MIX_VEC4_ROWS_INSTANCE(7)
QWEN4_HC_MIX_VEC4_ROWS_INSTANCE(8)

/* layer: own: Qwen3.8's multi-column vectorized F16 hyper-connection gate mix (8 simdgroups, 2 or 4 columns/simdgroup, 0-ULP) */
template <short NR_D, short T>
kernel void kernel_qwen4_hc_gate_mix_vec4_nr_rows(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char  *w_up,
        device float       *mixed,
        threadgroup float4 *silu_sh [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint base_tok = (T == 1) ? tgpig.y : 0u;
    if (T == 1 && base_tok >= args.n_tokens) return;
    const uint n4 = rank >> 2;
    const float inv_hc = 1.0f / (float)hc;
    device const float4 *lo4 = (device const float4 *)(lo + (uint64_t)base_tok * rank);
    const uint total4 = (uint)T * n4;
    for (uint i = tid; i < total4; i += ntg.x) {
        const float4 x = lo4[i] * inv_hc;
        silu_sh[i] = float4(x.x * core_moe_sigmoid(x.x), x.y * core_moe_sigmoid(x.y),
                            x.z * core_moe_sigmoid(x.z), x.w * core_moe_sigmoid(x.w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d0 = (tgpig.x * (ntg.x / 32u) + sgitg) * (uint)NR_D;
    if (d0 >= E) return;
    const uint s = tiisg >> 3, lane = tiisg & 7u;
    device const half4 *wr4[NR_D];
#pragma unroll
    for (short r = 0; r < NR_D; r++) {
        const uint dr = min(d0 + (uint)r, E - 1u);
        wr4[r] = (device const half4 *)((device const half *)w_up + (uint64_t)(s * E + dr) * rank);
    }
    float acc[NR_D][T];
#pragma unroll
    for (short r = 0; r < NR_D; r++) {
#pragma unroll
        for (short t = 0; t < T; t++) acc[r][t] = 0.0f;
    }
    uint idx = lane;
    for (; idx + 8u < n4; idx += 16u) {
        float4 w0[NR_D], w1[NR_D];
#pragma unroll
        for (short r = 0; r < NR_D; r++) {
            w0[r] = float4(wr4[r][idx]);
            w1[r] = float4(wr4[r][idx + 8u]);
        }
#pragma unroll
        for (short t = 0; t < T; t++) {
            const float4 s0 = silu_sh[(uint)t * n4 + idx];
            const float4 s1 = silu_sh[(uint)t * n4 + idx + 8u];
#pragma unroll
            for (short r = 0; r < NR_D; r++) {
                acc[r][t] = qwen4_hc_dot4(acc[r][t], w0[r], s0);
                acc[r][t] = qwen4_hc_dot4(acc[r][t], w1[r], s1);
            }
        }
    }
    if (idx < n4) {
        float4 w0[NR_D];
#pragma unroll
        for (short r = 0; r < NR_D; r++) w0[r] = float4(wr4[r][idx]);
#pragma unroll
        for (short t = 0; t < T; t++) {
            const float4 s0 = silu_sh[(uint)t * n4 + idx];
#pragma unroll
            for (short r = 0; r < NR_D; r++) {
                acc[r][t] = qwen4_hc_dot4(acc[r][t], w0[r], s0);
            }
        }
    }
#pragma unroll
    for (short r = 0; r < NR_D; r++) {
        const uint d = d0 + (uint)r;
#pragma unroll
        for (short t = 0; t < T; t++) {
            acc[r][t] += simd_shuffle_xor(acc[r][t], 1);
            acc[r][t] += simd_shuffle_xor(acc[r][t], 2);
            acc[r][t] += simd_shuffle_xor(acc[r][t], 4);
            const uint row_tok = (T == 1) ? base_tok : (uint)t;
            float v = (d < E) ? core_moe_sigmoid(acc[r][t]) * xn[(uint64_t)row_tok * E * hc + s * E + d] : 0.0f;
            v += simd_shuffle_xor(v, 8);
            v += simd_shuffle_xor(v, 16);
            if (tiisg == 0 && d < E) mixed[(uint64_t)row_tok * E + d] = v * inv_hc;
        }
    }
}

#define QWEN4_HC_MIX_VEC4_NR_INSTANCE(NAME_, NR_, T_) \
template [[host_name(NAME_)]] \
kernel void kernel_qwen4_hc_gate_mix_vec4_nr_rows<NR_, T_>(constant ds4_metal_args_qwen4_hc_gate_mix &, \
        device const float *, device const float *, device const char *, device float *, \
        threadgroup float4 *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_MIX_VEC4_NR_INSTANCE("kernel_qwen4_hc_gate_mix_vec4_nr4_one", 4, 1)
QWEN4_HC_MIX_VEC4_NR_INSTANCE("kernel_qwen4_hc_gate_mix_vec4_nr4_rows2", 4, 2)
QWEN4_HC_MIX_VEC4_NR_INSTANCE("kernel_qwen4_hc_gate_mix_vec4_nr4_rows3", 4, 3)
QWEN4_HC_MIX_VEC4_NR_INSTANCE("kernel_qwen4_hc_gate_mix_vec4_nr4_rows4", 4, 4)
QWEN4_HC_MIX_VEC4_NR_INSTANCE("kernel_qwen4_hc_gate_mix_vec4_nr2_rows5", 2, 5)
QWEN4_HC_MIX_VEC4_NR_INSTANCE("kernel_qwen4_hc_gate_mix_vec4_nr2_rows6", 2, 6)
QWEN4_HC_MIX_VEC4_NR_INSTANCE("kernel_qwen4_hc_gate_mix_vec4_nr2_rows7", 2, 7)
QWEN4_HC_MIX_VEC4_NR_INSTANCE("kernel_qwen4_hc_gate_mix_vec4_nr2_rows8", 2, 8)

struct ds4_metal_args_qwen4_hc_down {
    uint32_t in_dim;
    uint32_t width;
    uint32_t dst_stride;
    uint32_t n_rows;
};

/* layer: own: Qwen3.8's 4-output-per-threadgroup F16 hyper-connection down projection across 1 to 8 rows (0-ULP reduction) */
template <short T>
kernel void kernel_qwen4_hc_down_f16_nr4_tok(
        constant ds4_metal_args_qwen4_hc_down & args,
        device const char  *src0,
        device const float *src1,
        device float       *dst,
        threadgroup float  *sh [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NR0 = 4;
    constexpr short NW  = 32;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = 4;

    const int nb = (int)args.in_dim / NB;
    const int r0 = (int)tgpig.x * NR0;
    if (r0 >= (int)args.width) return;
    const uint64_t row_bytes = (uint64_t)args.in_dim * sizeof(half);
    device const half  *ax[NR0];
    device const half4 *ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int wr = min(r0 + (int)row, (int)args.width - 1);
        ax[row]  = (device const half *)(src0 + (uint64_t)wr * row_bytes);
        ax4[row] = (device const half4 *)ax[row];
    }

    float sum[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t)
        FOR_UNROLL (short row = 0; row < NR0; ++row) sum[t][row] = 0.f;

    const short ix = tiisg / (NW / NF);
    const short il = tiisg % (NW / NF);
    const int ib0 = sgitg * NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG * NF) {
        half4 w[NR0][NF4];
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const half4 *xb4 = ax4[row] + (ib * NB + il * NF) / 4;
            FOR_UNROLL (short i = 0; i < NF4; ++i) w[row][i] = xb4[i];
        }
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device const float4 *yb4 = (device const float4 *)(src1 + (uint64_t)t * args.in_dim) +
                (ib * NB + il * NF) / 4;
            float4 yl4[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) yl4[i] = yb4[i];
            FOR_UNROLL (short row = 0; row < NR0; row++) {
                float sumr = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) sumr += dot(float4(w[row][i]), yl4[i]);
                sum[t][row] += sumr;
            }
        }
    }

    for (int i = nb * NB + sgitg * NW + tiisg; i < (int)args.in_dim; i += NW * NSG) {
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            const half wrv = ax[row][i];
            FOR_UNROLL (short t = 0; t < T; ++t) {
                sum[t][row] += wrv * src1[(uint64_t)t * args.in_dim + (uint)i];
            }
        }
    }

    if (NSG == 1) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device float *dst_f32 = dst + (uint64_t)t * args.dst_stride;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + (int)row < (int)args.width) {
                    const float tot = simd_sum(sum[t][row]);
                    if (tiisg == 0) dst_f32[r0 + (int)row] = tot;
                }
            }
        }
        return;
    }

    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) sh[(t * NR0 + row) * NW + tiisg] = 0.0f;
            sum[t][row] = simd_sum(sum[t][row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                sh[(t * NR0 + row) * NW + sgitg] = sum[t][row];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device float *dst_f32 = dst + (uint64_t)t * args.dst_stride;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + (int)row < (int)args.width) {
                    const float tot = simd_sum(sh[(t * NR0 + row) * NW + tiisg]);
                    if (tiisg == 0) dst_f32[r0 + (int)row] = tot;
                }
            }
        }
    }
}

#define QWEN4_HC_DOWN_NR4_INSTANCE(T_) \
template [[host_name("kernel_qwen4_hc_down_f16_nr4_tok" #T_)]] \
kernel void kernel_qwen4_hc_down_f16_nr4_tok<T_>(constant ds4_metal_args_qwen4_hc_down &, \
        device const char *, device const float *, device float *, threadgroup float *, \
        uint3, ushort, ushort);
QWEN4_HC_DOWN_NR4_INSTANCE(1) QWEN4_HC_DOWN_NR4_INSTANCE(2) QWEN4_HC_DOWN_NR4_INSTANCE(3) QWEN4_HC_DOWN_NR4_INSTANCE(4)
QWEN4_HC_DOWN_NR4_INSTANCE(5) QWEN4_HC_DOWN_NR4_INSTANCE(6) QWEN4_HC_DOWN_NR4_INSTANCE(7) QWEN4_HC_DOWN_NR4_INSTANCE(8)

struct ds4_metal_args_qwen4_hc_combine {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t pad0;
};

template <typename S>
kernel void kernel_qwen4_hc_combine_impl(
        constant ds4_metal_args_qwen4_hc_combine & args,
        device S           *R,
        device const float *out,
        device const float *inj,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint d = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    threadgroup float wgt[8];
    if (tid < args.n_hc) {
        wgt[tid] = qwen4_hc_inject_weight(inj + (uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS * args.n_hc, args.n_hc, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (args.pad0) {
        const uint E4 = args.n_embd >> 2;
        if (d >= E4) return;
        const float4 o = ((device const float4 *)(out + (uint64_t)tok * args.n_embd))[d];
        device S *r = R + (uint64_t)tok * args.n_embd * args.n_hc;
        for (uint s = 0; s < args.n_hc; s++) {
            device S *rs = r + s * args.n_embd + (d << 2);
            if constexpr (metal::is_same_v<S, float>) {
                *(device float4 *)rs = *(device float4 *)rs + wgt[s] * o;
            } else {
                const float4 rv = float4(*(device bfloat4 *)rs) + wgt[s] * o;
                *(device bfloat4 *)rs = bfloat4(rv);
            }
        }
        return;
    }
    if (d >= args.n_embd) return;
    const float o = out[(uint64_t)tok * args.n_embd + d];
    device S *r = R + (uint64_t)tok * args.n_embd * args.n_hc;
    for (uint s = 0; s < args.n_hc; s++) r[s * args.n_embd + d] = (S)((float)r[s * args.n_embd + d] + wgt[s] * o);
}

template [[host_name("kernel_qwen4_hc_combine")]] kernel void kernel_qwen4_hc_combine_impl<float>(
        constant ds4_metal_args_qwen4_hc_combine &, device float *, device const float *, device const float *,
        uint3, ushort, ushort3);
template [[host_name("kernel_qwen4_hc_combine_sbf16")]] kernel void kernel_qwen4_hc_combine_impl<bfloat>(
        constant ds4_metal_args_qwen4_hc_combine &, device bfloat *, device const float *, device const float *,
        uint3, ushort, ushort3);

struct ds4_metal_args_qwen4_mv_combine {
    uint32_t n_embd;
    uint32_t n_hc;
};

static inline void qwen4_mv_combine_add(
        constant ds4_metal_args_mul_mv & args,
        device const char *dst,
        device float *R,
        device const float *inj,
        constant ds4_metal_args_qwen4_mv_combine & hc,
        uint tok, int r0, ushort tiisg) {
    const uint E = hc.n_embd, n_hc = hc.n_hc;
    const uint n_part = n_hc * QWEN4_HC_CHUNKS;
    device const float *out = (device const float *)dst + (uint64_t)tok * args.ne0;
    device float *r = R + (uint64_t)tok * E * n_hc;
    device const float *part = inj + (uint64_t)tok * n_part * n_hc;
    float mine[8][2];
    for (uint s = 0; s < n_hc; s++) {
        mine[s][0] = tiisg < n_part ? part[tiisg * n_hc + s] : 0.0f;
        mine[s][1] = 32u + tiisg < n_part ? part[(32u + tiisg) * n_hc + s] : 0.0f;
    }
    float wgt[8];
    for (uint s = 0; s < n_hc; s++) {
        float a = 0.0f;
        for (uint src = 0; src < n_part; src++)
            a += simd_broadcast(mine[s][src >> 5], (ushort)(src & 31u));
        wgt[s] = 2.0f * core_moe_sigmoid(a / (float)n_hc);
    }
    const uint row = tiisg / n_hc, s = tiisg % n_hc;
    if (row < N_R0_Q8_0 && r0 + (int)row < args.ne01) {
        const float o = out[r0 + row];
        r[s * E + r0 + row] += wgt[s] * o;
    }
}

/* layer: own: Qwen3.8's hyper-connection add after its Q8_0 output projection */
kernel void kernel_qwen4_mv_q8_0_hc_combine(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device float       *R,
        device const float *inj,
        constant ds4_metal_args_qwen4_mv_combine & hc,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    if (sgitg != 0) return;
    qwen4_mv_combine_add(args, dst, R, inj, hc, tgpig.y, (int)(tgpig.x * N_R0_Q8_0), tiisg);
}

/* layer: own: Qwen3.8's hyper-connection add after its Q8_0 output projection, the rows reading the weight once */
template <short T>
kernel void kernel_qwen4_mv_q8_0_hc_combine_rows(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device float       *R,
        device const float *inj,
        constant ds4_metal_args_qwen4_mv_combine & hc,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T>(args, (uint)args.ne0, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    if (sgitg != 0) return;
    for (short t = 0; t < T; t++) qwen4_mv_combine_add(args, dst, R, inj, hc, (uint)t, (int)(tgpig.x * N_R0_Q8_0), tiisg);
}

#define QWEN4_MV_COMBINE_ROWS_INSTANCE(T_) \
template [[host_name("kernel_qwen4_mv_q8_0_hc_combine_tok" #T_)]] \
kernel void kernel_qwen4_mv_q8_0_hc_combine_rows<T_>(constant ds4_metal_args_mul_mv &, device const char *, \
        device const char *, device char *, device float *, device const float *, \
        constant ds4_metal_args_qwen4_mv_combine &, threadgroup char *, uint3, ushort, ushort);
QWEN4_MV_COMBINE_ROWS_INSTANCE(2) QWEN4_MV_COMBINE_ROWS_INSTANCE(3) QWEN4_MV_COMBINE_ROWS_INSTANCE(4)
QWEN4_MV_COMBINE_ROWS_INSTANCE(5) QWEN4_MV_COMBINE_ROWS_INSTANCE(6) QWEN4_MV_COMBINE_ROWS_INSTANCE(7)
QWEN4_MV_COMBINE_ROWS_INSTANCE(8)

struct ds4_metal_args_qwen4_conv_stream {
    uint32_t n_tokens;
    uint32_t n_channels;
    uint32_t conv_kernel;
    uint32_t apply_silu;
};

kernel void kernel_qwen4_conv_stream(
        constant ds4_metal_args_qwen4_conv_stream & args,
        device float       *x,
        device float       *state,
        device const float *weight,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    if (c >= args.n_channels) return;
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;

    float win[3];
    for (uint t = 0; t + 1 < K; t++) win[t] = state[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        const float raw = x[tok * C + c];
        float acc = taps[K - 1] * raw;
        for (uint t = 0; t + 1 < K; t++) acc += taps[t] * win[t];
        for (uint t = 0; t + 2 < K; t++) win[t] = win[t + 1];
        win[K - 2] = raw;
        x[tok * C + c] = args.apply_silu ? core_moe_silu(acc) : acc;
    }
    for (uint t = 0; t + 1 < K; t++) state[t * C + c] = win[t];
}

struct ds4_metal_args_qwen4_conv_stream_rows {
    uint32_t n_rows;
    uint32_t n_channels;
    uint32_t conv_kernel;
    uint32_t apply_silu;
    uint32_t state_stride;
    uint32_t x_stride;
    uint32_t pad0;
    uint32_t pad1;
};

kernel void kernel_qwen4_conv_stream_rows(
        constant ds4_metal_args_qwen4_conv_stream_rows & args,
        device float       *x,
        device float       *state,
        device const float *weight,
        device const uint  *slots,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    const uint row = tgpig.y;
    if (c >= args.n_channels || row >= args.n_rows) return;
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;

    device float *st = state + (uint64_t)slots[row] * args.state_stride;
    device float *xr = x + (uint64_t)row * args.x_stride;

    float win[3];
    for (uint t = 0; t + 1 < K; t++) win[t] = st[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];

    const float raw = xr[c];
    float acc = taps[K - 1] * raw;
    for (uint t = 0; t + 1 < K; t++) acc += taps[t] * win[t];
    for (uint t = 0; t + 2 < K; t++) win[t] = win[t + 1];
    win[K - 2] = raw;
    xr[c] = args.apply_silu ? core_moe_silu(acc) : acc;
    for (uint t = 0; t + 1 < K; t++) st[t * C + c] = win[t];
}

struct ds4_metal_qwen4_gdn_row {
    uint64_t state;
    uint64_t hist;
    uint64_t snap_state;
    uint64_t snap_hist;
    uint64_t snap2_state;
    uint64_t snap2_hist;
    uint32_t row0;
    uint32_t n_tok;
    uint32_t pad0;
    uint32_t pad1;
};

kernel void kernel_qwen4_conv_stream_rows2(
        constant ds4_metal_args_qwen4_conv_stream_rows & args,
        device float       *x,
        device const float *weight,
        device const ds4_metal_qwen4_gdn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    const uint r = tgpig.y;
    if (c >= args.n_channels || r >= args.n_rows) return;
    const ds4_metal_qwen4_gdn_row e = rows[r];
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;
    device float *st = reinterpret_cast<device float *>(e.hist);
    float win[3];
    for (uint t = 0; t + 1 < K; t++) win[t] = st[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];
    for (uint tok = 0; tok < e.n_tok; tok++) {
        device float *xr = x + (uint64_t)(e.row0 + tok) * args.x_stride;
        const float raw = xr[c];
        float acc = taps[K - 1] * raw;
        for (uint t = 0; t + 1 < K; t++) acc += taps[t] * win[t];
        for (uint t = 0; t + 2 < K; t++) win[t] = win[t + 1];
        win[K - 2] = raw;
        xr[c] = args.apply_silu ? core_moe_silu(acc) : acc;
        if (tok == 0 && e.snap_hist) {
            device float *sh = reinterpret_cast<device float *>(e.snap_hist);
            for (uint t = 0; t + 1 < K; t++) sh[t * C + c] = win[t];
        } else if (tok == 1 && e.snap2_hist) {
            device float *sh = reinterpret_cast<device float *>(e.snap2_hist);
            for (uint t = 0; t + 1 < K; t++) sh[t * C + c] = win[t];
        }
    }
    for (uint t = 0; t + 1 < K; t++) st[t * C + c] = win[t];
}

#define QWEN4_CONV_BLOCK 64u
kernel void kernel_qwen4_conv_halo(
        constant ds4_metal_args_qwen4_conv_stream &args,
        device const float *x, device const float *state, device float *halo,
        uint gid [[thread_position_in_grid]]) {
    const uint C = args.n_channels, H = args.conv_kernel - 1u;
    const uint blocks = 1u + (args.n_tokens - 1u) / QWEN4_CONV_BLOCK;
    if (gid >= (uint64_t)blocks * H * C) return;
    const uint block = gid / (H * C), t = gid / C % H, c = gid % C;
    halo[gid] = block == 0 ? state[t * C + c] : x[(uint64_t)(block * QWEN4_CONV_BLOCK - H + t) * C + c];
}

kernel void kernel_qwen4_conv_blocked(
        constant ds4_metal_args_qwen4_conv_stream &args,
        device float *x, device float *state, device const float *weight,
        device const float *halo,
        uint gid [[thread_position_in_grid]]) {
    const uint C = args.n_channels, K = args.conv_kernel;
    const uint c = gid % C, block = gid / C, start = block * QWEN4_CONV_BLOCK;
    if (start >= args.n_tokens) return;
    float win[3], taps[4];
    for (uint t = 0; t + 1u < K; t++) win[t] = halo[((uint64_t)block * (K - 1u) + t) * C + c];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];
    const uint end = start + min(QWEN4_CONV_BLOCK, args.n_tokens - start);
    for (uint tok = start; tok < end; tok++) {
        const float raw = x[(uint64_t)tok * C + c];
        float acc = taps[K - 1u] * raw;
        for (uint t = 0; t + 1u < K; t++) acc += taps[t] * win[t];
        for (uint t = 0; t + 2u < K; t++) win[t] = win[t + 1u];
        win[K - 2u] = raw;
        x[(uint64_t)tok * C + c] = args.apply_silu ? core_moe_silu(acc) : acc;
    }
    if (end == args.n_tokens) for (uint t = 0; t + 1u < K; t++) state[t * C + c] = win[t];
}

struct ds4_metal_args_qwen4_gdn_prep {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
};

kernel void kernel_qwen4_gdn_prep(
        constant ds4_metal_args_qwen4_gdn_prep & args,
        device float       *qkv,
        device float       *a,
        device float       *b,
        device const float *ssm_a,
        device const float *dt_bias,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_k_head || tok >= args.n_tokens) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint conv_dim = 2 * args.n_k_head * D + args.n_v_head * D;
    device float *q = qkv + (uint64_t)tok * conv_dim + h * D + tiisg * npt;
    device float *k = q + args.n_k_head * D;

    float sq = 0.0f, sk = 0.0f;
    for (uint i = 0; i < npt; i++) {
        sq += q[i] * q[i];
        sk += k[i] * k[i];
    }
    sq = simd_sum(sq);
    sk = simd_sum(sk);
    const float qs = rsqrt(sq + 1e-6f) * rsqrt((float)D);
    const float ks = rsqrt(sk + 1e-6f);
    for (uint i = 0; i < npt; i++) {
        q[i] *= qs;
        k[i] *= ks;
    }
    if (h == 0) {
        device float *ga = a + (uint64_t)tok * args.n_v_head;
        device float *gb = b + (uint64_t)tok * args.n_v_head;
        for (uint j = tiisg; j < args.n_v_head; j += 32) {
            ga[j] = exp(ssm_a[j] * qwen4_softplus(ga[j] + dt_bias[j]));
            gb[j] = core_moe_sigmoid(gb[j]);
        }
    }
}

struct ds4_metal_args_qwen4_gdn_scan {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t snap_tok;
    uint32_t snap2_tok;
    uint32_t snap3_tok;
    uint32_t pad;
};

kernel void kernel_qwen4_gdn_scan(
        constant ds4_metal_args_qwen4_gdn_scan & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device float       *state,
        device float       *out,
        device float       *snap_state,
        device float       *snap2_state,
        device float       *snap3_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv = tgpig.x;
    const uint h = tgpig.y;
    if (dv >= args.head_dim || h >= args.n_v_head) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint dk0 = tiisg * npt;
    const uint kh = (args.pad + h) % args.n_k_head;
    const uint conv_dim = 2 * args.n_k_head * D + args.n_v_head * D;

    float s[4];
    device float *srow = state + ((uint64_t)h * D + dv) * D + dk0;
    device float *snaprow = snap_state + ((uint64_t)h * D + dv) * D + dk0;
    device float *snap2row = snap2_state + ((uint64_t)h * D + dv) * D + dk0;
    device float *snap3row = snap3_state + ((uint64_t)h * D + dv) * D + dk0;
    for (uint i = 0; i < npt; i++) s[i] = srow[i];

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        device const float *q = qkv + (uint64_t)tok * conv_dim + kh * D + dk0;
        device const float *k = q + args.n_k_head * D;
        device const float *v = qkv + (uint64_t)tok * conv_dim + 2 * args.n_k_head * D + h * D;
        const float g = ga[(uint64_t)tok * args.n_v_head + h];
        const float beta = gb[(uint64_t)tok * args.n_v_head + h];

        float u = 0.0f;
        for (uint i = 0; i < npt; i++) {
            s[i] *= g;
            u += s[i] * k[i];
        }
        u = simd_sum(u);
        const float delta = (v[dv] - u) * beta;
        float o = 0.0f;
        for (uint i = 0; i < npt; i++) {
            s[i] += k[i] * delta;
            o += s[i] * q[i];
        }
        o = simd_sum(o);
        if (tiisg == 0) out[((uint64_t)tok * args.n_v_head + h) * D + dv] = o;
        if (tok == args.snap_tok) {
            for (uint i = 0; i < npt; i++) snaprow[i] = s[i];
        }
        if (tok == args.snap2_tok) {
            for (uint i = 0; i < npt; i++) snap2row[i] = s[i];
        }
        if (tok == args.snap3_tok) {
            for (uint i = 0; i < npt; i++) snap3row[i] = s[i];
        }
    }
    for (uint i = 0; i < npt; i++) srow[i] = s[i];
}

struct ds4_metal_args_qwen4_gdn_scan_rows {
    uint32_t n_rows;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t state_stride;
    uint32_t qkv_stride;
    uint32_t out_stride;
    uint32_t pad0;
};

kernel void kernel_qwen4_gdn_scan_rows(
        constant ds4_metal_args_qwen4_gdn_scan_rows & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device float       *state,
        device float       *out,
        device const uint  *slots,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv0 = (tgpig.x * (ntg.x / 32) + sgitg) * 4;
    const uint h = tgpig.y;
    const uint row = tgpig.z;
    if (dv0 >= args.head_dim || h >= args.n_v_head || row >= args.n_rows) return;
    const uint D = 128, dk0 = tiisg * 4;
    const uint kh = (args.pad0 + h) % args.n_k_head;

    device float *srow = state + (uint64_t)slots[row] * args.state_stride +
                         ((uint64_t)h * D + dv0) * D + dk0;
    device const float *base = qkv + (uint64_t)row * args.qkv_stride;
    const float4 q = *(device const float4 *)(base + kh * D + dk0);
    const float4 k = *(device const float4 *)(base + (args.n_k_head + kh) * D + dk0);
    const float4 v = *(device const float4 *)(base + 2 * args.n_k_head * D + h * D + dv0);
    const float g = ga[(uint64_t)row * args.n_v_head + h];
    const float beta = gb[(uint64_t)row * args.n_v_head + h];

    float4 s[4];
    for (uint r = 0; r < 4; r++) s[r] = *(device const float4 *)(srow + r * D);
    float u[4], o[4];
    for (uint r = 0; r < 4; r++) { s[r] *= g; u[r] = dot(s[r], k); }
    for (uint r = 0; r < 4; r++) u[r] = simd_sum(u[r]);
    for (uint r = 0; r < 4; r++) { s[r] += k * ((v[r] - u[r]) * beta); o[r] = dot(s[r], q); }
    for (uint r = 0; r < 4; r++) o[r] = simd_sum(o[r]);
    if (tiisg == 0) {
        *(device float4 *)(out + (uint64_t)row * args.out_stride + (uint64_t)h * D + dv0) =
            float4(o[0], o[1], o[2], o[3]);
    }
    for (uint r = 0; r < 4; r++) *(device float4 *)(srow + r * D) = s[r];
}

kernel void kernel_qwen4_gdn_scan_rows2(
        constant ds4_metal_args_qwen4_gdn_scan_rows & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device float       *out,
        device const ds4_metal_qwen4_gdn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv0 = (tgpig.x * (ntg.x / 32) + sgitg) * 4;
    const uint h = tgpig.y;
    const uint r = tgpig.z;
    if (dv0 >= args.head_dim || h >= args.n_v_head || r >= args.n_rows) return;
    const ds4_metal_qwen4_gdn_row e = rows[r];
    const uint D = 128, dk0 = tiisg * 4;
    const uint kh = (args.pad0 + h) % args.n_k_head;
    const uint64_t at = ((uint64_t)h * D + dv0) * D + dk0;
    device float *srow = reinterpret_cast<device float *>(e.state) + at;
    float4 s[4];
    for (uint i = 0; i < 4; i++) s[i] = *(device const float4 *)(srow + i * D);
    for (uint tok = 0; tok < e.n_tok; tok++) {
        const uint row = e.row0 + tok;
        device const float *base = qkv + (uint64_t)row * args.qkv_stride;
        const float4 q = *(device const float4 *)(base + kh * D + dk0);
        const float4 k = *(device const float4 *)(base + (args.n_k_head + kh) * D + dk0);
        const float4 v = *(device const float4 *)(base + 2 * args.n_k_head * D + h * D + dv0);
        const float g = ga[(uint64_t)row * args.n_v_head + h];
        const float beta = gb[(uint64_t)row * args.n_v_head + h];
        float u[4], o[4];
        for (uint i = 0; i < 4; i++) { s[i] *= g; u[i] = dot(s[i], k); }
        for (uint i = 0; i < 4; i++) u[i] = simd_sum(u[i]);
        for (uint i = 0; i < 4; i++) { s[i] += k * ((v[i] - u[i]) * beta); o[i] = dot(s[i], q); }
        for (uint i = 0; i < 4; i++) o[i] = simd_sum(o[i]);
        if (tiisg == 0) {
            *(device float4 *)(out + (uint64_t)row * args.out_stride + (uint64_t)h * D + dv0) =
                float4(o[0], o[1], o[2], o[3]);
        }
        if (tok == 0 && e.snap_state) {
            device float *snaprow = reinterpret_cast<device float *>(e.snap_state) + at;
            for (uint i = 0; i < 4; i++) *(device float4 *)(snaprow + i * D) = s[i];
        } else if (tok == 1 && e.snap2_state) {
            device float *snaprow = reinterpret_cast<device float *>(e.snap2_state) + at;
            for (uint i = 0; i < 4; i++) *(device float4 *)(snaprow + i * D) = s[i];
        }
    }
    for (uint i = 0; i < 4; i++) *(device float4 *)(srow + i * D) = s[i];
}

struct ds4_metal_args_qwen4_gdn_scan_out_rows {
    uint32_t n_rows;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t qkv_stride;
    uint32_t out_stride;
    float    eps;
    uint32_t pad0;
};

/* layer: own: Qwen3.8's batched gated delta-net scan and gated RMS-norm fused per (value head, session) */
kernel void kernel_qwen4_gdn_scan_out_rows(
        constant ds4_metal_args_qwen4_gdn_scan_out_rows & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device const float *z,
        device const float *norm_w,
        device float       *out,
        device const ds4_metal_qwen4_gdn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint r = tgpig.y;
    if (h >= args.n_v_head || r >= args.n_rows) return;
    const ds4_metal_qwen4_gdn_row e = rows[r];
    const uint D = 128u, dk0 = (uint)tiisg * 4u;
    const uint kh = (args.pad0 + h) % args.n_k_head;
    const uint nsg = ntg.x / 32u;
    threadgroup float sh_o[3][128];

    float4 qv[3], kv[3];
    float gv[3], bv[3];
    for (uint tok = 0; tok < e.n_tok; tok++) {
        const uint row = e.row0 + tok;
        device const float *base = qkv + (uint64_t)row * args.qkv_stride;
        qv[tok] = *(device const float4 *)(base + kh * D + dk0);
        kv[tok] = *(device const float4 *)(base + (args.n_k_head + kh) * D + dk0);
        gv[tok] = ga[(uint64_t)row * args.n_v_head + h];
        bv[tok] = gb[(uint64_t)row * args.n_v_head + h];
    }

    for (uint blk = sgitg; blk < 32u; blk += nsg) {
        const uint dv0 = blk * 4u;
        const uint64_t at = ((uint64_t)h * D + dv0) * D + dk0;
        device float *srow = reinterpret_cast<device float *>(e.state) + at;
        float4 s[4];
        for (uint i = 0; i < 4u; i++) s[i] = *(device const float4 *)(srow + i * D);
        for (uint tok = 0; tok < e.n_tok; tok++) {
            const uint row = e.row0 + tok;
            const float4 v = *(device const float4 *)(qkv + (uint64_t)row * args.qkv_stride +
                                                      2u * args.n_k_head * D + h * D + dv0);
            float u[4], o[4];
            for (uint i = 0; i < 4u; i++) { s[i] *= gv[tok]; u[i] = dot(s[i], kv[tok]); }
            for (uint i = 0; i < 4u; i++) u[i] = simd_sum(u[i]);
            for (uint i = 0; i < 4u; i++) { s[i] += kv[tok] * ((v[i] - u[i]) * bv[tok]); o[i] = dot(s[i], qv[tok]); }
            for (uint i = 0; i < 4u; i++) o[i] = simd_sum(o[i]);
            if (tiisg == 0) {
                for (uint i = 0; i < 4u; i++) sh_o[tok][dv0 + i] = o[i];
            }
            if (tok == 0 && e.snap_state) {
                device float *snaprow = reinterpret_cast<device float *>(e.snap_state) + at;
                for (uint i = 0; i < 4u; i++) *(device float4 *)(snaprow + i * D) = s[i];
            } else if (tok == 1 && e.snap2_state) {
                device float *snaprow = reinterpret_cast<device float *>(e.snap2_state) + at;
                for (uint i = 0; i < 4u; i++) *(device float4 *)(snaprow + i * D) = s[i];
            }
        }
        for (uint i = 0; i < 4u; i++) *(device float4 *)(srow + i * D) = s[i];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint HD = args.head_dim;
    const uint npt = HD / 32u;
    for (uint tok = sgitg; tok < e.n_tok; tok += nsg) {
        const uint row = e.row0 + tok;
        const uint64_t base = (uint64_t)row * args.out_stride + (uint64_t)h * HD + tiisg * npt;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) ss += sh_o[tok][tiisg * npt + i] * sh_o[tok][tiisg * npt + i];
        ss = simd_sum(ss);
        const float rr = rsqrt(ss / (float)HD + args.eps);
        for (uint i = 0; i < npt; i++) {
            const float v = sh_o[tok][tiisg * npt + i] * rr * norm_w[tiisg * npt + i] * core_moe_sigmoid(z[base + i]);
            out[base + i] = v;
        }
    }
}

kernel void kernel_qwen4_gdn_scan_r4(
        constant ds4_metal_args_qwen4_gdn_scan & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device float       *state,
        device float       *out,
        device float       *snap_state,
        device float       *snap2_state,
        device float       *snap3_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv0 = (tgpig.x * (ntg.x / 32) + sgitg) * 4;
    const uint h = tgpig.y;
    if (dv0 >= args.head_dim || h >= args.n_v_head) return;
    const uint D = 128, dk0 = tiisg * 4;
    const uint kh = (args.pad + h) % args.n_k_head;
    const uint conv_dim = 2 * args.n_k_head * D + args.n_v_head * D;

    float4 s[4];
    device float *srow = state + ((uint64_t)h * D + dv0) * D + dk0;
    device float *snaprow = snap_state + ((uint64_t)h * D + dv0) * D + dk0;
    device float *snap2row = snap2_state + ((uint64_t)h * D + dv0) * D + dk0;
    device float *snap3row = snap3_state + ((uint64_t)h * D + dv0) * D + dk0;
    for (uint r = 0; r < 4; r++) s[r] = *(device const float4 *)(srow + r * D);

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        device const float *base = qkv + (uint64_t)tok * conv_dim;
        const float4 q = *(device const float4 *)(base + kh * D + dk0);
        const float4 k = *(device const float4 *)(base + (args.n_k_head + kh) * D + dk0);
        const float4 v = *(device const float4 *)(base + 2 * args.n_k_head * D + h * D + dv0);
        const float g = ga[(uint64_t)tok * args.n_v_head + h];
        const float beta = gb[(uint64_t)tok * args.n_v_head + h];
        float u[4], o[4];
        for (uint r = 0; r < 4; r++) { s[r] *= g; u[r] = dot(s[r], k); }
        for (uint r = 0; r < 4; r++) u[r] = simd_sum(u[r]);
        for (uint r = 0; r < 4; r++) { s[r] += k * ((v[r] - u[r]) * beta); o[r] = dot(s[r], q); }
        for (uint r = 0; r < 4; r++) o[r] = simd_sum(o[r]);
        if (tiisg == 0) {
            *(device float4 *)(out + ((uint64_t)tok * args.n_v_head + h) * D + dv0) = float4(o[0], o[1], o[2], o[3]);
        }
        if (tok == args.snap_tok) {
            for (uint r = 0; r < 4; r++) *(device float4 *)(snaprow + r * D) = s[r];
        }
        if (tok == args.snap2_tok) {
            for (uint r = 0; r < 4; r++) *(device float4 *)(snap2row + r * D) = s[r];
        }
        if (tok == args.snap3_tok) {
            for (uint r = 0; r < 4; r++) *(device float4 *)(snap3row + r * D) = s[r];
        }
    }
    for (uint r = 0; r < 4; r++) *(device float4 *)(srow + r * D) = s[r];
}

struct ds4_metal_args_qwen4_gdn_out {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t head_dim;
    float    eps;
    uint32_t write_half;
    uint32_t f32_from;
};

kernel void kernel_qwen4_gdn_out(
        constant ds4_metal_args_qwen4_gdn_out & args,
        device float       *o,
        device const float *z,
        device const float *weight,
        device half        *o_h,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint64_t base = ((uint64_t)tok * args.n_head + h) * D + tiisg * npt;
    float ss = 0.0f;
    for (uint i = 0; i < npt; i++) ss += o[base + i] * o[base + i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)D + args.eps);
    const bool f32 = tok >= args.f32_from;
    for (uint i = 0; i < npt; i++) {
        const float v = o[base + i] * r * weight[tiisg * npt + i] * core_moe_sigmoid(z[base + i]);
        if (f32) o[base + i] = v;
        if (args.write_half) o_h[base + i] = (half)v;
    }
}

struct ds4_metal_args_qwen4_ple_gate {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    float    eps;
};

template <typename S>
kernel void kernel_qwen4_ple_gate_impl(
        constant ds4_metal_args_qwen4_ple_gate & args,
        device const S     *R,
        device const float *key,
        device const float *value,
        device const float *g_key,
        device const float *g_query,
        device const float *g_conv,
        device float       *gated,
        device float       *normed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float red[4][32];

    device const float *kr = key + ((uint64_t)tok * args.n_hc + s) * E;
    device const S *rr = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *gk = g_key + s * E;
    device const float *gq = g_query + s * E;
    device float *gd = gated + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *val = value + (uint64_t)tok * E;
    device float *nd = normed + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *gc = g_conv + s * E;

    if (E <= 10u * nth) {
        float kv[10], rv[10], gv[10];
        float sk = 0.0f, sr = 0.0f;
        uint j = 0;
        for (uint i = tid; i < E; i += nth, j++) {
            const float k0 = kr[i];
            const float r0 = (float)rr[i];
            kv[j] = k0;
            rv[j] = r0;
            sk += k0 * k0;
            sr += r0 * r0;
        }
        sk = simd_sum(sk);
        sr = simd_sum(sr);
        if (tiisg == 0) { red[0][sgitg] = sk; red[1][sgitg] = sr; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tk = 0.0f, tr = 0.0f;
        for (uint g = 0; g < nsg; g++) { tk += red[0][g]; tr += red[1][g]; }
        const float ik = rsqrt(tk / (float)E + args.eps);
        const float ir = rsqrt(tr / (float)E + args.eps);
        float dot = 0.0f;
        j = 0;
        for (uint i = tid; i < E; i += nth, j++) dot += (kv[j] * ik * gk[i]) * (rv[j] * ir * gq[i]);
        dot = simd_sum(dot);
        if (tiisg == 0) red[2][sgitg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float td = 0.0f;
        for (uint g = 0; g < nsg; g++) td += red[2][g];
        float gsc = td * rsqrt((float)E);
        const float mag = sqrt(max(fabs(gsc), 1e-6f));
        gsc = core_moe_sigmoid(gsc > 0.0f ? mag : (gsc < 0.0f ? -mag : 0.0f));
        float sg = 0.0f;
        j = 0;
        for (uint i = tid; i < E; i += nth, j++) {
            const float v = gsc * val[i];
            gv[j] = v;
            gd[i] = v;
            sg += v * v;
        }
        sg = simd_sum(sg);
        if (tiisg == 0) red[3][sgitg] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tg = 0.0f;
        for (uint g = 0; g < nsg; g++) tg += red[3][g];
        const float ig = rsqrt(tg / (float)E + args.eps);
        j = 0;
        for (uint i = tid; i < E; i += nth, j++) nd[i] = gv[j] * ig * gc[i];
        return;
    }

    float sk = 0.0f, sr = 0.0f;
    for (uint i = tid; i < E; i += nth) {
        sk += kr[i] * kr[i];
        sr += (float)rr[i] * (float)rr[i];
    }
    sk = simd_sum(sk);
    sr = simd_sum(sr);
    if (tiisg == 0) { red[0][sgitg] = sk; red[1][sgitg] = sr; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tk = 0.0f, tr = 0.0f;
    for (uint g = 0; g < nsg; g++) { tk += red[0][g]; tr += red[1][g]; }
    const float ik = rsqrt(tk / (float)E + args.eps);
    const float ir = rsqrt(tr / (float)E + args.eps);
    float dot = 0.0f;
    for (uint i = tid; i < E; i += nth) dot += (kr[i] * ik * gk[i]) * ((float)rr[i] * ir * gq[i]);
    dot = simd_sum(dot);
    if (tiisg == 0) red[2][sgitg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float td = 0.0f;
    for (uint g = 0; g < nsg; g++) td += red[2][g];
    float gsc = td * rsqrt((float)E);
    const float mag = sqrt(max(fabs(gsc), 1e-6f));
    gsc = core_moe_sigmoid(gsc > 0.0f ? mag : (gsc < 0.0f ? -mag : 0.0f));
    float sg = 0.0f;
    for (uint i = tid; i < E; i += nth) {
        const float v = gsc * val[i];
        gd[i] = v;
        sg += v * v;
    }
    sg = simd_sum(sg);
    if (tiisg == 0) red[3][sgitg] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tg = 0.0f;
    for (uint g = 0; g < nsg; g++) tg += red[3][g];
    const float ig = rsqrt(tg / (float)E + args.eps);
    for (uint i = tid; i < E; i += nth) nd[i] = gd[i] * ig * gc[i];
}

#define QWEN4_PLE_GATE_INSTANCE(NAME, S) \
template [[host_name(NAME)]] kernel void kernel_qwen4_ple_gate_impl<S>( \
        constant ds4_metal_args_qwen4_ple_gate &, device const S *, device const float *, device const float *, \
        device const float *, device const float *, device const float *, device float *, device float *, \
        uint3, ushort, ushort3, ushort, ushort);
QWEN4_PLE_GATE_INSTANCE("kernel_qwen4_ple_gate", float)
QWEN4_PLE_GATE_INSTANCE("kernel_qwen4_ple_gate_sbf16", bfloat)

struct ds4_metal_args_qwen4_ple_conv {
    uint32_t n_tokens;
    uint32_t n_channels;
    uint32_t conv_kernel;
    uint32_t dilation;
    uint32_t weight_f16;
    uint32_t snap_tok;
    uint32_t snap2_tok;
    uint32_t snap3_tok;
};

template <typename S>
static inline void qwen4_ple_conv_one(
        device S           *R,
        device const float *gated,
        device const float *normed,
        device float       *history,
        device const char  *weight,
        device float       *snap_history,
        device float       *snap2_history,
        device float       *snap3_history,
        uint n_tokens, uint C, uint K, uint dil, uint weight_f16,
        uint snap_tok, uint snap2_tok, uint snap3_tok, uint c) {
    if (c >= C) return;
    const uint H = (K - 1) * dil;

    float hist[9];
    for (uint t = 0; t < H; t++) hist[t] = history[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = (weight_f16 ? (float)((device const half *)weight)[c * K + t] : ((device const float *)weight)[c * K + t]);

    for (uint tok = 0; tok < n_tokens; tok++) {
        const float cur = normed[tok * C + c];
        float acc = taps[K - 1] * cur;
        for (uint k = 0; k + 1 < K; k++) acc += taps[k] * hist[H - (K - 1 - k) * dil];
        for (uint t = 0; t + 1 < H; t++) hist[t] = hist[t + 1];
        hist[H - 1] = cur;
        if constexpr (metal::is_same_v<S, float>) R[tok * C + c] += gated[tok * C + c] + core_moe_silu(acc);
        else R[tok * C + c] = (S)((float)R[tok * C + c] + (gated[tok * C + c] + core_moe_silu(acc)));
        if (tok == snap_tok) {
            for (uint t = 0; t < H; t++) snap_history[t * C + c] = hist[t];
        }
        if (tok == snap2_tok) {
            for (uint t = 0; t < H; t++) snap2_history[t * C + c] = hist[t];
        }
        if (tok == snap3_tok) {
            for (uint t = 0; t < H; t++) snap3_history[t * C + c] = hist[t];
        }
    }
    for (uint t = 0; t < H; t++) history[t * C + c] = hist[t];
}

struct ds4_metal_args_qwen4_ple_rows {
    ulong mult[8];
    uint head_offset[64];
    uint head_vocab[64];
    int prev[8];
    uint n_ngram;
    uint per;
    uint n_heads;
    int eos;
    uint n_tokens;
    uint width;
    uint pad0;
    uint pad1;
};

/* layer: own: Qwen3.8's n-gram ids hashed from the history and a round's tokens, each id's BF16 table row widened and a non-finite row flagged, as qwen4_ple_step and qwen4_ngram_read do on the host */
kernel void kernel_qwen4_ple_rows(
        constant ds4_metal_args_qwen4_ple_rows & args,
        device const int    *tokens,
        device const ushort *table,
        device float        *out,
        device atomic_uint  *bad,
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]],
        uint2 ntg [[threads_per_threadgroup]]) {
    const uint h = tg.x, t = tg.y;
    if (h >= args.n_heads || t >= args.n_tokens) return;
    int ctx[8];
    ctx[0] = tokens[t];
    bool cut = false;
    for (uint s = 1; s < args.n_ngram; s++) {
        const int prior = s <= t ? tokens[t - s] : args.prev[s - 1u - t];
        const int v = cut ? args.eos : prior;
        cut = cut || v == args.eos;
        ctx[s] = cut ? args.eos : v;
    }
    const uint n = h / args.per + 2u;
    ulong mixed = ulong(long(ctx[0])) * args.mult[0];
    for (uint j = 1; j < n; j++) mixed ^= ulong(long(ctx[j])) * args.mult[j];
    const uint id = uint(mixed % ulong(args.head_vocab[h])) + args.head_offset[h];
    device const ushort *src = table + ulong(id) * args.width;
    device float *dst = out + (ulong(t) * args.n_heads + h) * args.width;
    bool finite = true;
    for (uint i = tid; i < args.width; i += ntg.x) {
        const uint bits = uint(src[i]) << 16;
        finite = finite && (bits & 0x7f800000u) != 0x7f800000u;
        dst[i] = as_type<float>(bits);
    }
    if (!finite) atomic_store_explicit(bad, 1u, memory_order_relaxed);
}

struct ds4_metal_args_qwen4_ple_gather {
    ulong table_rows;
    uint n_heads;
    uint n_rows;
    uint width;
    uint pad0;
};

/* layer: own: Qwen3.8's batched n-gram rows gathered by host-hashed ids, each BF16 table row widened and a non-finite or out-of-range row flagged, as qwen4_ngram_read does on the host */
kernel void kernel_qwen4_ple_gather(
        constant ds4_metal_args_qwen4_ple_gather & args,
        device const uint   *ids,
        device const ushort *table,
        device float        *out,
        device atomic_uint  *bad,
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]],
        uint2 ntg [[threads_per_threadgroup]]) {
    const uint h = tg.x, r = tg.y;
    if (h >= args.n_heads || r >= args.n_rows) return;
    const ulong slot = ulong(r) * args.n_heads + h;
    const uint id = ids[slot];
    if (ulong(id) >= args.table_rows) {
        if (tid == 0) atomic_store_explicit(bad, 1u, memory_order_relaxed);
        return;
    }
    device const ushort *src = table + ulong(id) * args.width;
    device float *dst = out + slot * args.width;
    bool finite = true;
    for (uint i = tid; i < args.width; i += ntg.x) {
        const uint bits = uint(src[i]) << 16;
        finite = finite && (bits & 0x7f800000u) != 0x7f800000u;
        dst[i] = as_type<float>(bits);
    }
    if (!finite) atomic_store_explicit(bad, 1u, memory_order_relaxed);
}

/* layer: own: Qwen3.8's n-gram convolution */
template <typename S>
kernel void kernel_qwen4_ple_conv_impl(
        constant ds4_metal_args_qwen4_ple_conv & args,
        device S           *R,
        device const float *gated,
        device const float *normed,
        device float       *history,
        device const char  *weight,
        device float       *snap_history,
        device float       *snap2_history,
        device float       *snap3_history,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    qwen4_ple_conv_one<S>(R, gated, normed, history, weight, snap_history, snap2_history, snap3_history,
                          args.n_tokens, args.n_channels, args.conv_kernel, args.dilation, args.weight_f16,
                          args.snap_tok, args.snap2_tok, args.snap3_tok, tgpig.x * ntg.x + tid);
}

#define QWEN4_PLE_CONV_INSTANCE(NAME, S) \
template [[host_name(NAME)]] kernel void kernel_qwen4_ple_conv_impl<S>( \
        constant ds4_metal_args_qwen4_ple_conv &, device S *, device const float *, device const float *, \
        device float *, device const char *, device float *, device float *, device float *, uint3, ushort, ushort3);
QWEN4_PLE_CONV_INSTANCE("kernel_qwen4_ple_conv", float)
QWEN4_PLE_CONV_INSTANCE("kernel_qwen4_ple_conv_sbf16", bfloat)

/* layer: own: Qwen4 2D parallel dilated PLE depthwise conv prefill */
template <typename S>
kernel void kernel_qwen4_ple_conv_2d_impl(
        constant ds4_metal_args_qwen4_ple_conv & args,
        device S           *R,
        device const float *gated,
        device const float *normed,
        device const float *history,
        device const char  *weight,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    const uint C = args.n_channels;
    if (c >= C) return;
    const uint K = args.conv_kernel, dil = args.dilation, H = (K - 1u) * dil;
    const uint tok0 = tgpig.y * 4u;
    const uint tok1 = min(args.n_tokens, tok0 + 4u);
    float taps[4];
    for (uint k = 0; k < K; k++) {
        taps[k] = args.weight_f16 ? (float)((device const half *)weight)[(uint64_t)c * K + k]
                                  : ((device const float *)weight)[(uint64_t)c * K + k];
    }
    for (uint tok = tok0; tok < tok1; tok++) {
        const uint64_t tc = (uint64_t)tok * C + c;
        float acc = taps[K - 1u] * normed[tc];
        for (uint k = 0; k + 1u < K; k++) {
            const uint back = (K - 1u - k) * dil;
            const float hv = tok >= back ? normed[(uint64_t)(tok - back) * C + c]
                                         : history[(uint64_t)(H + tok - back) * C + c];
            acc += taps[k] * hv;
        }
        if constexpr (metal::is_same_v<S, float>) R[tc] += gated[tc] + core_moe_silu(acc);
        else R[tc] = (S)((float)R[tc] + (gated[tc] + core_moe_silu(acc)));
    }
}

template [[host_name("kernel_qwen4_ple_conv_2d")]]
kernel void kernel_qwen4_ple_conv_2d_impl<float>(
        constant ds4_metal_args_qwen4_ple_conv &, device float *, device const float *, device const float *,
        device const float *, device const char *, uint3, ushort, ushort3);
template [[host_name("kernel_qwen4_ple_conv_2d_sbf16")]]
kernel void kernel_qwen4_ple_conv_2d_impl<bfloat>(
        constant ds4_metal_args_qwen4_ple_conv &, device bfloat *, device const float *, device const float *,
        device const float *, device const char *, uint3, ushort, ushort3);

/* layer: own: Qwen4 PLE dilated conv history tail update */
kernel void kernel_qwen4_ple_conv_hist_update(
        constant ds4_metal_args_qwen4_ple_conv & args,
        device const float *normed,
        device float       *history,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    const uint C = args.n_channels;
    if (c >= C) return;
    const uint H = (args.conv_kernel - 1u) * args.dilation;
    const uint N = args.n_tokens;
    for (uint t = 0; t < H; t++) {
        const uint src_tok = N - H + t;
        history[(uint64_t)t * C + c] = normed[(uint64_t)src_tok * C + c];
    }
}

struct ds4_metal_args_qwen4_ple_conv_rows {
    uint32_t n_rows;
    uint32_t n_channels;
    uint32_t conv_kernel;
    uint32_t dilation;
    uint32_t weight_f16;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

/* layer: own: Qwen3.8's n-gram convolution, each session's rows of a batch through the one-row kernel's own code */
template <typename S>
kernel void kernel_qwen4_ple_conv_rows_impl(
        constant ds4_metal_args_qwen4_ple_conv_rows & args,
        device S           *R,
        device const float *gated,
        device const float *normed,
        device const char  *weight,
        device const ds4_metal_qwen4_gdn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint r = tgpig.y;
    if (r >= args.n_rows) return;
    const ds4_metal_qwen4_gdn_row e = rows[r];
    const uint64_t at = (uint64_t)e.row0 * args.n_channels;
    device float *hist = reinterpret_cast<device float *>(e.hist);
    device float *snap = e.snap_hist ? reinterpret_cast<device float *>(e.snap_hist) : hist;
    device float *snap2 = e.snap2_hist ? reinterpret_cast<device float *>(e.snap2_hist) : hist;
    qwen4_ple_conv_one<S>(R + at, gated + at, normed + at, hist, weight, snap, snap2, hist,
                          e.n_tok, args.n_channels, args.conv_kernel, args.dilation, args.weight_f16,
                          e.snap_hist ? 0u : 0xffffffffu, e.snap2_hist ? 1u : 0xffffffffu, 0xffffffffu,
                          tgpig.x * ntg.x + tid);
}

#define QWEN4_PLE_CONV_ROWS_INSTANCE(NAME, S) \
template [[host_name(NAME)]] kernel void kernel_qwen4_ple_conv_rows_impl<S>( \
        constant ds4_metal_args_qwen4_ple_conv_rows &, device S *, device const float *, device const float *, \
        device const char *, device const ds4_metal_qwen4_gdn_row *, uint3, ushort, ushort3);
QWEN4_PLE_CONV_ROWS_INSTANCE("kernel_qwen4_ple_conv_rows", float)
QWEN4_PLE_CONV_ROWS_INSTANCE("kernel_qwen4_ple_conv_rows_sbf16", bfloat)

struct ds4_metal_args_qwen4_router {
    uint32_t n_tokens;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t gate_type;
    uint32_t in_dim;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

#define QWEN4_ROUTER_MAX_EXPERT 512
#define QWEN4_ROUTER_MAX_USED 16
#define QWEN4_ROUTER_LANE_MAX 2

kernel void kernel_qwen4_router_topk(
        constant ds4_metal_args_qwen4_router & args,
        device const float *logits,
        device int32_t     *selected,
        device float       *weights,
        device const float *x,
        device const char  *w_gate,
        device float       *shared_gate,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint NE = args.n_expert;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float redf[32];
    threadgroup float redg[32];
    threadgroup float cand_v[8 * QWEN4_ROUTER_MAX_USED];
    threadgroup int cand_i[8 * QWEN4_ROUTER_MAX_USED];
    device const float *lg = logits + (uint64_t)tok * NE;
    float gpart = 0.0f;
    if (args.in_dim && args.gate_type == 0 && (args.in_dim % 4) == 0) {
        device const float4 *w4 = (device const float4 *)w_gate;
        device const float4 *x4 = (device const float4 *)(x + (uint64_t)tok * args.in_dim);
        const uint n4 = args.in_dim / 4;
        float4 acc4 = 0.0f;
        for (uint i = tid; i < n4; i += nth) acc4 += w4[i] * x4[i];
        gpart = acc4.x + acc4.y + acc4.z + acc4.w;
        gpart = simd_sum(gpart);
    } else if (args.in_dim && sgitg == nsg - 1) {
        gpart = core_row_dot(w_gate, x + (uint64_t)tok * args.in_dim, args.gate_type, args.in_dim, tiisg);
    }
    if (args.in_dim && tiisg == 0) redg[sgitg] = gpart;

    float mine[QWEN4_ROUTER_LANE_MAX];
    float mx = -3.0e38f;
    for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
        const uint e = (uint)sgitg * 32 + tiisg + 32 * nsg * k;
        mine[k] = e < NE ? lg[e] : -3.0e38f;
        mx = max(mx, mine[k]);
    }
    mx = simd_max(mx);
    if (tiisg == 0) redf[sgitg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = redf[0];
    for (uint g = 1; g < nsg; g++) mx = max(mx, redf[g]);
    if (args.in_dim && tid == 0) {
        float gl = 0.0f;
        for (uint g = 0; g < nsg; g++) gl += redg[g];
        shared_gate[tok] = gl;
    }
    float sum = 0.0f;
    for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
        const uint e = (uint)sgitg * 32 + tiisg + 32 * nsg * k;
        mine[k] = e < NE ? exp(mine[k] - mx) : -1.0f;
        if (e < NE) sum += mine[k];
    }
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) redf[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint g = 0; g < nsg; g++) sum += redf[g];
    const float inv = 1.0f / sum;
    for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) if (mine[k] >= 0.0f) mine[k] *= inv;

    for (uint r = 0; r < args.n_used; r++) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
        for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
            if (mine[k] > bv) { bv = mine[k]; bi = (int)((uint)sgitg * 32 + tiisg + 32 * nsg * k); }
        }
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (tiisg == 0) { cand_v[sgitg * args.n_used + r] = bv; cand_i[sgitg * args.n_used + r] = bi; }
        for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
            if ((int)((uint)sgitg * 32 + tiisg + 32 * nsg * k) == bi) mine[k] = -1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        const uint n_cand = nsg * args.n_used;
        float cv[4];
        int ci[4];
        for (uint j = 0; j < 4; j++) {
            const uint c = tiisg + 32 * j;
            cv[j] = c < n_cand ? cand_v[c] : -1.0f;
            ci[j] = c < n_cand ? cand_i[c] : 0x7fffffff;
        }
        float wsum = 0.0f;
        for (uint r = 0; r < args.n_used; r++) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
            for (uint j = 0; j < 4; j++) {
                if (cv[j] > bv || (cv[j] == bv && ci[j] < bi)) { bv = cv[j]; bi = ci[j]; }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            for (uint j = 0; j < 4; j++) if (ci[j] == bi) cv[j] = -1.0f;
            if (tiisg == 0) {
                selected[(uint64_t)tok * args.n_used + r] = bi;
                weights[(uint64_t)tok * args.n_used + r] = bv;
            }
            wsum += bv;
        }
        if (tiisg < args.n_used) weights[(uint64_t)tok * args.n_used + tiisg] /= wsum;
    }
}

/* layer: own: Qwen3.8's raw-logit top-k router with vectorized float4 loads, 1 barrier and parallel winner softmax */
kernel void kernel_qwen4_router_topk_fast(
        constant ds4_metal_args_qwen4_router & args,
        device const float *logits,
        device int32_t     *selected,
        device float       *weights,
        device const float *x,
        device const char  *w_gate,
        device float       *shared_gate,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint NE = args.n_expert;
    const uint nth = ntg.x;
    const uint nsg = nth / 32u;
    threadgroup float redg[4];
    threadgroup float cand_v[4 * QWEN4_ROUTER_MAX_USED];
    threadgroup int cand_i[4 * QWEN4_ROUTER_MAX_USED];
    device const float *lg = logits + (uint64_t)tok * NE;

    float gpart = 0.0f;
    if (args.in_dim && args.gate_type == 0u && (args.in_dim & 3u) == 0u) {
        device const float4 *w4 = (device const float4 *)w_gate;
        device const float4 *x4 = (device const float4 *)(x + (uint64_t)tok * args.in_dim);
        const uint n4 = args.in_dim >> 2;
        float4 acc4 = 0.0f;
        for (uint i = tid; i < n4; i += nth) acc4 = fma(w4[i], x4[i], acc4);
        gpart = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
    } else if (args.in_dim && args.gate_type == 1u && (args.in_dim & 3u) == 0u) {
        device const half4 *w4 = (device const half4 *)w_gate;
        device const float4 *x4 = (device const float4 *)(x + (uint64_t)tok * args.in_dim);
        const uint n4 = args.in_dim >> 2;
        float4 acc4 = 0.0f;
        for (uint i = tid; i < n4; i += nth) acc4 = fma(float4(w4[i]), x4[i], acc4);
        gpart = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
    } else if (args.in_dim && sgitg == nsg - 1u) {
        gpart = core_row_dot(w_gate, x + (uint64_t)tok * args.in_dim, args.gate_type, args.in_dim, tiisg);
    }
    if (args.in_dim && tiisg == 0) redg[sgitg] = gpart;

    float mine[4];
    int midx[4];
    const uint base_e = (uint)tid * 4u;
    if ((NE & 3u) == 0u && base_e + 4u <= NE) {
        const float4 v4 = *(device const float4 *)(lg + base_e);
        mine[0] = v4.x; mine[1] = v4.y; mine[2] = v4.z; mine[3] = v4.w;
        midx[0] = (int)base_e; midx[1] = (int)(base_e + 1u);
        midx[2] = (int)(base_e + 2u); midx[3] = (int)(base_e + 3u);
    } else {
        for (uint k = 0; k < 4u; k++) {
            const uint e = base_e + k;
            mine[k] = e < NE ? lg[e] : -INFINITY;
            midx[k] = e < NE ? (int)e : 0x7fffffff;
        }
    }

    for (uint r = 0; r < args.n_used; r++) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (uint k = 0; k < 4u; k++) {
            if (mine[k] > bv || (mine[k] == bv && midx[k] < bi)) { bv = mine[k]; bi = midx[k]; }
        }
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (tiisg == 0) {
            cand_v[sgitg * args.n_used + r] = bv;
            cand_i[sgitg * args.n_used + r] = bi;
        }
        for (uint k = 0; k < 4u; k++) {
            if (midx[k] == bi) { mine[k] = -INFINITY; midx[k] = 0x7fffffff; }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (args.in_dim && tid == 0) {
        float gl = 0.0f;
        for (uint g = 0; g < nsg; g++) gl += redg[g];
        shared_gate[tok] = gl;
    }
    if (sgitg == 0) {
        const uint n_cand = nsg * args.n_used;
        float cv[2];
        int ci[2];
        for (uint j = 0; j < 2u; j++) {
            const uint c = (uint)tiisg + 32u * j;
            cv[j] = c < n_cand ? cand_v[c] : -INFINITY;
            ci[j] = c < n_cand ? cand_i[c] : 0x7fffffff;
        }
        float my_v = -INFINITY;
        int my_i = 0;
        float mx = -INFINITY;
        for (uint r = 0; r < args.n_used; r++) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (uint j = 0; j < 2u; j++) {
                if (cv[j] > bv || (cv[j] == bv && ci[j] < bi)) { bv = cv[j]; bi = ci[j]; }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            for (uint j = 0; j < 2u; j++) {
                if (ci[j] == bi) { cv[j] = -INFINITY; ci[j] = 0x7fffffff; }
            }
            if (r == 0u) mx = bv;
            if ((uint)tiisg == r) { my_v = bv; my_i = bi; }
        }
        const float ew = (uint)tiisg < args.n_used ? exp(my_v - mx) : 0.0f;
        const float wsum = simd_sum(ew);
        if ((uint)tiisg < args.n_used) {
            selected[(uint64_t)tok * args.n_used + tiisg] = my_i;
            weights[(uint64_t)tok * args.n_used + tiisg] = ew / wsum;
        }
    }
}

struct ds4_metal_qwen4_attn_row {
    uint64_t k_cache;
    uint64_t v_cache;
    uint64_t ik_cache;
    uint64_t block_key;
    uint64_t pos3;
    uint32_t pos;
    uint32_t n_blocks;
    uint32_t use_sel;
    uint32_t pad0;
};

static inline void qwen4_rope_neox_mrope_simd(threadgroup float *row, uint n_rot, uint4 p3,
                                              constant float *freq, float mscale, ushort tiisg) {
    const uint nh = n_rot >> 1;
    for (uint i = tiisg; i < nh; i += 32u) {
        const uint m = i % 3u;
        const uint pos = m == 0u ? p3.x : (m == 1u ? p3.y : p3.z);
        const float theta = (float)pos * freq[i];
        const float c = cos(theta) * mscale, s = sin(theta) * mscale;
        const float x0 = row[i], x1 = row[i + nh];
        row[i] = x0 * c - x1 * s;
        row[i + nh] = x0 * s + x1 * c;
    }
}

static inline void qwen4_attn_prep_slot_fast(
        constant ds4_metal_args_core_attn_prep &args, uint slot, uint tok, uint pos, uint4 p3,
        device const float *qg, device const float *kproj, device const float *vproj,
        device const float *iq, device const float *ik,
        device const float *g_q, device const float *g_k, device const float *g_iq,
        device float *q_out, device float *gate_out, device half *k_cache, device half *v_cache,
        device float *iq_out, device float *ik_cache, threadgroup float *row, ushort tiisg) {
    const uint H = args.n_head, Hkv = args.n_head_kv, D = args.head_dim;
    const uint Hi = args.n_idx_head, Di = args.idx_dim;
    float v[8];

    if (slot < H) {
        const uint npt = D / 32u;
        device const float *src = qg + ((uint64_t)tok * H + slot) * 2u * D;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)D + args.eps);
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i] * r * g_q[tiisg * npt + i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        qwen4_rope_neox_mrope_simd(row, args.n_rot, p3, args.rope_freq, args.rope_mscale, tiisg);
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
        const uint npt = D / 32u;
        device const float *src = kproj + ((uint64_t)tok * Hkv + h) * D;
        device const float *vs = vproj + ((uint64_t)tok * Hkv + h) * D;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)D + args.eps);
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i] * r * g_k[tiisg * npt + i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        qwen4_rope_neox_mrope_simd(row, args.n_rot, p3, args.rope_freq, args.rope_mscale, tiisg);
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
        const uint npt = Di / 32u;
        device const float *src = iq + ((uint64_t)tok * Hi + h) * Di;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)Di + args.eps);
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i] * r * g_iq[tiisg * npt + i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        qwen4_rope_neox_mrope_simd(row, args.n_rot, p3, args.rope_freq, args.rope_mscale, tiisg);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float *dq = iq_out + ((uint64_t)tok * Hi + h) * Di;
        for (uint i = 0; i < npt; i++) dq[tiisg * npt + i] = row[tiisg * npt + i];
        return;
    }
    {
        const uint npt = Di / 32u;
        device const float *src = ik + (uint64_t)tok * Di;
        device float *dst = ik_cache + (uint64_t)pos * Di;
        for (uint i = 0; i < npt; i++) dst[tiisg * npt + i] = src[tiisg * npt + i];
    }
}

kernel void kernel_qwen4_attn_prep_rows(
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
        device float       *iq_out,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint r = tgpig.y;
    if (r >= args.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    threadgroup float row[576];
    core_attn_prep_slot(args, tgpig.x, r, e.pos, reinterpret_cast<device const uint4 *>(e.pos3)[e.pos],
                        qg, kproj, vproj, iq, ik, g_q, g_k, g_iq, q_out, gate_out,
                        reinterpret_cast<device half *>(e.k_cache), reinterpret_cast<device half *>(e.v_cache),
                        iq_out, reinterpret_cast<device float *>(e.ik_cache), row, tiisg);
}

/* layer: own: Qwen3.8's batched attention prep with 32-lane parallel mRoPE */
kernel void kernel_qwen4_attn_prep_rows_fast(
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
        device float       *iq_out,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint r = tgpig.y;
    if (r >= args.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    threadgroup float row[256];
    qwen4_attn_prep_slot_fast(args, tgpig.x, r, e.pos, reinterpret_cast<device const uint4 *>(e.pos3)[e.pos],
                              qg, kproj, vproj, iq, ik, g_q, g_k, g_iq, q_out, gate_out,
                              reinterpret_cast<device half *>(e.k_cache), reinterpret_cast<device half *>(e.v_cache),
                              iq_out, reinterpret_cast<device float *>(e.ik_cache), row, tiisg);
}

struct ds4_metal_args_qwen4_attn_prep_block {
    ds4_metal_args_core_attn_prep prep;
    uint32_t ratio;
    uint32_t pad0;
};

/* layer: own: Qwen3.8's batched attention prep with 32-lane parallel mRoPE and fused QSA block-key pooling */
kernel void kernel_qwen4_attn_prep_block_rows(
        constant ds4_metal_args_qwen4_attn_prep_block & args,
        device const float *qg,
        device const float *kproj,
        device const float *vproj,
        device const float *iq,
        device const float *ik,
        device const float *g_q,
        device const float *g_k,
        device const float *g_iq,
        device const float *g_ik,
        device float       *q_out,
        device float       *gate_out,
        device float       *iq_out,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint r = tgpig.y;
    if (r >= args.prep.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    threadgroup float row[256];
    const uint ik_slot = args.prep.n_head + args.prep.n_head_kv + args.prep.n_idx_head;
    if (tgpig.x < ik_slot) {
        qwen4_attn_prep_slot_fast(args.prep, tgpig.x, r, e.pos, reinterpret_cast<device const uint4 *>(e.pos3)[e.pos],
                                  qg, kproj, vproj, iq, ik, g_q, g_k, g_iq, q_out, gate_out,
                                  reinterpret_cast<device half *>(e.k_cache), reinterpret_cast<device half *>(e.v_cache),
                                  iq_out, reinterpret_cast<device float *>(e.ik_cache), row, tiisg);
        return;
    }
    const uint Di = args.prep.idx_dim;
    const uint npt = Di / 32u;
    device const float *src = ik + (uint64_t)r * Di;
    device float *ik_cache = reinterpret_cast<device float *>(e.ik_cache);
    device float *dst = ik_cache + (uint64_t)e.pos * Di;
    float cur[4];
    for (uint i = 0; i < npt; i++) {
        cur[i] = src[tiisg * npt + i];
        dst[tiisg * npt + i] = cur[i];
    }
    if (args.ratio == 0u || (e.pos + 1u) % args.ratio != 0u) return;
    const uint b = e.pos / args.ratio;
    float v[4];
    for (uint i = 0; i < npt; i++) {
        float acc = 0.0f;
        for (uint t = 0; t + 1u < args.ratio; t++) {
            acc += ik_cache[((uint64_t)b * args.ratio + t) * Di + tiisg * npt + i];
        }
        acc += cur[i];
        v[i] = acc / (float)args.ratio;
    }
    float ss = 0.0f;
    for (uint i = 0; i < npt; i++) ss += v[i] * v[i];
    ss = simd_sum(ss);
    const float rr = rsqrt(ss / (float)Di + args.prep.eps);
    for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i] * rr * g_ik[tiisg * npt + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 bp3 = reinterpret_cast<device const uint4 *>(e.pos3)[b * args.ratio];
    qwen4_rope_neox_mrope_simd(row, args.prep.n_rot, bp3, args.prep.rope_freq, args.prep.rope_mscale, tiisg);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half *bk_dst = reinterpret_cast<device half *>(e.block_key) + (uint64_t)b * Di;
    for (uint i = 0; i < npt; i++) bk_dst[tiisg * npt + i] = (half)row[tiisg * npt + i];
}

struct ds4_metal_args_qwen4_idx_block {
    uint32_t block0;
    uint32_t n_blocks;
    uint32_t ratio;
    uint32_t idx_dim;
    uint32_t n_rot;
    float    rope_base;
    float    eps;
    uint32_t pad0;
    float    rope_mscale;
    float    rope_freq[32];
};

static inline void qwen4_idx_block_key_one(
        constant ds4_metal_args_qwen4_idx_block &args, uint b,
        device const float *ik_cache, device const float *g_ik, device const uint4 *pos3,
        device half *block_key, threadgroup float *row, ushort tiisg) {
    const uint Di = args.idx_dim;
    const uint npt = Di / 32;
    float v[4];
    for (uint i = 0; i < npt; i++) {
        float acc = 0.0f;
        for (uint t = 0; t < args.ratio; t++) acc += ik_cache[((uint64_t)b * args.ratio + t) * Di + tiisg * npt + i];
        v[i] = acc / (float)args.ratio;
    }
    float ss = 0.0f;
    for (uint i = 0; i < npt; i++) ss += v[i] * v[i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)Di + args.eps);
    for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i] * r * g_ik[tiisg * npt + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    qwen4_rope_neox_mrope_simd(row, args.n_rot, pos3[b * args.ratio], args.rope_freq, args.rope_mscale, tiisg);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half *dst = block_key + (uint64_t)b * Di;
    for (uint i = 0; i < npt; i++) dst[tiisg * npt + i] = (half)row[tiisg * npt + i];
}

/* layer: own: Qwen3.8's QSA block keys, its pooled indexer format */
kernel void kernel_qwen4_idx_block_key(
        constant ds4_metal_args_qwen4_idx_block & args,
        device const float *ik_cache,
        device const float *g_ik,
        device const uint4 *pos3,
        device half        *block_key,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (tgpig.x >= args.n_blocks) return;
    threadgroup float row[128];
    qwen4_idx_block_key_one(args, args.block0 + tgpig.x, ik_cache, g_ik, pos3, block_key, row, tiisg);
}

/* layer: own: Qwen3.8's QSA block keys, its pooled indexer format */
kernel void kernel_qwen4_idx_block_key_rows(
        constant ds4_metal_args_qwen4_idx_block & args,
        device const float *g_ik,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (tgpig.x >= args.n_blocks) return;
    const ds4_metal_qwen4_attn_row e = rows[tgpig.x];
    if ((e.pos + 1u) % args.ratio != 0u) return;
    threadgroup float row[128];
    qwen4_idx_block_key_one(args, e.pos / args.ratio, reinterpret_cast<device const float *>(e.ik_cache), g_ik,
                            reinterpret_cast<device const uint4 *>(e.pos3),
                            reinterpret_cast<device half *>(e.block_key), row, tiisg);
}

kernel void kernel_qwen4_idx_score_rows(
        constant ds4_metal_args_core_indexer_block_scores & args,
        device const float *iq,
        device float       *score,
        device uint        *tile_max,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float qs[4 * 128];
    const uint r = tgpig.y;
    const uint nq = args.n_idx_head * args.idx_dim;
    if (r >= args.n_tokens || nq > 4u * 128u || (args.idx_dim & 3u) != 0u) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    if (!e.use_sel) return;
    const uint n_tiles = (args.n_blocks + 7u) / 8u;
    core_indexer_block_scores_vec_row(args, tgpig.x * ntg.x + tid, args.n_blocks, e.n_blocks,
                                      iq + (uint64_t)r * nq, reinterpret_cast<device const half *>(e.block_key),
                                      score + (uint64_t)r * args.n_blocks, tile_max + (uint64_t)r * n_tiles,
                                      qs, tid, ntg, tiisg);
}

kernel void kernel_qwen4_idx_select_rows(
        constant ds4_metal_args_core_indexer_topk_radix & args,
        device const float *score,
        device const uint  *tile_max,
        device int32_t     *sel,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint r = tgpig.x;
    if (r >= args.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    if (!e.use_sel) return;
    const uint stride = args.n_blocks, tiles_stride = (stride + 7u) / 8u;
    threadgroup atomic_uint hist[256];
    threadgroup uint scan[32];
    threadgroup uint found[2];
    threadgroup uint keys[CORE_TOPK_RADIX_PRE_TILES * 8];
    threadgroup ushort tiles[CORE_TOPK_RADIX_PRE_TILES];
    threadgroup uint total_surv;
    core_indexer_topk_radix_pre_row(e.n_blocks, args.top_k, score + (uint64_t)r * stride,
                                    tile_max + (uint64_t)r * tiles_stride, sel + (uint64_t)r * args.top_k,
                                    ntg.x, tid, sgitg, tiisg, hist, scan, found, keys, tiles, total_surv);
}

kernel void kernel_qwen4_idx_expand_rows(
        constant ds4_metal_args_core_expand_block_selection & args,
        device const int32_t *sel_blocks,
        device int32_t       *sel_tokens,
        device uint32_t      *n_sel,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint r = tgpig.x;
    if (r >= args.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    if (!e.use_sel) return;
    core_expand_block_selection_row(args, e.pos,
                                    sel_blocks + (uint64_t)r * args.n_sel_blocks,
                                    sel_tokens + (uint64_t)r * args.sel_stride, n_sel + r, tid, ntg);
}

template <uint NPT, uint NSG = CORE_GQA_ATTN_NSG, uint HPS = CORE_GQA_ATTN_HPS>
kernel void kernel_qwen4_attn_decode_rows(
        constant ds4_metal_args_core_gqa_attn & args,
        device const float   *q,
        device const float   *gate,
        device const int32_t *sel_tokens,
        device const uint32_t *n_sel,
        device float         *out,
        device float         *part,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint split = tgpig.x;
    const uint kvh = tgpig.y;
    const uint r = tgpig.z;
    if (kvh >= args.n_head_kv || r >= args.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    const uint n_keys = e.use_sel ? args.sel_stride : e.pos + 1u;
    const uint2 sp = core_gqa_attn_row_splits(n_keys, args.keys_per_split, args.n_splits);
    if (split >= sp.x) return;
    const uint n = e.use_sel ? n_sel[r] : e.pos + 1u;
    core_gqa_attn_decode_tile<NPT, NSG, HPS>(args, split, kvh, r, n, sp.x, sp.y, args.n_splits, e.use_sel != 0, q, gate,
                                             reinterpret_cast<device const half *>(e.k_cache),
                                             reinterpret_cast<device const half *>(e.v_cache),
                                             sel_tokens + (uint64_t)r * args.sel_stride, out, part, sgitg, tiisg);
}

template <uint NPT, bool MAX16 = false>
kernel void kernel_qwen4_attn_merge_rows(
        constant ds4_metal_args_core_gqa_attn & args,
        device const float *part,
        device const float *gate,
        device float       *out,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tgpig.x;
    const uint r = tgpig.y;
    if (h >= args.n_head || r >= args.n_tokens || tid >= NPT * 32) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    const uint n_keys = e.use_sel ? args.sel_stride : e.pos + 1u;
    const uint2 sp = core_gqa_attn_row_splits(n_keys, args.keys_per_split, args.n_splits);
    if (sp.x == 1u) return;
    core_gqa_attn_merge_wide_head<NPT, MAX16>(args, h, r, sp.x, args.n_splits, part, gate, out, tid);
}

#define QWEN4_ATTN_ROWS_INSTANCE(NPT_) \
template [[host_name("kernel_qwen4_attn_decode_rows_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_decode_rows<NPT_, 4, 3>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device const int32_t *, device const uint32_t *, device float *, device float *, \
        device const ds4_metal_qwen4_attn_row *, uint3, ushort, ushort); \
template [[host_name("kernel_qwen4_attn_decode_rows_6x2_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_decode_rows<NPT_, 6, 2>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device const int32_t *, device const uint32_t *, device float *, device float *, \
        device const ds4_metal_qwen4_attn_row *, uint3, ushort, ushort); \
template [[host_name("kernel_qwen4_attn_merge_rows_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_merge_rows<NPT_, false>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device float *, device const ds4_metal_qwen4_attn_row *, uint3, ushort); \
template [[host_name("kernel_qwen4_attn_merge_rows_max16_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_merge_rows<NPT_, true>(constant ds4_metal_args_core_gqa_attn &, device const float *, \
        device const float *, device float *, device const ds4_metal_qwen4_attn_row *, uint3, ushort);
QWEN4_ATTN_ROWS_INSTANCE(8)
QWEN4_ATTN_ROWS_INSTANCE(4)

/* layer: own: Qwen3.8's batched attention split merge computing split softmax weights once per threadgroup */
template <uint NPT>
kernel void kernel_qwen4_attn_merge_rows_fast(
        constant ds4_metal_args_core_gqa_attn & args,
        device const float *part,
        device const float *gate,
        device float       *out,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr uint D = NPT * 32u;
    const uint h = tgpig.x;
    const uint r = tgpig.y;
    if (h >= args.n_head || r >= args.n_tokens || tid >= D) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    const uint n_keys = e.use_sel ? args.sel_stride : e.pos + 1u;
    const uint2 sp = core_gqa_attn_row_splits(n_keys, args.keys_per_split, args.n_splits);
    if (sp.x == 1u) return;
    if (sp.x > 64u) {
        core_gqa_attn_merge_wide_head<NPT, false>(args, h, r, sp.x, args.n_splits, part, gate, out, tid);
        return;
    }
    const uint H = args.n_head, Hkv = args.n_head_kv;
    const uint group = H / Hkv;
    const uint kvh = h / group, g = h % group;
    const uint64_t stride = (uint64_t)group * (2u + D);
    device const float *base = part + (((uint64_t)r * Hkv + kvh) * args.n_splits * group + g) * (2u + D);

    threadgroup float sh_c[64];
    threadgroup float sh_l[64];
    threadgroup float sh_inv;
    if (sgitg == 0) {
        const uint s0 = tiisg;
        const uint s1 = (uint)tiisg + 32u;
        const float m0 = s0 < sp.x ? base[s0 * stride] : -3.0e38f;
        const float m1 = s1 < sp.x ? base[s1 * stride] : -3.0e38f;
        const float l0 = s0 < sp.x ? base[s0 * stride + 1u] : 0.0f;
        const float l1 = s1 < sp.x ? base[s1 * stride + 1u] : 0.0f;
        const float mm = simd_max(max(m0, m1));
        if (s0 < sp.x) {
            const float c = l0 > 0.0f ? exp(m0 - mm) : 0.0f;
            sh_c[s0] = c;
            sh_l[s0] = l0;
        }
        if (s1 < sp.x) {
            const float c = l1 > 0.0f ? exp(m1 - mm) : 0.0f;
            sh_c[s1] = c;
            sh_l[s1] = l1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            float ll = 0.0f;
            for (uint s = 0; s < sp.x; s++) ll += sh_l[s] * sh_c[s];
            sh_inv = ll > 0.0f ? 1.0f / ll : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float o = 0.0f;
    uint s = 0;
    for (; s + 3u < sp.x; s += 4u) {
        const float po0 = base[s * stride + 2u + tid];
        const float po1 = base[(s + 1u) * stride + 2u + tid];
        const float po2 = base[(s + 2u) * stride + 2u + tid];
        const float po3 = base[(s + 3u) * stride + 2u + tid];
        o += po0 * sh_c[s];
        o += po1 * sh_c[s + 1u];
        o += po2 * sh_c[s + 2u];
        o += po3 * sh_c[s + 3u];
    }
    for (; s < sp.x; s++) o += base[s * stride + 2u + tid] * sh_c[s];
    const uint64_t at = ((uint64_t)r * H + h) * D + tid;
    out[at] = o * sh_inv * core_moe_sigmoid(gate[at]);
}

template [[host_name("kernel_qwen4_attn_merge_rows_fast_npt8")]]
kernel void kernel_qwen4_attn_merge_rows_fast<8>(constant ds4_metal_args_core_gqa_attn &, device const float *,
        device const float *, device float *, device const ds4_metal_qwen4_attn_row *, uint3, ushort, ushort, ushort);
template [[host_name("kernel_qwen4_attn_merge_rows_fast_npt4")]]
kernel void kernel_qwen4_attn_merge_rows_fast<4>(constant ds4_metal_args_core_gqa_attn &, device const float *,
        device const float *, device float *, device const ds4_metal_qwen4_attn_row *, uint3, ushort, ushort, ushort);

struct ds4_metal_args_qwen4_gemv {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t n_out;
    uint32_t pad0;
    uint32_t out_rows[4];
    uint32_t types[4];
    uint32_t row_bytes[4];
};

kernel void kernel_qwen4_multi_gemv(
        constant ds4_metal_args_qwen4_gemv & args,
        device const float *x,
        device const char  *w0,
        device const char  *w1,
        device const char  *w2,
        device const char  *w3,
        device float       *o0,
        device float       *o1,
        device float       *o2,
        device float       *o3,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    const uint total = args.out_rows[0] + args.out_rows[1] + args.out_rows[2] + args.out_rows[3];
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint r0 = (tgpig.x * 4 + (uint)sgitg) * 2;
    for (uint r = r0; r < r0 + 2 && r < total; r++) {
        uint i = 0, local = r;
        while (i + 1 < args.n_out && local >= args.out_rows[i]) { local -= args.out_rows[i]; i++; }
        device const char *w = i == 0 ? w0 : i == 1 ? w1 : i == 2 ? w2 : w3;
        device float *o = i == 0 ? o0 : i == 1 ? o1 : i == 2 ? o2 : o3;
        const float v = core_row_dot(w + (uint64_t)local * args.row_bytes[i], xt, args.types[i], args.in_dim, tiisg);
        if (tiisg == 0) o[(uint64_t)tok * args.out_rows[i] + local] = v;
    }
}

template <short T>
static inline void qwen4_row_dot_rows_indirect(
        device const char *row, device const float *x, thread const uint *row0,
        uint weight_type, uint in_dim, ushort tiisg, thread float *out) {
    float acc[T];
#pragma unroll
    for (short t = 0; t < T; t++) acc[t] = 0.0f;
    if (weight_type == 8u) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32u;
        for (uint ib = (uint)ix; ib < nb; ib += 4u) {
            device const char *b = row + (uint64_t)ib * 34u;
            const float d = (float)(*(device const half *)b);
            device const char *q = b + 2 + it * 2;
            const float q0 = (float)q[0], q1 = (float)q[1], q16 = (float)q[16], q17 = (float)q[17];
            const uint xoff = ib * 32u + (uint)it * 2u;
#pragma unroll
            for (short t = 0; t < T; t++) {
                device const float *y = x + (uint64_t)row0[t] * in_dim + xoff;
                acc[t] += d * (y[0] * q0 + y[1] * q1 + y[16] * q16 + y[17] * q17);
            }
        }
    } else if (weight_type == 30u) {
        device const ushort *w = (device const ushort *)row;
        for (uint i = (uint)tiisg * 4u; i < in_dim; i += 128u) {
            const float w0 = as_type<float>((uint)w[i] << 16);
            const float w1 = as_type<float>((uint)w[i + 1u] << 16);
            const float w2 = as_type<float>((uint)w[i + 2u] << 16);
            const float w3 = as_type<float>((uint)w[i + 3u] << 16);
#pragma unroll
            for (short t = 0; t < T; t++) {
                device const float *xt = x + (uint64_t)row0[t] * in_dim + i;
                acc[t] += w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3];
            }
        }
    } else if (weight_type == 1u) {
        device const half *w = (device const half *)row;
        for (uint i = (uint)tiisg * 4u; i < in_dim; i += 128u) {
            const float w0 = (float)w[i], w1 = (float)w[i + 1u], w2 = (float)w[i + 2u], w3 = (float)w[i + 3u];
#pragma unroll
            for (short t = 0; t < T; t++) {
                device const float *xt = x + (uint64_t)row0[t] * in_dim + i;
                acc[t] += w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3];
            }
        }
    } else if (weight_type == 0u) {
        device const float *w = (device const float *)row;
        for (uint i = (uint)tiisg * 4u; i < in_dim; i += 128u) {
            const float w0 = w[i], w1 = w[i + 1u], w2 = w[i + 2u], w3 = w[i + 3u];
#pragma unroll
            for (short t = 0; t < T; t++) {
                device const float *xt = x + (uint64_t)row0[t] * in_dim + i;
                acc[t] += w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3];
            }
        }
    } else if (weight_type == 2u) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32u;
        for (uint ib = (uint)ix; ib < nb; ib += 4u) {
            device const uchar *b = (device const uchar *)(row + (uint64_t)ib * 18u);
            const float d = (float)(*(device const half *)b);
            const uint q0 = b[2 + it * 2], q1 = b[3 + it * 2];
            const float v0 = (float)(q0 & 0xfu) - 8.0f, v1 = (float)(q1 & 0xfu) - 8.0f;
            const float v16 = (float)(q0 >> 4) - 8.0f, v17 = (float)(q1 >> 4) - 8.0f;
            const uint xoff = ib * 32u + (uint)it * 2u;
#pragma unroll
            for (short t = 0; t < T; t++) {
                device const float *y = x + (uint64_t)row0[t] * in_dim + xoff;
                acc[t] += d * (y[0] * v0 + y[1] * v1 + y[16] * v16 + y[17] * v17);
            }
        }
    } else if (weight_type == 12u) {
        const uint nb = in_dim / 256u;
        const uint group = (uint)tiisg / 4u, l = ((uint)tiisg % 4u) * 8u;
        for (uint ib = 0; ib < nb; ib++) {
            device const uchar *blk = (device const uchar *)(row + (uint64_t)ib * 144u);
            const float d = (float)(*(device const half *)blk);
            const float dmin = (float)(*(device const half *)(blk + 2));
            device const uchar *sc = blk + 4;
            uint s, mn;
            if (group < 4u) { s = sc[group] & 63u; mn = sc[group + 4u] & 63u; }
            else {
                s = (sc[group + 4u] & 0xFu) | ((sc[group - 4u] & 0xC0u) >> 2);
                mn = (sc[group + 4u] >> 4) | ((sc[group] & 0xC0u) >> 2);
            }
            const float ds = d * (float)s, dm = dmin * (float)mn;
            device const uchar *qs = blk + 16 + (group >> 1) * 32u + l;
            const uint shift = (group & 1u) * 4u;
            float qf[8];
            for (uint i = 0; i < 8u; i++) qf[i] = (float)((qs[i] >> shift) & 0xFu);
            const uint xoff = ib * 256u + group * 32u + l;
#pragma unroll
            for (short t = 0; t < T; t++) {
                device const float *y = x + (uint64_t)row0[t] * in_dim + xoff;
                for (uint i = 0; i < 8u; i++) acc[t] += (ds * qf[i] - dm) * y[i];
            }
        }
    } else {
#pragma unroll
        for (short t = 0; t < T; t++) {
            out[t] = core_row_dot(row, x + (uint64_t)row0[t] * in_dim, weight_type, in_dim, tiisg);
        }
        return;
    }
#pragma unroll
    for (short t = 0; t < T; t++) out[t] = simd_sum(acc[t]);
}

/* layer: own: Qwen3.8's multi-output batched gemv sharing each weight row read across 2 to 8 tokens */
template <short T>
kernel void kernel_qwen4_multi_gemv_tok(
        constant ds4_metal_args_qwen4_gemv & args,
        device const float *x,
        device const char  *w0,
        device const char  *w1,
        device const char  *w2,
        device const char  *w3,
        device float       *o0,
        device float       *o1,
        device float       *o2,
        device float       *o3,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint total = args.out_rows[0] + args.out_rows[1] + args.out_rows[2] + args.out_rows[3];
    const uint r = tgpig.x * 4u + (uint)sgitg;
    if (r >= total) return;
    uint i = 0, local = r;
    while (i + 1u < args.n_out && local >= args.out_rows[i]) { local -= args.out_rows[i]; i++; }
    device const char *w = i == 0u ? w0 : i == 1u ? w1 : i == 2u ? w2 : w3;
    device float *o = i == 0u ? o0 : i == 1u ? o1 : i == 2u ? o2 : o3;
    uint row0[T];
#pragma unroll
    for (short t = 0; t < T; t++) row0[t] = (uint)t;
    float vals[T];
    qwen4_row_dot_rows_indirect<T>(w + (uint64_t)local * args.row_bytes[i], x, row0,
                                   args.types[i], args.in_dim, tiisg, vals);
    if (tiisg == 0) {
#pragma unroll
        for (short t = 0; t < T; t++) o[(uint64_t)t * args.out_rows[i] + local] = vals[t];
    }
}

#define QWEN4_MULTI_GEMV_TOK_INSTANCE(T_) \
template [[host_name("kernel_qwen4_multi_gemv_tok" #T_)]] \
kernel void kernel_qwen4_multi_gemv_tok<T_>(constant ds4_metal_args_qwen4_gemv &, device const float *, \
        device const char *, device const char *, device const char *, device const char *, \
        device float *, device float *, device float *, device float *, uint3, ushort, ushort);
QWEN4_MULTI_GEMV_TOK_INSTANCE(2) QWEN4_MULTI_GEMV_TOK_INSTANCE(3) QWEN4_MULTI_GEMV_TOK_INSTANCE(4)
QWEN4_MULTI_GEMV_TOK_INSTANCE(5) QWEN4_MULTI_GEMV_TOK_INSTANCE(6) QWEN4_MULTI_GEMV_TOK_INSTANCE(7)
QWEN4_MULTI_GEMV_TOK_INSTANCE(8)

/* layer: own: Qwen3.8's multi-output batched gemv sharing each weight row read across 9 to 16 tokens */
kernel void kernel_qwen4_multi_gemv_tok16(
        constant ds4_metal_args_qwen4_gemv & args,
        device const float *x,
        device const char  *w0,
        device const char  *w1,
        device const char  *w2,
        device const char  *w3,
        device float       *o0,
        device float       *o1,
        device float       *o2,
        device float       *o3,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint total = args.out_rows[0] + args.out_rows[1] + args.out_rows[2] + args.out_rows[3];
    const uint r = tgpig.x * 4u + (uint)sgitg;
    if (r >= total) return;
    uint i = 0, local = r;
    while (i + 1u < args.n_out && local >= args.out_rows[i]) { local -= args.out_rows[i]; i++; }
    device const char *w = i == 0u ? w0 : i == 1u ? w1 : i == 2u ? w2 : w3;
    device float *o = i == 0u ? o0 : i == 1u ? o1 : i == 2u ? o2 : o3;
    uint row0[16];
#pragma unroll
    for (short t = 0; t < 16; t++) row0[t] = (uint)t < args.n_tokens ? (uint)t : 0u;
    float vals[16];
    qwen4_row_dot_rows_indirect<16>(w + (uint64_t)local * args.row_bytes[i], x, row0,
                                    args.types[i], args.in_dim, tiisg, vals);
    if (tiisg == 0) {
#pragma unroll
        for (short t = 0; t < 16; t++) {
            if ((uint)t < args.n_tokens) o[(uint64_t)t * args.out_rows[i] + local] = vals[t];
        }
    }
}

static inline void qwen4_q_multi_gemv_rest(
        constant ds4_metal_args_qwen4_gemv & args,
        device const float *x,
        device const char  *w0,
        device const char  *w1,
        device const char  *w2,
        device const char  *w3,
        device float       *o0,
        device float       *o1,
        device float       *o2,
        device float       *o3,
        uint group,
        ushort sgitg,
        ushort tiisg) {
    const uint total = args.out_rows[0] + args.out_rows[1] + args.out_rows[2] + args.out_rows[3];
    const uint groups = (total + 7u) / 8u;
    const uint tok = group / groups;
    if (tok >= args.n_tokens) return;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint r0 = ((group - tok * groups) * 4 + (uint)sgitg) * 2;
    for (uint r = r0; r < r0 + 2 && r < total; r++) {
        uint i = 0, local = r;
        while (i + 1 < args.n_out && local >= args.out_rows[i]) { local -= args.out_rows[i]; i++; }
        device const char *w = i == 0 ? w0 : i == 1 ? w1 : i == 2 ? w2 : w3;
        device float *o = i == 0 ? o0 : i == 1 ? o1 : i == 2 ? o2 : o3;
        const float v = core_row_dot(w + (uint64_t)local * args.row_bytes[i], xt, args.types[i], args.in_dim, tiisg);
        if (tiisg == 0) o[(uint64_t)tok * args.out_rows[i] + local] = v;
    }
}

/* layer: own: Qwen3.8's attention projections, q's Q8_0 matvec beside its k, v and indexer rows in one dispatch */
kernel void kernel_qwen4_q_multi_gemv(
        constant ds4_metal_args_mul_mv & qa,
        constant ds4_metal_args_qwen4_gemv & args,
        device const char  *wq,
        device const char  *x,
        device char        *oq,
        device const char  *w0,
        device const char  *w1,
        device const char  *w2,
        device const char  *w3,
        device float       *o0,
        device float       *o1,
        device float       *o2,
        device float       *o3,
        threadgroup char   *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint q_groups = ((uint)qa.ne01 + N_R0_Q8_0 - 1u) / N_R0_Q8_0;
    if (tgpig.x < q_groups) {
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(qa, wq, x, oq, shmem, tgpig, tiisg, sgitg);
        return;
    }
    qwen4_q_multi_gemv_rest(args, (device const float *)x, w0, w1, w2, w3, o0, o1, o2, o3,
                            tgpig.x - q_groups, sgitg, tiisg);
}

/* layer: own: Qwen3.8's attention projections, q's Q8_0 rows beside its k, v and indexer rows in one dispatch */
#define QWEN4_Q_MULTI_GEMV_TOK(T_) \
[[host_name("kernel_qwen4_q_multi_gemv_tok" #T_)]] \
kernel void kernel_qwen4_q_multi_gemv_tok##T_( \
        constant ds4_metal_args_mul_mv & qa, \
        constant ds4_metal_args_qwen4_gemv & args, \
        device const char  *wq, \
        device const char  *x, \
        device char        *oq, \
        device const char  *w0, \
        device const char  *w1, \
        device const char  *w2, \
        device const char  *w3, \
        device float       *o0, \
        device float       *o1, \
        device float       *o2, \
        device float       *o3, \
        threadgroup char   *shmem [[threadgroup(0)]], \
        uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], \
        ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    const uint q_groups = ((uint)qa.ne01 + N_R0_Q8_0 - 1u) / N_R0_Q8_0; \
    if (tgpig.x < q_groups) { \
        kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T_>(qa, (uint)qa.ne0, wq, x, oq, shmem, tgpig, tiisg, sgitg); \
        return; \
    } \
    qwen4_q_multi_gemv_rest(args, (device const float *)x, w0, w1, w2, w3, o0, o1, o2, o3, \
                            tgpig.x - q_groups, sgitg, tiisg); \
}

QWEN4_Q_MULTI_GEMV_TOK(2) QWEN4_Q_MULTI_GEMV_TOK(3) QWEN4_Q_MULTI_GEMV_TOK(4) QWEN4_Q_MULTI_GEMV_TOK(5)
QWEN4_Q_MULTI_GEMV_TOK(6) QWEN4_Q_MULTI_GEMV_TOK(7) QWEN4_Q_MULTI_GEMV_TOK(8)

struct ds4_metal_args_qwen4_dense_mm {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t weight_type;
    uint32_t row_bytes;
    uint32_t n_split;
    uint32_t pad1;
    uint32_t pad2;
};

#define QWEN4_DM_TOKS 32
#define QWEN4_DM_K 32

static inline void qwen4_dm_stage8(device const char *row, uint k0, uint k_end, uint type, threadgroup float *dst) {
    if (type == 8) {
        core_moe_mm_stage8<float>(row, k0 / 32, (k0 % 32) / 8, 8u, dst);
    } else if (type == 1) {
        device const half *w = (device const half *)row + k0;
        for (uint i = 0; i < 8; i++) dst[i] = k0 + i < k_end ? (float)w[i] : 0.0f;
    } else {
        device const float *w = (device const float *)row + k0;
        for (uint i = 0; i < 8; i++) dst[i] = k0 + i < k_end ? w[i] : 0.0f;
    }
}

kernel void kernel_qwen4_dense_mm(
        constant ds4_metal_args_qwen4_dense_mm & args,
        device const char  *w,
        device const float *x,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = tgpig.x * CORE_MOE_MM_ROWS;
    const uint t0 = tgpig.y * QWEN4_DM_TOKS;
    if (row0 >= args.out_rows || t0 >= args.n_tokens) return;
    threadgroup float As[CORE_MOE_MM_ROWS * QWEN4_DM_K];
    threadgroup float Bs[QWEN4_DM_K * QWEN4_DM_TOKS];
    threadgroup float Cs[4][4][64];
    simdgroup_float8x8 C[4];
    for (uint j = 0; j < 4; j++) C[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint nk = (args.in_dim + QWEN4_DM_K - 1) / QWEN4_DM_K;
    const uint nsplit = args.n_split ? args.n_split : 1u;
    const uint kb_lo = (uint)(((uint64_t)tgpig.z * nk) / nsplit);
    const uint kb_hi = (uint)(((uint64_t)(tgpig.z + 1u) * nk) / nsplit);
    for (uint kb = kb_lo; kb < kb_hi; kb++) {
        {
            const uint r = tid / 4, q = tid % 4;
            if (row0 + r < args.out_rows) {
                qwen4_dm_stage8(w + (uint64_t)(row0 + r) * args.row_bytes, kb * QWEN4_DM_K + q * 8, args.in_dim,
                                args.weight_type, As + r * QWEN4_DM_K + q * 8);
            } else {
                for (uint i = 0; i < 8; i++) As[r * QWEN4_DM_K + q * 8 + i] = 0.0f;
            }
        }
        if (args.pad1 != 0u) {
            const uint tok = tid / 4u, kq = tid % 4u;
            const uint t = t0 + tok;
            const uint k_base = kb * QWEN4_DM_K + kq * 8u;
            if (t < args.n_tokens && k_base + 8u <= args.in_dim) {
                device const float *xp = x + (uint64_t)t * args.in_dim + k_base;
                for (uint i = 0; i < 8u; i++) {
                    Bs[(kq * 8u + i) * QWEN4_DM_TOKS + tok] = xp[i];
                }
            } else {
                for (uint i = 0; i < 8u; i++) {
                    const uint k = kq * 8u + i;
                    Bs[k * QWEN4_DM_TOKS + tok] = t < args.n_tokens && kb * QWEN4_DM_K + k < args.in_dim ?
                                                  x[(uint64_t)t * args.in_dim + kb * QWEN4_DM_K + k] : 0.0f;
                }
            }
        } else {
            const uint tok = tid % QWEN4_DM_TOKS, kq = tid / QWEN4_DM_TOKS;
            const uint t = t0 + tok;
            for (uint i = 0; i < 8; i++) {
                const uint k = kq * 8 + i;
                Bs[k * QWEN4_DM_TOKS + tok] = t < args.n_tokens && kb * QWEN4_DM_K + k < args.in_dim ?
                                              x[(uint64_t)t * args.in_dim + kb * QWEN4_DM_K + k] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0; sub < QWEN4_DM_K / 8; sub++) {
            simdgroup_float8x8 a;
            simdgroup_load(a, As + (sgitg * 8) * QWEN4_DM_K + sub * 8, QWEN4_DM_K, 0, false);
            for (uint j = 0; j < 4; j++) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Bs + sub * 8 * QWEN4_DM_TOKS + j * 8, QWEN4_DM_TOKS, 0, false);
                simdgroup_multiply_accumulate(C[j], a, b, C[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 4; j++) simdgroup_store(C[j], Cs[sgitg][j], 8, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 4 * 4 * 64; idx += 128) {
        const uint sg = idx / 256, rem = idx % 256, j = rem / 64, el = rem % 64, r = el / 8, tok = el % 8;
        const uint row = row0 + sg * 8 + r;
        const uint t = t0 + j * 8 + tok;
        if (row < args.out_rows && t < args.n_tokens) {
            out[(uint64_t)tgpig.z * args.n_tokens * args.out_rows +
                (uint64_t)t * args.out_rows + row] = Cs[sg][j][el];
        }
    }
}

kernel void kernel_qwen4_dense_mm_reduce(
        constant ds4_metal_args_qwen4_dense_mm & args,
        device const float *partials,
        device float       *out,
        uint gid [[thread_position_in_grid]]) {
    const uint n = args.n_tokens * args.out_rows;
    if (gid >= n) return;
    const uint nsplit = args.n_split ? args.n_split : 1u;
    float acc = 0.0f;
    for (uint s = 0; s < nsplit; s++) acc += partials[(uint64_t)s * n + gid];
    out[gid] = acc;
}

#define QWEN4_BMM_ROWS 32
#define QWEN4_BMM_K 32

template <uint NTT>
kernel void kernel_qwen4_batch_mm_q8(
        constant ds4_metal_args_qwen4_dense_mm & args,
        device const char  *w,
        device const float *x,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * 4u + sgitg) * QWEN4_BMM_ROWS;
    if (row0 >= args.out_rows) return;
    threadgroup float As[4][QWEN4_BMM_ROWS * QWEN4_BMM_K];
    threadgroup float *A = As[sgitg];
    simdgroup_float8x8 C[4][NTT];
#pragma unroll
    for (uint i = 0; i < 4; i++) {
#pragma unroll
        for (uint j = 0; j < NTT; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    device const char *row = w + (uint64_t)(row0 + tiisg) * args.row_bytes;
    const uint nk = args.in_dim / QWEN4_BMM_K;
    const uint nsplit = args.n_split ? args.n_split : 1u;
    const uint kb_lo = (uint)(((uint64_t)tgpig.z * nk) / nsplit);
    const uint kb_hi = (uint)(((uint64_t)(tgpig.z + 1u) * nk) / nsplit);
    for (uint kb = kb_lo; kb < kb_hi; kb++) {
        {
            device const char *blk = row + (uint64_t)kb * 34u;
            const float d = (float)(*(device const half *)blk);
            device const ushort *qs16 = (device const ushort *)(blk + 2);
            threadgroup float *dst = A + tiisg * QWEN4_BMM_K;
#pragma unroll
            for (uint i = 0; i < 16; i++) {
                const ushort u = qs16[i];
                dst[2 * i] = ((float)(int8_t)(u & 0xFFu)) * d;
                dst[2 * i + 1] = ((float)(int8_t)(u >> 8)) * d;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint ks = 0; ks < 4; ks++) {
            simdgroup_float8x8 b[NTT];
#pragma unroll
            for (uint j = 0; j < NTT; j++) {
                simdgroup_load(b[j], x + (uint64_t)(j * 8) * args.in_dim + kb * QWEN4_BMM_K + ks * 8, args.in_dim, 0, true);
            }
#pragma unroll
            for (uint i = 0; i < 4; i++) {
                simdgroup_float8x8 a;
                simdgroup_load(a, A + (i * 8) * QWEN4_BMM_K + ks * 8, QWEN4_BMM_K, 0, false);
#pragma unroll
                for (uint j = 0; j < NTT; j++) simdgroup_multiply_accumulate(C[i][j], a, b[j], C[i][j]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *plane = out + (uint64_t)tgpig.z * args.n_tokens * args.out_rows;
#pragma unroll
    for (uint i = 0; i < 4; i++) {
#pragma unroll
        for (uint j = 0; j < NTT; j++) {
            simdgroup_store(C[i][j], plane + (uint64_t)(j * 8) * args.out_rows + row0 + i * 8, args.out_rows, 0, true);
        }
    }
}

#define QWEN4_BATCH_MM_INSTANCE(NTT_) \
template [[host_name("kernel_qwen4_batch_mm_q8_t" #NTT_)]] \
kernel void kernel_qwen4_batch_mm_q8<NTT_>(constant ds4_metal_args_qwen4_dense_mm &, device const char *, \
        device const float *, device float *, uint3, ushort, ushort);
QWEN4_BATCH_MM_INSTANCE(1)
QWEN4_BATCH_MM_INSTANCE(2)

struct ds4_metal_args_qwen4_hc_mix_rows {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_rank;
    uint32_t write_half;
};

kernel void kernel_qwen4_hc_lo_act(
        constant ds4_metal_args_qwen4_hc_mix_rows & args,
        device const float *lo,
        device float       *lo_act,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n_tokens * args.n_rank) return;
    lo_act[gid] = core_moe_silu(lo[gid] / (float)args.n_hc);
}

kernel void kernel_qwen4_hc_mix_rows(
        constant ds4_metal_args_qwen4_hc_mix_rows & args,
        device const float *u,
        device const float *xn,
        device float       *mixed,
        device half        *mixed_h,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (t >= args.n_tokens) return;
    if (args.n_rank) {
        const uint E4 = args.n_embd >> 2;
        if (d >= E4) return;
        const uint64_t base4 = (uint64_t)t * E4 * args.n_hc;
        device const float4 *u4 = (device const float4 *)u + base4;
        device const float4 *x4 = (device const float4 *)xn + base4;
        float4 acc = 0.0f;
        for (uint s = 0; s < args.n_hc; s++) {
            const float4 uv = u4[s * E4 + d];
            const float4 sg = float4(core_moe_sigmoid(uv.x), core_moe_sigmoid(uv.y),
                                     core_moe_sigmoid(uv.z), core_moe_sigmoid(uv.w));
            acc = fma(sg, x4[s * E4 + d], acc);
        }
        const float4 v = acc / (float)args.n_hc;
        ((device float4 *)(mixed + (uint64_t)t * args.n_embd))[d] = v;
        if (args.write_half) ((device half4 *)(mixed_h + (uint64_t)t * args.n_embd))[d] = half4(v);
        return;
    }
    if (d >= args.n_embd) return;
    const uint64_t base = (uint64_t)t * args.n_embd * args.n_hc;
    float acc = 0.0f;
    for (uint s = 0; s < args.n_hc; s++) acc += core_moe_sigmoid(u[base + s * args.n_embd + d]) * xn[base + s * args.n_embd + d];
    const float v = acc / (float)args.n_hc;
    mixed[(uint64_t)t * args.n_embd + d] = v;
    if (args.write_half) mixed_h[(uint64_t)t * args.n_embd + d] = (half)v;
}

kernel void kernel_qwen4_hc_mix_rows_hx(
        constant ds4_metal_args_qwen4_hc_mix_rows & args,
        device const float *u,
        device const half  *xn_h,
        device float       *mixed,
        device half        *mixed_h,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (t >= args.n_tokens) return;
    if (args.n_rank) {
        const uint E4 = args.n_embd >> 2;
        if (d >= E4) return;
        const uint64_t base4 = (uint64_t)t * E4 * args.n_hc;
        device const float4 *u4 = (device const float4 *)u + base4;
        device const half4 *x4 = (device const half4 *)xn_h + base4;
        float4 acc = 0.0f;
        for (uint s = 0; s < args.n_hc; s++) {
            const float4 uv = u4[s * E4 + d];
            const float4 sg = float4(core_moe_sigmoid(uv.x), core_moe_sigmoid(uv.y),
                                     core_moe_sigmoid(uv.z), core_moe_sigmoid(uv.w));
            acc = fma(sg, float4(x4[s * E4 + d]), acc);
        }
        const float4 v = acc / (float)args.n_hc;
        ((device float4 *)(mixed + (uint64_t)t * args.n_embd))[d] = v;
        if (args.write_half) ((device half4 *)(mixed_h + (uint64_t)t * args.n_embd))[d] = half4(v);
        return;
    }
    if (d >= args.n_embd) return;
    const uint64_t base = (uint64_t)t * args.n_embd * args.n_hc;
    float acc = 0.0f;
    for (uint s = 0; s < args.n_hc; s++) acc += core_moe_sigmoid(u[base + s * args.n_embd + d]) * (float)xn_h[base + s * args.n_embd + d];
    const float v = acc / (float)args.n_hc;
    mixed[(uint64_t)t * args.n_embd + d] = v;
    if (args.write_half) mixed_h[(uint64_t)t * args.n_embd + d] = (half)v;
}

struct ds4_metal_args_qwen4_mtp_stage {
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t pad0;
    float    eps;
};

kernel void kernel_qwen4_mtp_stage(
        constant ds4_metal_args_qwen4_mtp_stage & args,
        device const float *e,
        device const float *R,
        device const float *g_e,
        device const float *g_h,
        device float       *cat,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint row = tgpig.x;
    if (row > args.n_hc) return;
    const uint E = args.n_embd;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float red[32];
    const bool emb = row == 0;
    device const float *src = emb ? e : R + (uint64_t)(row - 1u) * E;
    device const float *g = emb ? g_e : g_h + (uint64_t)(row - 1u) * E;
    device const float *rs = emb ? src : R;
    const uint n_red = emb ? E : E * args.n_hc;
    float ss = 0.0f;
    for (uint i = tid; i < n_red; i += nth) ss += rs[i] * rs[i];
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[q];
    const float inv = rsqrt(tot / (float)n_red + args.eps);
    device float *o = cat + (uint64_t)row * 2u * E;
    const uint lo = emb ? 0u : E;
    const uint hi = emb ? E : 0u;
    for (uint i = tid; i < E; i += nth) {
        o[lo + i] = src[i] * inv * g[i];
        o[hi + i] = 0.0f;
    }
}

struct ds4_metal_args_qwen4_mtp_combine {
    uint32_t n_embd;
    uint32_t n_hc;
};

kernel void kernel_qwen4_mtp_stage_rows(
        constant ds4_metal_args_qwen4_mtp_stage & args,
        device const float *e,
        device const float *R,
        device const float *g_e,
        device const float *g_h,
        device float       *cat,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint row = tgpig.x, t = tgpig.y;
    if (row > args.n_hc) return;
    const uint E = args.n_embd;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float red[32];
    device const float *et = e + (uint64_t)t * E;
    device const float *Rt = R + (uint64_t)t * args.n_hc * E;
    const bool emb = row == 0;
    device const float *src = emb ? et : Rt + (uint64_t)(row - 1u) * E;
    device const float *g = emb ? g_e : g_h + (uint64_t)(row - 1u) * E;
    device const float *rs = emb ? src : Rt;
    const uint n_red = emb ? E : E * args.n_hc;
    float ss = 0.0f;
    for (uint i = tid; i < n_red; i += nth) ss += rs[i] * rs[i];
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[q];
    const float inv = rsqrt(tot / (float)n_red + args.eps);
    device float *o = cat + ((uint64_t)t * (args.n_hc + 1u) + row) * 2u * E;
    const uint lo = emb ? 0u : E;
    const uint hi = emb ? E : 0u;
    for (uint i = tid; i < E; i += nth) {
        o[lo + i] = src[i] * inv * g[i];
        o[hi + i] = 0.0f;
    }
}

struct ds4_metal_args_qwen4_mtp_combine_rows {
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_tokens;
    uint32_t pad;
};

kernel void kernel_qwen4_mtp_combine_rows(
        constant ds4_metal_args_qwen4_mtp_combine_rows & args,
        device const float *proj,
        device float       *R_out,
        uint gid [[thread_position_in_grid]]) {
    const uint E = args.n_embd, per = E * args.n_hc;
    if (gid >= per * args.n_tokens) return;
    const uint t = gid / per, r = gid - t * per;
    const uint s = r / E, d = r - s * E;
    device const float *p = proj + (uint64_t)t * (args.n_hc + 1u) * E;
    R_out[gid] = p[d] + p[(uint64_t)(s + 1u) * E + d];
}

kernel void kernel_qwen4_mtp_combine(
        constant ds4_metal_args_qwen4_mtp_combine & args,
        device const float *proj,
        device float       *R_out,
        uint gid [[thread_position_in_grid]]) {
    const uint E = args.n_embd;
    if (gid >= E * args.n_hc) return;
    const uint s = gid / E;
    const uint d = gid - s * E;
    R_out[gid] = proj[d] + proj[(uint64_t)(s + 1u) * E + d];
}

struct ds4_metal_qwen4_mtp_frontier_row {
    uint64_t frontier;
    uint32_t r_row;
    uint32_t prime_slot;
};

struct ds4_metal_args_qwen4_mtp_frontier_swap {
    uint32_t n_rows;
    uint32_t n_vec4;
    uint32_t n_prime;
    uint32_t pad0;
};

/* layer: own: Qwen3.8's batched MTP frontier gather and save in one compute dispatch */
kernel void kernel_qwen4_mtp_frontier_swap(
        constant ds4_metal_args_qwen4_mtp_frontier_swap & args,
        device float4       *hc_u,
        device const float4 *R,
        device const ds4_metal_qwen4_mtp_frontier_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint r = tgpig.y;
    const uint idx = tgpig.x * ntg.x + tid;
    if (r >= args.n_rows || idx >= args.n_vec4) return;
    const ds4_metal_qwen4_mtp_frontier_row e = rows[r];
    device float4 *f = reinterpret_cast<device float4 *>(e.frontier);
    if (e.prime_slot < args.n_prime) {
        hc_u[(uint64_t)e.prime_slot * args.n_vec4 + idx] = f[idx];
    }
    f[idx] = R[(uint64_t)e.r_row * args.n_vec4 + idx];
}

struct ds4_metal_args_qwen4_gdn_front {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t conv_kernel;
    uint32_t weight_type;
    uint32_t in_dim;
    uint32_t row_bytes;
    uint32_t snap_tok;
    uint32_t snap2_tok;
    uint32_t snap3_tok;
    uint32_t pad;
};

static inline uint qwen4_gdn_front_channel(uint h, uint cl, uint Hk, uint D) {
    const uint grp = cl / D, i = cl - grp * D;
    return (grp == 0 ? h * D : grp == 1 ? Hk * D + h * D : 2 * Hk * D + (h + (grp - 2) * Hk) * D) + i;
}

static inline void qwen4_gdn_front_conv(device float *row, device float *state, device const float *conv_w,
                                        uint c, uint C, uint K) {
    const float raw = row[c];
    float acc = conv_w[c * K + K - 1] * raw;
    for (uint t = 0; t + 1 < K; t++) acc += conv_w[c * K + t] * state[t * C + c];
    for (uint t = 0; t + 2 < K; t++) state[t * C + c] = state[(t + 1) * C + c];
    state[(K - 2) * C + c] = raw;
    row[c] = core_moe_silu(acc);
}

static inline void qwen4_gdn_front_snap(device float *snap_state, device float *state, bool at_snap,
                                        uint c, uint C, uint K) {
    if (at_snap) {
        for (uint t = 0; t + 1 < K; t++) snap_state[t * C + c] = state[t * C + c];
    }
}

static inline void qwen4_gdn_front_norm(device float *v, uint D, bool q, ushort tiisg) {
    const uint npt = D / 32;
    float ss = 0.0f;
    for (uint r = 0; r < npt; r++) ss += v[tiisg + 32 * r] * v[tiisg + 32 * r];
    ss = simd_sum(ss);
    const float sc = rsqrt(ss + 1e-6f) * (q ? rsqrt((float)D) : 1.0f);
    for (uint r = 0; r < npt; r++) v[tiisg + 32 * r] *= sc;
}

static inline void qwen4_gdn_front_gate(device const float *x, device const char *w_alpha, device const char *w_beta,
                                        device const float *ssm_a, device const float *dt_bias,
                                        device float *ga_row, device float *gb_row, uint j, bool beta,
                                        uint weight_type, uint in_dim, uint row_bytes, ushort tiisg) {
    device const char *wrow = beta ? w_beta : w_alpha;
    const float v = core_row_dot(wrow + (uint64_t)j * row_bytes, x, weight_type, in_dim, tiisg);
    if (tiisg == 0) {
        if (beta) gb_row[j] = core_moe_sigmoid(v);
        else ga_row[j] = exp(ssm_a[j] * qwen4_softplus(v + dt_bias[j]));
    }
}

static inline void qwen4_gdn_front_one(
        device float       *qkv,
        device float       *state,
        device const float *conv_w,
        device const float *mixed,
        device const char  *w_alpha,
        device const char  *w_beta,
        device const float *ssm_a,
        device const float *dt_bias,
        device float       *ga,
        device float       *gb,
        device float       *snap_state,
        device float       *snap2_state,
        device float       *snap3_state,
        uint n_tokens, uint Hk, uint Hv, uint D, uint K, uint weight_type, uint in_dim, uint row_bytes,
        uint snap_tok, uint snap2_tok, uint snap3_tok,
        uint h, ushort tid, uint nth, ushort sgitg, ushort tiisg) {
    if (h >= Hk) return;
    const uint C = 2 * Hk * D + Hv * D;
    const uint per_k = Hv / Hk;
    const uint n_ch = (2 + per_k) * D;
    const uint nsg = nth / 32;
    const uint npt = D / 32;
    for (uint tok = 0; tok < n_tokens; tok++) {
        device float *row = qkv + (uint64_t)tok * C;
        for (uint cl = tid; cl < n_ch; cl += nth) {
            const uint grp = cl / D, i = cl - grp * D;
            const uint c = (grp == 0 ? h * D : grp == 1 ? Hk * D + h * D : 2 * Hk * D + (h + (grp - 2) * Hk) * D) + i;
            const float raw = row[c];
            float acc = conv_w[c * K + K - 1] * raw;
            for (uint t = 0; t + 1 < K; t++) acc += conv_w[c * K + t] * state[t * C + c];
            for (uint t = 0; t + 2 < K; t++) state[t * C + c] = state[(t + 1) * C + c];
            state[(K - 2) * C + c] = raw;
            row[c] = core_moe_silu(acc);
            if (tok == snap_tok) {
                for (uint t = 0; t + 1 < K; t++) snap_state[t * C + c] = state[t * C + c];
            }
            if (tok == snap2_tok) {
                for (uint t = 0; t + 1 < K; t++) snap2_state[t * C + c] = state[t * C + c];
            }
            if (tok == snap3_tok) {
                for (uint t = 0; t + 1 < K; t++) snap3_state[t * C + c] = state[t * C + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (sgitg < 2) {
            device float *v = row + (sgitg == 0 ? h * D : Hk * D + h * D);
            float ss = 0.0f;
            for (uint r = 0; r < npt; r++) ss += v[tiisg + 32 * r] * v[tiisg + 32 * r];
            ss = simd_sum(ss);
            const float sc = rsqrt(ss + 1e-6f) * (sgitg == 0 ? rsqrt((float)D) : 1.0f);
            for (uint r = 0; r < npt; r++) v[tiisg + 32 * r] *= sc;
        } else {
            device const float *x = mixed + (uint64_t)tok * in_dim;
            for (uint rr = (uint)sgitg - 2u; rr < 2 * per_k; rr += nsg - 2u) {
                const uint j = h + (rr / 2) * Hk;
                device const char *wrow = (rr & 1u) ? w_beta : w_alpha;
                const float v = core_row_dot(wrow + (uint64_t)j * row_bytes, x, weight_type, in_dim, tiisg);
                if (tiisg == 0) {
                    if (rr & 1u) gb[(uint64_t)tok * Hv + j] = core_moe_sigmoid(v);
                    else ga[(uint64_t)tok * Hv + j] = exp(ssm_a[j] * qwen4_softplus(v + dt_bias[j]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

/* layer: own: Qwen3.8's gated delta-net front: its convolution, alpha and beta row dots, decay and beta, q and k normalized */
kernel void kernel_qwen4_gdn_front(
        constant ds4_metal_args_qwen4_gdn_front & args,
        device float       *qkv,
        device float       *state,
        device const float *conv_w,
        device const float *mixed,
        device const char  *w_alpha,
        device const char  *w_beta,
        device const float *ssm_a,
        device const float *dt_bias,
        device float       *ga,
        device float       *gb,
        device float       *snap_state,
        device float       *snap2_state,
        device float       *snap3_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    qwen4_gdn_front_one(qkv, state, conv_w, mixed, w_alpha, w_beta, ssm_a, dt_bias, ga, gb,
                        snap_state, snap2_state, snap3_state,
                        args.n_tokens, args.n_k_head, args.n_v_head, args.head_dim, args.conv_kernel,
                        args.weight_type, args.in_dim, args.row_bytes, args.snap_tok, args.snap2_tok, args.snap3_tok,
                        tgpig.x, tid, ntg.x, sgitg, tiisg);
}

struct ds4_metal_args_qwen4_gdn_one {
    ds4_metal_args_qwen4_gdn_front front;
    float    eps;
    uint32_t gated;
};

/* layer: own: Qwen3.8's one-row gated delta-net by key head: the front's body, its three value heads' scan, then their gated norm, in one threadgroup */
kernel void kernel_qwen4_gdn_one(
        constant ds4_metal_args_qwen4_gdn_one & args,
        device float       *qkv,
        device float       *hist,
        device const float *conv_w,
        device const float *mixed,
        device const char  *w_alpha,
        device const char  *w_beta,
        device const float *ssm_a,
        device const float *dt_bias,
        device float       *ga,
        device float       *gb,
        device float       *state,
        device float       *out,
        device const float *z,
        device const float *weight,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constant ds4_metal_args_qwen4_gdn_front & f = args.front;
    const uint h = tgpig.x;
    qwen4_gdn_front_one(qkv, hist, conv_w, mixed, w_alpha, w_beta, ssm_a, dt_bias, ga, gb,
                        hist, hist, hist,
                        f.n_tokens, f.n_k_head, f.n_v_head, f.head_dim, f.conv_kernel,
                        f.weight_type, f.in_dim, f.row_bytes, f.snap_tok, f.snap2_tok, f.snap3_tok,
                        h, tid, ntg.x, sgitg, tiisg);
    const uint D = 128, dk0 = tiisg * 4;
    const uint per_k = f.n_v_head / f.n_k_head;
    const uint nsg = ntg.x / 32;
    for (uint job = sgitg; job < per_k * (D / 4); job += nsg) {
        const uint hv = h + (job / (D / 4)) * f.n_k_head;
        const uint dv0 = (job % (D / 4)) * 4;
        const uint kh = hv % f.n_k_head;
        float4 s[4];
        device float *srow = state + ((uint64_t)hv * D + dv0) * D + dk0;
        for (uint r = 0; r < 4; r++) s[r] = *(device const float4 *)(srow + r * D);
        const float4 q = *(device const float4 *)(qkv + kh * D + dk0);
        const float4 k = *(device const float4 *)(qkv + (f.n_k_head + kh) * D + dk0);
        const float4 v = *(device const float4 *)(qkv + 2 * f.n_k_head * D + hv * D + dv0);
        const float g = ga[hv];
        const float beta = gb[hv];
        float u[4], o[4];
        for (uint r = 0; r < 4; r++) { s[r] *= g; u[r] = dot(s[r], k); }
        for (uint r = 0; r < 4; r++) u[r] = simd_sum(u[r]);
        for (uint r = 0; r < 4; r++) { s[r] += k * ((v[r] - u[r]) * beta); o[r] = dot(s[r], q); }
        for (uint r = 0; r < 4; r++) o[r] = simd_sum(o[r]);
        if (tiisg == 0) {
            *(device float4 *)(out + (uint64_t)hv * D + dv0) = float4(o[0], o[1], o[2], o[3]);
        }
        for (uint r = 0; r < 4; r++) *(device float4 *)(srow + r * D) = s[r];
    }
    if (!args.gated) return;
    threadgroup_barrier(mem_flags::mem_device);
    if (sgitg >= per_k) return;
    const uint j = h + sgitg * f.n_k_head;
    const uint HD = f.head_dim;
    const uint npt = HD / 32;
    const uint64_t base = (uint64_t)j * HD + tiisg * npt;
    float ss = 0.0f;
    for (uint i = 0; i < npt; i++) ss += out[base + i] * out[base + i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)HD + args.eps);
    for (uint i = 0; i < npt; i++) {
        const float v = out[base + i] * r * weight[tiisg * npt + i] * core_moe_sigmoid(z[base + i]);
        out[base + i] = v;
    }
}

struct ds4_metal_args_qwen4_gdn_scan_norm {
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t gated;
    float    eps;
};

/* layer: own: Qwen3.8 one-row GDN scan and gated norm at one threadgroup per value head */
kernel void kernel_qwen4_gdn_scan_norm_one(
        constant ds4_metal_args_qwen4_gdn_scan_norm & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device float       *state,
        device float       *out,
        device const float *z,
        device const float *weight,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hv = tgpig.x;
    if (hv >= args.n_v_head) return;
    constexpr uint D = 128u;
    const uint kh = hv % args.n_k_head;
    const uint dk0 = (uint)tiisg * 4u;
    const float4 q = *(device const float4 *)(qkv + kh * D + dk0);
    const float4 k = *(device const float4 *)(qkv + (args.n_k_head + kh) * D + dk0);
    const float g = ga[hv];
    const float beta = gb[hv];
    threadgroup float o_tg[128];
    const uint v_base = (uint)sgitg * 16u;
    for (uint pass = 0u; pass < 4u; pass++) {
        const uint dv0 = v_base + pass * 4u;
        device float *srow = state + ((uint64_t)hv * D + dv0) * D + dk0;
        float4 s0 = *(device const float4 *)(srow + 0u * D) * g;
        float4 s1 = *(device const float4 *)(srow + 1u * D) * g;
        float4 s2 = *(device const float4 *)(srow + 2u * D) * g;
        float4 s3 = *(device const float4 *)(srow + 3u * D) * g;
        const float4 v = *(device const float4 *)(qkv + (2u * args.n_k_head + hv) * D + dv0);
        const float u0 = simd_sum(dot(s0, k));
        const float u1 = simd_sum(dot(s1, k));
        const float u2 = simd_sum(dot(s2, k));
        const float u3 = simd_sum(dot(s3, k));
        s0 += k * ((v.x - u0) * beta);
        s1 += k * ((v.y - u1) * beta);
        s2 += k * ((v.z - u2) * beta);
        s3 += k * ((v.w - u3) * beta);
        const float o0 = simd_sum(dot(s0, q));
        const float o1 = simd_sum(dot(s1, q));
        const float o2 = simd_sum(dot(s2, q));
        const float o3 = simd_sum(dot(s3, q));
        *(device float4 *)(srow + 0u * D) = s0;
        *(device float4 *)(srow + 1u * D) = s1;
        *(device float4 *)(srow + 2u * D) = s2;
        *(device float4 *)(srow + 3u * D) = s3;
        if (tiisg == 0u) {
            const float4 ov = float4(o0, o1, o2, o3);
            if (args.gated) *(threadgroup float4 *)(o_tg + dv0) = ov;
            else *(device float4 *)(out + (uint64_t)hv * D + dv0) = ov;
        }
    }
    if (!args.gated) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg != 0u) return;
    const uint d0 = (uint)tiisg * 4u;
    const uint64_t base = (uint64_t)hv * D + d0;
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; i++) ss += o_tg[d0 + i] * o_tg[d0 + i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)D + args.eps);
    for (uint i = 0u; i < 4u; i++) {
        out[base + i] = o_tg[d0 + i] * r * weight[d0 + i] * core_moe_sigmoid(z[base + i]);
    }
}

/* layer: own: Qwen3.8's gated delta-net front over a window's rows: each channel convolved through the rows in turn, every row's gates and norms at once */
kernel void kernel_qwen4_gdn_front_window(
        constant ds4_metal_args_qwen4_gdn_front & args,
        device float       *qkv,
        device float       *state,
        device const float *conv_w,
        device const float *mixed,
        device const char  *w_alpha,
        device const char  *w_beta,
        device const float *ssm_a,
        device const float *dt_bias,
        device float       *ga,
        device float       *gb,
        device float       *snap_state,
        device float       *snap2_state,
        device float       *snap3_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x, Hk = args.n_k_head, Hv = args.n_v_head, D = args.head_dim, K = args.conv_kernel;
    if (h >= Hk) return;
    const uint T = args.n_tokens, C = 2 * Hk * D + Hv * D;
    const uint per_k = Hv / Hk, gates = 2 * per_k;
    const uint n_ch = (2 + per_k) * D;
    const uint nth = ntg.x, nsg = nth / 32;
    for (uint cl = tid; cl < n_ch; cl += nth) {
        const uint c = qwen4_gdn_front_channel(h, cl, Hk, D);
        for (uint tok = 0; tok < T; tok++) {
            qwen4_gdn_front_conv(qkv + (uint64_t)tok * C, state, conv_w, c, C, K);
            qwen4_gdn_front_snap(snap_state, state, tok == args.snap_tok, c, C, K);
            qwen4_gdn_front_snap(snap2_state, state, tok == args.snap2_tok, c, C, K);
            qwen4_gdn_front_snap(snap3_state, state, tok == args.snap3_tok, c, C, K);
        }
    }
    for (uint task = nsg - 1u - (uint)sgitg; task < T * gates; task += nsg) {
        const uint tok = task / gates, rr = task - tok * gates;
        qwen4_gdn_front_gate(mixed + (uint64_t)tok * args.in_dim, w_alpha, w_beta, ssm_a, dt_bias,
                             ga + (uint64_t)tok * Hv, gb + (uint64_t)tok * Hv, h + (rr / 2) * Hk, (rr & 1u) != 0u,
                             args.weight_type, args.in_dim, args.row_bytes, tiisg);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint task = sgitg; task < 2 * T; task += nsg) {
        const bool q = (task & 1u) == 0u;
        qwen4_gdn_front_norm(qkv + (uint64_t)(task / 2) * C + (q ? h * D : Hk * D + h * D), D, q, tiisg);
    }
}

struct ds4_metal_args_qwen4_gdn_front_rows {
    uint32_t n_rows;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t conv_kernel;
    uint32_t weight_type;
    uint32_t in_dim;
    uint32_t row_bytes;
};

/* layer: own: Qwen3.8's gated delta-net front, each session's rows of a batch through the one-row front's own code */
kernel void kernel_qwen4_gdn_front_rows(
        constant ds4_metal_args_qwen4_gdn_front_rows & args,
        device float       *qkv,
        device const float *conv_w,
        device const float *mixed,
        device const char  *w_alpha,
        device const char  *w_beta,
        device const float *ssm_a,
        device const float *dt_bias,
        device float       *ga,
        device float       *gb,
        device const ds4_metal_qwen4_gdn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint r = tgpig.x;
    if (r >= args.n_rows) return;
    const ds4_metal_qwen4_gdn_row e = rows[r];
    const uint Hk = args.n_k_head, Hv = args.n_v_head, D = args.head_dim;
    const uint C = 2 * Hk * D + Hv * D;
    device float *hist = reinterpret_cast<device float *>(e.hist);
    device float *snap = e.snap_hist ? reinterpret_cast<device float *>(e.snap_hist) : hist;
    device float *snap2 = e.snap2_hist ? reinterpret_cast<device float *>(e.snap2_hist) : hist;
    qwen4_gdn_front_one(qkv + (uint64_t)e.row0 * C, hist, conv_w, mixed + (uint64_t)e.row0 * args.in_dim, w_alpha, w_beta,
                        ssm_a, dt_bias, ga + (uint64_t)e.row0 * Hv, gb + (uint64_t)e.row0 * Hv, snap, snap2, hist,
                        e.n_tok, Hk, Hv, D, args.conv_kernel, args.weight_type, args.in_dim, args.row_bytes,
                        e.snap_hist ? 0u : 0xffffffffu, e.snap2_hist ? 1u : 0xffffffffu, 0xffffffffu,
                        tgpig.y, tid, ntg.x, sgitg, tiisg);
}

/* layer: own: Qwen3.8's batched gated delta-net front sharing conv, alpha and beta weights across 2 to 8 single-token sessions */
template <short T>
kernel void kernel_qwen4_gdn_front_rows_shared(
        constant ds4_metal_args_qwen4_gdn_front_rows & args,
        device float       *qkv,
        device const float *conv_w,
        device const float *mixed,
        device const char  *w_alpha,
        device const char  *w_beta,
        device const float *ssm_a,
        device const float *dt_bias,
        device float       *ga,
        device float       *gb,
        device const ds4_metal_qwen4_gdn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint slot = tgpig.y;
    const uint Hk = args.n_k_head, Hv = args.n_v_head, D = args.head_dim, K = args.conv_kernel;
    const uint per_k = Hv / Hk;
    if (h >= Hk || slot >= 2u + per_k) return;
    const uint C = 2u * Hk * D + Hv * D;
    const uint nth = ntg.x, nsg = nth / 32u;

    if (slot < 2u) {
        threadgroup float sh_qk[T][128];
        const uint ch_base = (slot == 0u ? h : Hk + h) * D;
        for (uint i = tid; i < D; i += nth) {
            const uint c = ch_base + i;
            float taps[4];
            for (uint t = 0; t < K; t++) taps[t] = conv_w[c * K + t];
            for (short r = 0; r < T; r++) {
                const ds4_metal_qwen4_gdn_row e = rows[r];
                device float *hist = reinterpret_cast<device float *>(e.hist);
                const float raw = qkv[(uint64_t)e.row0 * C + c];
                float acc = taps[K - 1u] * raw;
                for (uint t = 0; t + 1u < K; t++) acc += taps[t] * hist[t * C + c];
                for (uint t = 0; t + 2u < K; t++) hist[t * C + c] = hist[(t + 1u) * C + c];
                hist[(K - 2u) * C + c] = raw;
                if (e.snap_hist) {
                    device float *sh = reinterpret_cast<device float *>(e.snap_hist);
                    for (uint t = 0; t + 1u < K; t++) sh[t * C + c] = hist[t * C + c];
                }
                sh_qk[r][i] = core_moe_silu(acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint npt = D / 32u;
        for (uint r = sgitg; r < (uint)T; r += nsg) {
            const uint row0 = rows[r].row0;
            float ss = 0.0f;
            for (uint j = 0; j < npt; j++) {
                const float v = sh_qk[r][tiisg + 32u * j];
                ss += v * v;
            }
            ss = simd_sum(ss);
            const float sc = rsqrt(ss + 1e-6f) * (slot == 0u ? rsqrt((float)D) : 1.0f);
            device float *dst = qkv + (uint64_t)row0 * C + ch_base;
            for (uint j = 0; j < npt; j++) dst[tiisg + 32u * j] = sh_qk[r][tiisg + 32u * j] * sc;
        }
        return;
    }

    const uint jv = h + (slot - 2u) * Hk;
    const uint ch_base = 2u * Hk * D + jv * D;
    for (uint i = tid; i < D; i += nth) {
        const uint c = ch_base + i;
        float taps[4];
        for (uint t = 0; t < K; t++) taps[t] = conv_w[c * K + t];
        for (short r = 0; r < T; r++) {
            const ds4_metal_qwen4_gdn_row e = rows[r];
            device float *hist = reinterpret_cast<device float *>(e.hist);
            device float *dst = qkv + (uint64_t)e.row0 * C;
            const float raw = dst[c];
            float acc = taps[K - 1u] * raw;
            for (uint t = 0; t + 1u < K; t++) acc += taps[t] * hist[t * C + c];
            for (uint t = 0; t + 2u < K; t++) hist[t * C + c] = hist[(t + 1u) * C + c];
            hist[(K - 2u) * C + c] = raw;
            dst[c] = core_moe_silu(acc);
            if (e.snap_hist) {
                device float *sh = reinterpret_cast<device float *>(e.snap_hist);
                for (uint t = 0; t + 1u < K; t++) sh[t * C + c] = hist[t * C + c];
            }
        }
    }
    if (sgitg < 2u) {
        uint row0[T];
#pragma unroll
        for (short r = 0; r < T; r++) row0[r] = rows[r].row0;
        device const char *wrow = (sgitg == 1u ? w_beta : w_alpha) + (uint64_t)jv * args.row_bytes;
        float vals[T];
        qwen4_row_dot_rows_indirect<T>(wrow, mixed, row0, args.weight_type, args.in_dim, tiisg, vals);
        if (tiisg == 0) {
            if (sgitg == 1u) {
#pragma unroll
                for (short r = 0; r < T; r++) gb[(uint64_t)row0[r] * Hv + jv] = core_moe_sigmoid(vals[r]);
            } else {
                const float sa = ssm_a[jv], db = dt_bias[jv];
#pragma unroll
                for (short r = 0; r < T; r++) ga[(uint64_t)row0[r] * Hv + jv] = exp(sa * qwen4_softplus(vals[r] + db));
            }
        }
    }
}

#define QWEN4_GDN_FRONT_SHARED_INSTANCE(T_) \
template [[host_name("kernel_qwen4_gdn_front_rows_shared" #T_)]] \
kernel void kernel_qwen4_gdn_front_rows_shared<T_>(constant ds4_metal_args_qwen4_gdn_front_rows &, \
        device float *, device const float *, device const float *, device const char *, device const char *, \
        device const float *, device const float *, device float *, device float *, \
        device const ds4_metal_qwen4_gdn_row *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_GDN_FRONT_SHARED_INSTANCE(2) QWEN4_GDN_FRONT_SHARED_INSTANCE(3) QWEN4_GDN_FRONT_SHARED_INSTANCE(4)
QWEN4_GDN_FRONT_SHARED_INSTANCE(5) QWEN4_GDN_FRONT_SHARED_INSTANCE(6) QWEN4_GDN_FRONT_SHARED_INSTANCE(7)
QWEN4_GDN_FRONT_SHARED_INSTANCE(8)

template <typename W>
kernel void kernel_qwen4_hc_combine_norm(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const float *R,
        device const float *gamma,
        device const char  *w_inject,
        device float       *xn,
        device float       *inj_part,
        device float *next_R, device const float *blk, device const float *old_inj,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x / QWEN4_HC_CHUNKS;
    const uint chunk = tgpig.x % QWEN4_HC_CHUNKS;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[5][32];
    device const float *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *b = blk + (uint64_t)tok * E;
    device const float *oi = old_inj + (uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS * args.n_hc;
    const W w(w_inject);
    const float weight = qwen4_hc_inject_weight(oi, args.n_hc, s);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    const uint i0 = chunk * per, i1 = min(E, i0 + per);
    if constexpr (metal::is_same_v<W, qwen4_w_f16>) {
        if (args.pad2 && (E & 3u) == 0u && (per & 3u) == 0u) {
            const uint E4 = E >> 2, c0 = i0 >> 2, c1 = i1 >> 2;
            device const float4 *r4 = (device const float4 *)r;
            device const float4 *b4 = (device const float4 *)b;
            device const float4 *g4 = (device const float4 *)g;
            device float4 *nr4 = (device float4 *)(next_R + ((uint64_t)tok * args.n_hc + s) * E);
            device float4 *o4 = (device float4 *)o;
            device const half4 *w4 = (device const half4 *)w_inject;
            const uint dim4 = dim >> 2, se4 = (s * E) >> 2;
            float ss = 0.0f;
            for (uint k = tid; k < E4; k += nth) {
                const float4 cv = r4[k] + weight * b4[k];
                ss += dot(cv, cv);
            }
            ss = simd_sum(ss);
            if (tiisg == 0) red[0][sgitg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint q = 0; q < nsg; q++) tot += red[0][q];
            const float inv = rsqrt(tot / (float)E + args.eps);
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint k = c0 + tid; k < c1; k += nth) {
                const float4 combined = r4[k] + weight * b4[k];
                nr4[k] = combined;
                const float4 v = combined * inv * g4[k];
                o4[k] = v;
                for (uint j = 0; j < 4; j++) {
                    if (j < args.n_inject) acc[j] += dot(float4(w4[(uint64_t)j * dim4 + se4 + k]), v);
                }
            }
            for (uint j = 0; j < 4; j++) {
                if (j >= args.n_inject) break;
                const float a = simd_sum(acc[j]);
                if (tiisg == 0) red[1 + j][sgitg] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < args.n_inject) {
                float a = 0.0f;
                for (uint q = 0; q < nsg; q++) a += red[1 + tid][q];
                inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
            }
            return;
        }
    }
    float ss = 0.0f;
#ifndef DS4_METAL_DISABLE_HC_PRELOAD
    for (uint i0 = tid; i0 < E; i0 += 8u * nth) {
        float vr[8], vb[8];
        for (uint k = 0; k < 8u; k++) {
            const uint idx = min(i0 + k * nth, E - 1u);
            vr[k] = r[idx];
            vb[k] = b[idx];
        }
        for (uint k = 0; k < 8u; k++) {
            if (i0 + k * nth < E) {
                const float v = vr[k] + weight * vb[k];
                ss += v * v;
            }
        }
    }
#else
    for (uint i = tid; i < E; i += nth) { float v = r[i] + weight * b[i]; ss += v * v; }
#endif
    ss = simd_sum(ss);
    if (tiisg == 0) red[0][sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[0][q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = i0 + tid; i < i1; i += nth) {
        const float combined = r[i] + weight * b[i];
        next_R[((uint64_t)tok * args.n_hc + s) * E + i] = combined;
        const float v = combined * inv * g[i];
        o[i] = v;
        for (uint j = 0; j < 4; j++) {
            if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
        }
    }
    for (uint j = 0; j < 4; j++) {
        if (j >= args.n_inject) break;
        const float a = simd_sum(acc[j]);
        if (tiisg == 0) red[1 + j][sgitg] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < args.n_inject) {
        float a = 0.0f;
        for (uint q = 0; q < nsg; q++) a += red[1 + tid][q];
        inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
    }
}

#define QWEN4_HC_COMBINE_NORM_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_combine_norm_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_combine_norm<W>(constant ds4_metal_args_qwen4_hc_norm &, device const float *, \
        device const float *, device const char *, device float *, device float *, device float *, device const float *, device const float *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_COMBINE_NORM_INSTANCE(f16, qwen4_w_f16)

#ifdef DS4_METAL_HAS_TENSOR
struct ds4_metal_args_qwen4_gdn_wy {
    uint32_t n_tokens;
    uint32_t tok0;
    uint32_t n_chunks;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

/* layer: own: Qwen3.8 chunked WY NAX GDN prep (C=64 rank-1 block inversion, fully parallel across chunks and heads) */
kernel void kernel_qwen4_gdn_wy_prep(
        constant ds4_metal_args_qwen4_gdn_wy &a,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device half *W_out,
        device half *K_sc_out,
        device half *U_raw_out,
        device half *Q_sc_out,
        device half *QKT_out,
        device float *decay_out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    const uint c = tgpig.x, h = tgpig.y;
    if (c >= a.n_chunks || h >= a.n_v_head) return;
    const uint kh = (a.pad0 + h) % a.n_k_head;
    const uint conv_dim = (2u * a.n_k_head + a.n_v_head) * 128u;
    const uint t0 = a.tok0 + c * 64u;
    const uint rem = t0 < a.n_tokens ? min(64u, a.n_tokens - t0) : 0u;
    const uint64_t ch = (uint64_t)h * a.n_chunks + c;

    threadgroup float A_tg[64u * 64u];
    threadgroup half A2_tg[64u * 64u];
    threadgroup float L_tg[64u];
    threadgroup float beta_tg[64u];

    device half *W_ptr = W_out + ch * (64u * 128u);
    device half *K_ptr = K_sc_out + ch * (64u * 128u);
    device half *U_ptr = U_raw_out + ch * (64u * 128u);
    device half *Q_ptr = Q_sc_out + ch * (64u * 128u);
    device half *QKT_ptr = QKT_out + ch * (64u * 64u);

    const uint d4 = (uint)lane * 4u;
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < 64u; i++) {
            if (i < rem) {
                const float gv = ga[(uint64_t)(t0 + i) * a.n_v_head + h];
                acc += log(max(gv, 1.0e-30f));
            }
            L_tg[i] = acc;
        }
        decay_out[ch] = exp(L_tg[63u]);
    }
    for (uint i = (uint)sg; i < 64u; i += 4u) {
        half4 kf = half4(0.0h), qf = half4(0.0h);
        float bf = 0.0f;
        if (i < rem) {
            device const float *base = qkv + (uint64_t)(t0 + i) * conv_dim;
            qf = half4(*(device const float4 *)(base + kh * 128u + d4));
            kf = half4(*(device const float4 *)(base + (a.n_k_head + kh) * 128u + d4));
            bf = gb[(uint64_t)(t0 + i) * a.n_v_head + h];
        }
        *(device half4 *)(K_ptr + i * 128u + d4) = kf;
        *(device half4 *)(Q_ptr + i * 128u + d4) = qf;
        if (lane == 0u) beta_tg[i] = bf;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    auto K_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(K_ptr, dextents<int32_t, 2>(128, 64));
    auto Q_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_ptr, dextents<int32_t, 2>(128, 64));
    auto A_ten = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(A_tg, dextents<int32_t, 2>(64, 64));
    auto QK_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(A2_tg, dextents<int32_t, 2>(64, 64));

    constexpr auto kk_desc = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<kk_desc, execution_simdgroups<4>> op_kk;
    op_kk.run(K_ten, K_ten, A_ten);
    op_kk.run(Q_ten, K_ten, QK_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = (uint)tid; idx < 64u * 64u; idx += 128u) {
        const uint i = idx >> 6u, j = idx & 63u;
        const float qk = (i < rem && j <= i) ? (exp(L_tg[i] - L_tg[j]) * (float)A2_tg[idx]) : 0.0f;
        QKT_ptr[idx] = (half)qk;
        float val = 0.0f;
        if (j == i) val = 1.0f;
        else if (j < i) val = beta_tg[i] * exp(L_tg[i] - L_tg[j]) * A_tg[idx];
        A_tg[idx] = val;
    }
    for (uint i = (uint)sg; i < 64u; i += 4u) {
        const float sc = i < rem ? exp(L_tg[i]) : 0.0f;
        device half4 *qp = (device half4 *)(Q_ptr + i * 128u + d4);
        *qp = half4(float4(*qp) * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint b0 = (uint)sg * 16u;
        const uint col = (uint)lane & 15u;
        float inv_col[16];
        for (uint r = 0u; r < 16u; r++) inv_col[r] = (r == col) ? 1.0f : 0.0f;
        if (lane < 16u) {
            for (uint r = 1u; r < 16u; r++) {
                const float mij = A_tg[(b0 + r) * 64u + b0 + col];
                float s = (col < r) ? -mij : 0.0f;
                for (uint k = 1u; k < r; k++) {
                    const float mik = simd_shuffle(mij, (ushort)k);
                    if (col < k) s = fma(-mik, inv_col[k], s);
                }
                if (col < r) inv_col[r] = s;
            }
            for (uint r = 0u; r < 16u; r++) {
                if (col <= r) A_tg[(b0 + r) * 64u + b0 + col] = inv_col[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float *Tf = (threadgroup float *)A2_tg;
    {
        const uint blk = (uint)sg >> 1u;
        const uint rb = blk * 32u + 16u, cb = blk * 32u;
        const uint sub = ((uint)sg & 1u) * 32u + (uint)lane;
        for (uint pass = 0u; pass < 4u; pass++) {
            const uint idx = pass * 64u + sub;
            const uint r = idx >> 4u, col = idx & 15u;
            float sum = 0.0f;
            for (uint k = col; k < 16u; k++) {
                sum = fma(A_tg[(rb + r) * 64u + cb + k], A_tg[(cb + k) * 64u + cb + col], sum);
            }
            Tf[blk * 256u + idx] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint blk = (uint)sg >> 1u;
        const uint rb = blk * 32u + 16u, cb = blk * 32u;
        const uint sub = ((uint)sg & 1u) * 32u + (uint)lane;
        for (uint pass = 0u; pass < 4u; pass++) {
            const uint idx = pass * 64u + sub;
            const uint r = idx >> 4u, col = idx & 15u;
            float sum = 0.0f;
            for (uint k = 0u; k <= r; k++) {
                sum = fma(A_tg[(rb + r) * 64u + rb + k], Tf[blk * 256u + k * 16u + col], sum);
            }
            A_tg[(rb + r) * 64u + cb + col] = -sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = (uint)tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5u, col = idx & 31u;
        float sum = 0.0f;
        for (uint k = col; k < 32u; k++) {
            sum = fma(A_tg[(32u + r) * 64u + k], A_tg[k * 64u + col], sum);
        }
        Tf[idx] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = (uint)tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5u, col = idx & 31u;
        float sum = 0.0f;
        for (uint k = 0u; k <= r; k++) {
            sum = fma(A_tg[(32u + r) * 64u + 32u + k], Tf[k * 32u + col], sum);
        }
        A_tg[(32u + r) * 64u + col] = -sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = (uint)tid; idx < 64u * 64u; idx += 128u) {
        const uint i = idx >> 6u, j = idx & 63u;
        A2_tg[idx] = (j <= i) ? (half)(A_tg[idx] * beta_tg[j] * exp(L_tg[j])) : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto A2_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(A2_tg, dextents<int32_t, 2>(64, 64));
    auto W_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(128, 64));
    constexpr auto wu_desc = matmul2d_descriptor(64, 128, 64, false, false, false);
    matmul2d<wu_desc, execution_simdgroups<4>> op_wu;
    op_wu.run(A2_ten, K_ten, W_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = (uint)tid; idx < 64u * 64u; idx += 128u) {
        const uint i = idx >> 6u, j = idx & 63u;
        A2_tg[idx] = (j <= i) ? (half)(A_tg[idx] * beta_tg[j]) : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half *V_tg = (threadgroup half *)A_tg;
    for (uint idx = (uint)tid; idx < 64u * 32u; idx += 128u) {
        const uint i = idx >> 5u, vd4 = (idx & 31u) * 4u;
        half4 vv = half4(0.0h);
        if (i < rem) {
            device const float *base = qkv + (uint64_t)(t0 + i) * conv_dim;
            vv = half4(*(device const float4 *)(base + (2u * a.n_k_head + h) * 128u + vd4));
        }
        *(threadgroup half4 *)(V_tg + i * 128u + vd4) = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto V_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(V_tg, dextents<int32_t, 2>(128, 64));
    auto U_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(U_ptr, dextents<int32_t, 2>(128, 64));
    op_wu.run(A2_ten, V_ten, U_ten);

    const float L_end = L_tg[63u];
    for (uint i = (uint)sg; i < 64u; i += 4u) {
        const float sc = i < rem ? exp(L_end - L_tg[i]) : 0.0f;
        device half4 *kp = (device half4 *)(K_ptr + i * 128u + d4);
        *kp = half4(float4(*kp) * sc);
    }
}

/* layer: own: Qwen3.8 chunked WY NAX GDN state recurrence (C=64, 32 value rows per TG -> 4 TGs per head) */
kernel void kernel_qwen4_gdn_wy_scan(
        constant ds4_metal_args_qwen4_gdn_wy &a,
        device const half *W_in,
        device const half *K_sc_in,
        device const half *U_raw_in,
        device const half *Q_sc_in,
        device const half *QKT_in,
        device const float *decay_in,
        device float *state,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint v0 = tgpig.x * 32u;
    const uint h = tgpig.y;
    if (h >= a.n_v_head || v0 >= 128u) return;

    threadgroup half S_h[32u * 128u];
    threadgroup half WS_h[64u * 32u];
    threadgroup float O_tg[64u * 32u];

    device float *sbase = state + ((uint64_t)h * 128u + v0) * 128u;
    for (uint idx = (uint)tid; idx < 32u * 32u; idx += 128u) {
        *(threadgroup half4 *)(S_h + idx * 4u) = half4(*(device const float4 *)(sbase + idx * 4u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto Sh_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(S_h, dextents<int32_t, 2>(128, 32));
    auto WSh_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(WS_h, dextents<int32_t, 2>(32, 64));
    auto O_ten = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(O_tg, dextents<int32_t, 2>(32, 64));

    constexpr auto ws_desc = matmul2d_descriptor(64, 32, 128, false, true, false);
    constexpr auto qu_desc = matmul2d_descriptor(64, 32, 64, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto uk_desc = matmul2d_descriptor(32, 128, 64, true, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ws_desc, execution_simdgroups<4>> op_ws;
    matmul2d<qu_desc, execution_simdgroups<4>> op_qu;
    matmul2d<uk_desc, execution_simdgroups<4>> op_uk;

    for (uint c = 0u; c < a.n_chunks; c++) {
        const uint t0 = a.tok0 + c * 64u;
        const uint rem = t0 < a.n_tokens ? min(64u, a.n_tokens - t0) : 0u;
        const uint64_t ch = (uint64_t)h * a.n_chunks + c;

        device const half *W_ptr = W_in + ch * (64u * 128u);
        device const half *K_ptr = K_sc_in + ch * (64u * 128u);
        device const half *U_ptr = U_raw_in + ch * (64u * 128u);
        device const half *Q_ptr = Q_sc_in + ch * (64u * 128u);
        device const half *QKT_ptr = QKT_in + ch * (64u * 64u);
        const half dec_h = (half)decay_in[ch];

        auto W_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)W_ptr, dextents<int32_t, 2>(128, 64));
        auto K_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)K_ptr, dextents<int32_t, 2>(128, 64));
        auto Q_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)Q_ptr, dextents<int32_t, 2>(128, 64));
        auto QKT_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)QKT_ptr, dextents<int32_t, 2>(64, 64));

        op_ws.run(W_ten, Sh_ten, WSh_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = (uint)tid; idx < 64u * 8u; idx += 128u) {
            const uint i = idx >> 3u, v4 = (idx & 7u) * 4u;
            const half4 ur = *(device const half4 *)(U_ptr + i * 128u + v0 + v4);
            const half4 ws = *(threadgroup const half4 *)(WS_h + i * 32u + v4);
            *(threadgroup half4 *)(WS_h + i * 32u + v4) = ur - ws;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_ws.run(Q_ten, Sh_ten, O_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qu.run(QKT_ten, WSh_ten, O_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = (uint)tid; idx < rem * 8u; idx += 128u) {
            const uint i = idx >> 3u, v4 = (idx & 7u) * 4u;
            *(device float4 *)(out + ((uint64_t)(t0 + i) * a.n_v_head + h) * 128u + v0 + v4) =
                *(threadgroup const float4 *)(O_tg + i * 32u + v4);
        }

        for (uint idx = (uint)tid; idx < 32u * 32u; idx += 128u) {
            *(threadgroup half4 *)(S_h + idx * 4u) *= dec_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_uk.run(WSh_ten, K_ten, Sh_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = (uint)tid; idx < 32u * 32u; idx += 128u) {
        *(device float4 *)(sbase + idx * 4u) = float4(*(threadgroup const half4 *)(S_h + idx * 4u));
    }
}

struct ds4_metal_args_qwen4_shared_mid {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t row_bytes;
    uint32_t write_half;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

/* layer: own: Qwen3.8's NAX prefill shared-expert Q8_0 gate+up+SwiGLU with optional FP16 output for down projection */
template <int BM>
kernel void kernel_qwen4_shared_mid_q8_0_nax_impl(
        constant ds4_metal_args_qwen4_shared_mid & args,
        device const char *w_gate,
        device const char *w_up,
        device const half *x_half,
        device float      *out_mid,
        device half       *out_mid_half,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int BN   = 32;
    constexpr int BK   = 32;
    constexpr int BKP  = BK + 8;
    constexpr int NC   = BK / 16;
    constexpr int SM   = 16;
    constexpr int TILE = BN * BKP;

    threadgroup half Wg[2 * TILE];
    threadgroup half Wu[2 * TILE];

    const int r1 = (int)tgpig.x * BM;
    const uint r0 = tgpig.y * (uint)BN;
    const int K = (int)args.in_dim;

    const bool is_up = (BM == 64) ? (tiitg >= 64u) : false;
    const uint sub = (BM == 64) ? (tiitg & 63u) : (uint)tiitg;
    const uint lrow = sub >> 1u;
    const short lc16 = (short)(sub & 1u);
    const bool w_ok = r0 + lrow < args.out_dim;
    const uint w_row = min(r0 + lrow, args.out_dim - 1u);
    device const block_q8_0 *wlg = (device const block_q8_0 *)(w_gate + (uint64_t)w_row * args.row_bytes);
    device const block_q8_0 *wlu = (device const block_q8_0 *)(w_up   + (uint64_t)w_row * args.row_bytes);
    const uint wd = lrow * (uint)BKP + (uint)lc16 * 16u;
    ds4_core_stage_q8_0 st0, st1;

    const int ntok = (int)args.n_tokens;
    const int sm = SM * (int)sgitg;
    const int rows = min(SM, ntok - r1 - sm);
    const short2 fc = ds4_core_frag_coord(lane);
    const int ldx = K;
    const int t0 = min(r1 + sm + (int)fc.y, ntok - 1);
    const int t1 = min(r1 + sm + (int)fc.y + 8, ntok - 1);
    device const half *x0 = x_half + (uint64_t)t0 * (uint64_t)ldx + fc.x;
    device const half *x1 = x_half + (uint64_t)t1 * (uint64_t)ldx + fc.x;

    vec<float, 8> acc_g0 = 0.0f, acc_g1 = 0.0f;
    vec<float, 8> acc_u0 = 0.0f, acc_u1 = 0.0f;
    half4 a_cur[NC][2];
    half4 a_next[NC][2];

    if constexpr (BM == 64) {
        device const block_q8_0 *wl = is_up ? wlu : wlg;
        threadgroup half4 *d = (threadgroup half4 *)((is_up ? Wu : Wg) + wd);
        if (w_ok) {
            st0.fetch(wl, lc16);
            st0.store(d);
        } else {
            FOR_UNROLL (short q = 0; q < 4; q++) d[q] = half4(0.0h);
        }
        (void)st1;
    } else {
        threadgroup half4 *dg = (threadgroup half4 *)(Wg + wd);
        threadgroup half4 *du = (threadgroup half4 *)(Wu + wd);
        if (w_ok) {
            st0.fetch(wlg, lc16);
            st1.fetch(wlu, lc16);
            st0.store(dg);
            st1.store(du);
        } else {
            FOR_UNROLL (short q = 0; q < 4; q++) {
                dg[q] = half4(0.0h);
                du[q] = half4(0.0h);
            }
        }
    }
    if (rows > 0) {
        FOR_UNROLL (short s = 0; s < NC; s++) {
            a_cur[s][0] = *(device const half4 *)(x0 + s * 16);
            a_cur[s][1] = *(device const half4 *)(x1 + s * 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0, it = 0; k < K; k += BK, it++) {
        const bool more = k + BK < K;
        if (more) {
            const int blk = (k + BK) / 32;
            if constexpr (BM == 64) {
                if (w_ok) st0.fetch((is_up ? wlu : wlg) + blk, lc16);
            } else {
                if (w_ok) {
                    st0.fetch(wlg + blk, lc16);
                    st1.fetch(wlu + blk, lc16);
                }
            }
        }
        if (rows > 0) {
            const int kn = more ? k + BK : k;
            FOR_UNROLL (short s = 0; s < NC; s++) {
                a_next[s][0] = *(device const half4 *)(x0 + kn + s * 16);
                a_next[s][1] = *(device const half4 *)(x1 + kn + s * 16);
            }
            const int tile_off = (it & 1) * TILE + (int)fc.y * BKP + (int)fc.x;
            threadgroup const half *wgs = Wg + tile_off;
            threadgroup const half *wus = Wu + tile_off;
            FOR_UNROLL (short s = 0; s < NC; s++) {
                vec<half, 8> a;
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    a[c]     = a_cur[s][0][c];
                    a[4 + c] = a_cur[s][1][c];
                }
                threadgroup const half *pg0 = wgs + s * 16;
                threadgroup const half *pg1 = pg0 + 16 * BKP;
                threadgroup const half *pu0 = wus + s * 16;
                threadgroup const half *pu1 = pu0 + 16 * BKP;
                vec<half, 8> bg0, bg1, bu0, bu1;
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    bg0[c]     = pg0[c];
                    bg0[4 + c] = pg0[8 * BKP + c];
                    bg1[c]     = pg1[c];
                    bg1[4 + c] = pg1[8 * BKP + c];
                    bu0[c]     = pu0[c];
                    bu0[4 + c] = pu0[8 * BKP + c];
                    bu1[c]     = pu1[c];
                    bu1[4 + c] = pu1[8 * BKP + c];
                }
                ds4_core_frag_mma(acc_g0, acc_g1, a, bg0, bg1);
                ds4_core_frag_mma(acc_u0, acc_u1, a, bu0, bu1);
            }
            FOR_UNROLL (short s = 0; s < NC; s++) {
                a_cur[s][0] = a_next[s][0];
                a_cur[s][1] = a_next[s][1];
            }
        }
        if (more) {
            const int next_buf = ((it + 1) & 1) * TILE;
            if constexpr (BM == 64) {
                threadgroup half4 *d = (threadgroup half4 *)((is_up ? Wu : Wg) + next_buf + wd);
                if (w_ok) st0.store(d);
                else { FOR_UNROLL (short q = 0; q < 4; q++) d[q] = half4(0.0h); }
            } else {
                threadgroup half4 *dg = (threadgroup half4 *)(Wg + next_buf + wd);
                threadgroup half4 *du = (threadgroup half4 *)(Wu + next_buf + wd);
                if (w_ok) {
                    st0.store(dg);
                    st1.store(du);
                } else {
                    FOR_UNROLL (short q = 0; q < 4; q++) {
                        dg[q] = half4(0.0h);
                        du[q] = half4(0.0h);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rows <= 0) return;
    const bool row0_ok = fc.y < rows;
    const bool row1_ok = fc.y + 8 < rows;
    const uint col_base = r0 + (uint)fc.x;
    const uint64_t ldd = args.out_dim;
    device float *d = out_mid + (uint64_t)(r1 + sm + (int)fc.y) * ldd + col_base;
    device half  *dh = out_mid_half + (uint64_t)(r1 + sm + (int)fc.y) * ldd + col_base;
    FOR_UNROLL (short j = 0; j < 2; j++) {
        FOR_UNROLL (short c = 0; c < 4; c++) {
            const uint off = (uint)(j * 16 + c);
            if (col_base + off < args.out_dim) {
                if (row0_ok) {
                    const float g = j == 0 ? acc_g0[c] : acc_g1[c];
                    const float u = j == 0 ? acc_u0[c] : acc_u1[c];
                    const float val = (g / (1.0f + exp(-g))) * u;
                    d[off] = val;
                    if (args.write_half) dh[off] = (half)val;
                }
                if (row1_ok) {
                    const float g = j == 0 ? acc_g0[4 + c] : acc_g1[4 + c];
                    const float u = j == 0 ? acc_u0[4 + c] : acc_u1[4 + c];
                    const float val = (g / (1.0f + exp(-g))) * u;
                    d[8 * ldd + off] = val;
                    if (args.write_half) dh[8 * ldd + off] = (half)val;
                }
            }
        }
    }
}

template [[host_name("kernel_qwen4_shared_mid_q8_0_nax_bm64")]]
kernel void kernel_qwen4_shared_mid_q8_0_nax_impl<64>(
        constant ds4_metal_args_qwen4_shared_mid &, device const char *, device const char *,
        device const half *, device float *, device half *, uint3, ushort, ushort, ushort);
template [[host_name("kernel_qwen4_shared_mid_q8_0_nax_bm32")]]
kernel void kernel_qwen4_shared_mid_q8_0_nax_impl<32>(
        constant ds4_metal_args_qwen4_shared_mid &, device const char *, device const char *,
        device const half *, device float *, device half *, uint3, ushort, ushort, ushort);
#endif
