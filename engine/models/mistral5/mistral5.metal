struct ds4_metal_args_m5_wide {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_streams;
    float eps;
    float max_forget;
    uint32_t pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_wide_mix_norm(
        constant ds4_metal_args_m5_wide &a,
        device const float *streams,
        device const float *read_logits,
        device const float *weight,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint ntg = ntg3.x;
    const uint tok = tgpig.x;
    if (tok >= a.n_tokens) return;
    const uint E = a.n_embd, S = a.n_streams;
    threadgroup float red[16];
    float fac[4];
    for (uint s = 0; s < S && s < 4u; s++) fac[s] = 1.0f / (1.0f + exp(-read_logits[s]));
    if (a.pad0 && (E & 3u) == 0u && E <= 4096u) {
        const uint E4 = E >> 2;
        device const float4 *st4 = (device const float4 *)(streams + (uint64_t)tok * S * E);
        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)(out + (uint64_t)tok * E);
        float4 vals[4];
        float ss = 0.0f;
        uint idx = 0u;
        for (uint c = tid; c < E4; c += ntg, idx++) {
            float4 v = 0.0f;
            for (uint s = 0; s < S && s < 4u; s++) v = fma(float4(fac[s]), st4[(uint64_t)s * E4 + c], v);
            vals[idx] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (tiisg == 0) red[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < ntg / 32u && i < 16u; i++) tot += red[i];
        const float inv = rsqrt(tot / (float)E + a.eps);
        idx = 0u;
        for (uint c = tid; c < E4; c += ntg, idx++) o4[c] = vals[idx] * inv * w4[c];
        return;
    }
    float vals[16];
    float ss = 0.0f;
    uint idx = 0u;
    for (uint c = tid; c < E; c += ntg, idx++) {
        float v = 0.0f;
        for (uint s = 0; s < S && s < 4u; s++)
            v += fac[s] * streams[((uint64_t)tok * S + s) * E + c];
        if (idx < 16u) vals[idx] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < ntg / 32u && i < 16u; i++) tot += red[i];
    const float inv = rsqrt(tot / (float)E + a.eps);
    idx = 0u;
    for (uint c = tid; c < E; c += ntg, idx++) {
        float v;
        if (idx < 16u) {
            v = vals[idx];
        } else {
            v = 0.0f;
            for (uint s = 0; s < S && s < 4u; s++)
                v += fac[s] * streams[((uint64_t)tok * S + s) * E + c];
        }
        out[(uint64_t)tok * E + c] = v * inv * weight[c];
    }
}

/* layer: own: Mistral 5 fused dual wide stream read mix and RMS norm */
kernel void kernel_m5_wide_mix_norm2(
        constant ds4_metal_args_m5_wide &a,
        device const float *streams,
        device const float *read_logits0,
        device const float *weight0,
        device float *out0,
        device const float *read_logits1,
        device const float *weight1,
        device float *out1,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint ntg = ntg3.x;
    const uint tok = tgpig.x;
    if (tok >= a.n_tokens) return;
    const uint E = a.n_embd, S = a.n_streams;
    threadgroup float red0[16];
    threadgroup float red1[16];
    float f0[4], f1[4];
    for (uint s = 0; s < S && s < 4u; s++) {
        f0[s] = 1.0f / (1.0f + exp(-read_logits0[s]));
        f1[s] = 1.0f / (1.0f + exp(-read_logits1[s]));
    }
    if (a.pad0 && (E & 3u) == 0u && E <= 4096u) {
        const uint E4 = E >> 2;
        device const float4 *st4 = (device const float4 *)(streams + (uint64_t)tok * S * E);
        device const float4 *w0 = (device const float4 *)weight0;
        device const float4 *w1 = (device const float4 *)weight1;
        device float4 *o0 = (device float4 *)(out0 + (uint64_t)tok * E);
        device float4 *o1 = (device float4 *)(out1 + (uint64_t)tok * E);
        float4 v0a[4], v1a[4];
        float ss0 = 0.0f, ss1 = 0.0f;
        uint idx = 0u;
        for (uint c = tid; c < E4; c += ntg, idx++) {
            float4 m0 = 0.0f, m1 = 0.0f;
            for (uint s = 0; s < S && s < 4u; s++) {
                const float4 sv = st4[(uint64_t)s * E4 + c];
                m0 = fma(float4(f0[s]), sv, m0);
                m1 = fma(float4(f1[s]), sv, m1);
            }
            v0a[idx] = m0;
            v1a[idx] = m1;
            ss0 += dot(m0, m0);
            ss1 += dot(m1, m1);
        }
        ss0 = simd_sum(ss0);
        ss1 = simd_sum(ss1);
        if (tiisg == 0) { red0[sgitg] = ss0; red1[sgitg] = ss1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0 = 0.0f, t1 = 0.0f;
        for (uint i = 0; i < ntg / 32u && i < 16u; i++) { t0 += red0[i]; t1 += red1[i]; }
        const float inv0 = rsqrt(t0 / (float)E + a.eps);
        const float inv1 = rsqrt(t1 / (float)E + a.eps);
        idx = 0u;
        for (uint c = tid; c < E4; c += ntg, idx++) {
            o0[c] = v0a[idx] * inv0 * w0[c];
            o1[c] = v1a[idx] * inv1 * w1[c];
        }
        return;
    }
    float ss0 = 0.0f, ss1 = 0.0f;
    for (uint c = tid; c < E; c += ntg) {
        float m0 = 0.0f, m1 = 0.0f;
        for (uint s = 0; s < S && s < 4u; s++) {
            const float sv = streams[((uint64_t)tok * S + s) * E + c];
            m0 += f0[s] * sv;
            m1 += f1[s] * sv;
        }
        ss0 += m0 * m0;
        ss1 += m1 * m1;
    }
    ss0 = simd_sum(ss0);
    ss1 = simd_sum(ss1);
    if (tiisg == 0) { red0[sgitg] = ss0; red1[sgitg] = ss1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t0 = 0.0f, t1 = 0.0f;
    for (uint i = 0; i < ntg / 32u && i < 16u; i++) { t0 += red0[i]; t1 += red1[i]; }
    const float inv0 = rsqrt(t0 / (float)E + a.eps);
    const float inv1 = rsqrt(t1 / (float)E + a.eps);
    for (uint c = tid; c < E; c += ntg) {
        float m0 = 0.0f, m1 = 0.0f;
        for (uint s = 0; s < S && s < 4u; s++) {
            const float sv = streams[((uint64_t)tok * S + s) * E + c];
            m0 += f0[s] * sv;
            m1 += f1[s] * sv;
        }
        out0[(uint64_t)tok * E + c] = m0 * inv0 * weight0[c];
        out1[(uint64_t)tok * E + c] = m1 * inv1 * weight1[c];
    }
}

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_wide_write(
        constant ds4_metal_args_m5_wide &a,
        device float *streams,
        device const float *update,
        device const float *write_logits,
        device const float *ret_logits,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const uint ntg = ntg3.x;
    const uint tok = tgpig.y;
    const uint c = tgpig.x * ntg + tid;
    if (tok >= a.n_tokens) return;
    const uint E = a.n_embd, S = a.n_streams;
    float wf[4], rf[4];
    for (uint s = 0; s < S && s < 4u; s++) {
        wf[s] = 2.0f / (1.0f + exp(-write_logits[s]));
        rf[s] = 1.0f - a.max_forget / (1.0f + exp(ret_logits[s]));
    }
    if (a.pad0 && (E & 3u) == 0u) {
        const uint E4 = E >> 2;
        if (c >= E4) return;
        const float4 uval = ((device const float4 *)(update + (uint64_t)tok * E))[c];
        device float4 *st4 = (device float4 *)(streams + (uint64_t)tok * S * E);
        for (uint s = 0; s < S && s < 4u; s++) {
            const uint64_t at = (uint64_t)s * E4 + c;
            st4[at] = fma(float4(rf[s]), st4[at], float4(wf[s]) * uval);
        }
        return;
    }
    if (c >= E) return;
    const float uval = update[(uint64_t)tok * E + c];
    for (uint s = 0; s < S && s < 4u; s++) {
        const uint64_t at = ((uint64_t)tok * S + s) * E + c;
        streams[at] = rf[s] * streams[at] + wf[s] * uval;
    }
}

/* layer: own: Mistral 5 fused wide stream write, read mix, and RMS norm */
kernel void kernel_m5_wide_write_mix_norm(
        constant ds4_metal_args_m5_wide &a,
        device float *streams,
        device const float *update,
        device const float *write_logits,
        device const float *ret_logits,
        device const float *read_logits,
        device const float *norm_weight,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint ntg = ntg3.x;
    const uint tok = tgpig.x;
    if (tok >= a.n_tokens) return;
    const uint E = a.n_embd, S = a.n_streams;
    threadgroup float red[16];
    float wf[4], rf[4], fac[4];
    for (uint s = 0; s < S && s < 4u; s++) {
        wf[s] = 2.0f / (1.0f + exp(-write_logits[s]));
        rf[s] = 1.0f - a.max_forget / (1.0f + exp(ret_logits[s]));
        fac[s] = 1.0f / (1.0f + exp(-read_logits[s]));
    }
    if (a.pad0 && (E & 3u) == 0u && E <= 4096u) {
        const uint E4 = E >> 2;
        device float4 *st4 = (device float4 *)(streams + (uint64_t)tok * S * E);
        device const float4 *u4 = (device const float4 *)(update + (uint64_t)tok * E);
        device const float4 *w4 = (device const float4 *)norm_weight;
        device float4 *o4 = (device float4 *)(out + (uint64_t)tok * E);
        float4 vals[4];
        float ss = 0.0f;
        uint idx = 0u;
        for (uint c = tid; c < E4; c += ntg, idx++) {
            const float4 uv = u4[c];
            float4 mv = 0.0f;
            for (uint s = 0; s < S && s < 4u; s++) {
                const uint64_t at = (uint64_t)s * E4 + c;
                const float4 sv = fma(float4(rf[s]), st4[at], float4(wf[s]) * uv);
                st4[at] = sv;
                mv = fma(float4(fac[s]), sv, mv);
            }
            vals[idx] = mv;
            ss += dot(mv, mv);
        }
        ss = simd_sum(ss);
        if (tiisg == 0) red[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < ntg / 32u && i < 16u; i++) tot += red[i];
        const float inv = rsqrt(tot / (float)E + a.eps);
        idx = 0u;
        for (uint c = tid; c < E4; c += ntg, idx++) o4[c] = vals[idx] * inv * w4[c];
        return;
    }
    float vals[16];
    float ss = 0.0f;
    uint idx = 0u;
    for (uint c = tid; c < E; c += ntg, idx++) {
        const float uv = update[(uint64_t)tok * E + c];
        float mv = 0.0f;
        for (uint s = 0; s < S && s < 4u; s++) {
            const uint64_t at = ((uint64_t)tok * S + s) * E + c;
            const float sv = rf[s] * streams[at] + wf[s] * uv;
            streams[at] = sv;
            mv += fac[s] * sv;
        }
        if (idx < 16u) vals[idx] = mv;
        ss += mv * mv;
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < ntg / 32u && i < 16u; i++) tot += red[i];
    const float inv = rsqrt(tot / (float)E + a.eps);
    idx = 0u;
    for (uint c = tid; c < E; c += ntg, idx++) {
        float mv;
        if (idx < 16u) {
            mv = vals[idx];
        } else {
            mv = 0.0f;
            for (uint s = 0; s < S && s < 4u; s++) mv += fac[s] * streams[((uint64_t)tok * S + s) * E + c];
        }
        out[(uint64_t)tok * E + c] = mv * inv * norm_weight[c];
    }
}

/* layer: own: Mistral 5 fused add and wide stream write */
kernel void kernel_m5_add_wide_write(
        constant ds4_metal_args_m5_wide &a,
        device float *streams,
        device const float *in0,
        device const float *in1,
        device const float *write_logits,
        device const float *ret_logits,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const uint ntg = ntg3.x;
    const uint tok = tgpig.y;
    const uint c = tgpig.x * ntg + tid;
    if (tok >= a.n_tokens) return;
    const uint E = a.n_embd, S = a.n_streams;
    float wf[4], rf[4];
    for (uint s = 0; s < S && s < 4u; s++) {
        wf[s] = 2.0f / (1.0f + exp(-write_logits[s]));
        rf[s] = 1.0f - a.max_forget / (1.0f + exp(ret_logits[s]));
    }
    if (a.pad0 && (E & 3u) == 0u) {
        const uint E4 = E >> 2;
        if (c >= E4) return;
        const float4 uval = ((device const float4 *)(in0 + (uint64_t)tok * E))[c] +
                            ((device const float4 *)(in1 + (uint64_t)tok * E))[c];
        device float4 *st4 = (device float4 *)(streams + (uint64_t)tok * S * E);
        for (uint s = 0; s < S && s < 4u; s++) {
            const uint64_t at = (uint64_t)s * E4 + c;
            st4[at] = fma(float4(rf[s]), st4[at], float4(wf[s]) * uval);
        }
        return;
    }
    if (c >= E) return;
    const float uval = in0[(uint64_t)tok * E + c] + in1[(uint64_t)tok * E + c];
    for (uint s = 0; s < S && s < 4u; s++) {
        const uint64_t at = ((uint64_t)tok * S + s) * E + c;
        streams[at] = rf[s] * streams[at] + wf[s] * uval;
    }
}

/* layer: own: Mistral 5 cross-layer fused (add_)wide_write + single/dual wide_mix_norm */
kernel void kernel_m5_wide_write_mix_norm_ex(
        constant ds4_metal_args_m5_wide &a,
        device float *streams,
        device const float *in0,
        device const float *in1,
        device const float *write_logits,
        device const float *ret_logits,
        device const float *read_logits0,
        device const float *norm_weight0,
        device float *out0,
        device const float *read_logits1,
        device const float *norm_weight1,
        device float *out1,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint ntg = ntg3.x;
    const uint tok = tgpig.x;
    if (tok >= a.n_tokens) return;
    const uint E = a.n_embd, S = a.n_streams;
    const bool vec4 = (a.pad0 & 1u) != 0u;
    const bool has_in1 = (a.pad0 & 2u) != 0u;
    const bool has_out1 = (a.pad0 & 4u) != 0u;
    threadgroup float red0[16];
    threadgroup float red1[16];
    float wf[4], rf[4], f0[4], f1[4];
    for (uint s = 0; s < S && s < 4u; s++) {
        wf[s] = 2.0f / (1.0f + exp(-write_logits[s]));
        rf[s] = 1.0f - a.max_forget / (1.0f + exp(ret_logits[s]));
        f0[s] = 1.0f / (1.0f + exp(-read_logits0[s]));
        f1[s] = has_out1 ? (1.0f / (1.0f + exp(-read_logits1[s]))) : 0.0f;
    }
    if (vec4 && (E & 3u) == 0u && E <= 4096u) {
        const uint E4 = E >> 2;
        device float4 *st4 = (device float4 *)(streams + (uint64_t)tok * S * E);
        device const float4 *u0 = (device const float4 *)(in0 + (uint64_t)tok * E);
        device const float4 *u1 = (device const float4 *)(in1 + (uint64_t)tok * E);
        device const float4 *w0 = (device const float4 *)norm_weight0;
        device float4 *o0 = (device float4 *)(out0 + (uint64_t)tok * E);
        if (has_out1) {
            device const float4 *w1 = (device const float4 *)norm_weight1;
            device float4 *o1 = (device float4 *)(out1 + (uint64_t)tok * E);
            float4 v0a[4], v1a[4];
            float ss0 = 0.0f, ss1 = 0.0f;
            uint idx = 0u;
            for (uint c = tid; c < E4; c += ntg, idx++) {
                const float4 uv = has_in1 ? (u0[c] + u1[c]) : u0[c];
                float4 m0 = 0.0f, m1 = 0.0f;
                for (uint s = 0; s < S && s < 4u; s++) {
                    const uint64_t at = (uint64_t)s * E4 + c;
                    const float4 sv = fma(float4(rf[s]), st4[at], float4(wf[s]) * uv);
                    st4[at] = sv;
                    m0 = fma(float4(f0[s]), sv, m0);
                    m1 = fma(float4(f1[s]), sv, m1);
                }
                v0a[idx] = m0;
                v1a[idx] = m1;
                ss0 += dot(m0, m0);
                ss1 += dot(m1, m1);
            }
            ss0 = simd_sum(ss0);
            ss1 = simd_sum(ss1);
            if (tiisg == 0) { red0[sgitg] = ss0; red1[sgitg] = ss1; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float t0 = 0.0f, t1 = 0.0f;
            for (uint i = 0; i < ntg / 32u && i < 16u; i++) { t0 += red0[i]; t1 += red1[i]; }
            const float inv0 = rsqrt(t0 / (float)E + a.eps);
            const float inv1 = rsqrt(t1 / (float)E + a.eps);
            idx = 0u;
            for (uint c = tid; c < E4; c += ntg, idx++) {
                o0[c] = v0a[idx] * inv0 * w0[c];
                o1[c] = v1a[idx] * inv1 * w1[c];
            }
            return;
        }
        float4 v0a[4];
        float ss0 = 0.0f;
        uint idx = 0u;
        for (uint c = tid; c < E4; c += ntg, idx++) {
            const float4 uv = has_in1 ? (u0[c] + u1[c]) : u0[c];
            float4 m0 = 0.0f;
            for (uint s = 0; s < S && s < 4u; s++) {
                const uint64_t at = (uint64_t)s * E4 + c;
                const float4 sv = fma(float4(rf[s]), st4[at], float4(wf[s]) * uv);
                st4[at] = sv;
                m0 = fma(float4(f0[s]), sv, m0);
            }
            v0a[idx] = m0;
            ss0 += dot(m0, m0);
        }
        ss0 = simd_sum(ss0);
        if (tiisg == 0) red0[sgitg] = ss0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0 = 0.0f;
        for (uint i = 0; i < ntg / 32u && i < 16u; i++) t0 += red0[i];
        const float inv0 = rsqrt(t0 / (float)E + a.eps);
        idx = 0u;
        for (uint c = tid; c < E4; c += ntg, idx++) o0[c] = v0a[idx] * inv0 * w0[c];
        return;
    }
    float ss0 = 0.0f, ss1 = 0.0f;
    for (uint c = tid; c < E; c += ntg) {
        const float uv = has_in1
            ? (in0[(uint64_t)tok * E + c] + in1[(uint64_t)tok * E + c])
            : in0[(uint64_t)tok * E + c];
        float m0 = 0.0f, m1 = 0.0f;
        for (uint s = 0; s < S && s < 4u; s++) {
            const uint64_t at = ((uint64_t)tok * S + s) * E + c;
            const float sv = rf[s] * streams[at] + wf[s] * uv;
            streams[at] = sv;
            m0 += f0[s] * sv;
            if (has_out1) m1 += f1[s] * sv;
        }
        ss0 += m0 * m0;
        if (has_out1) ss1 += m1 * m1;
    }
    ss0 = simd_sum(ss0);
    if (has_out1) ss1 = simd_sum(ss1);
    if (tiisg == 0) {
        red0[sgitg] = ss0;
        if (has_out1) red1[sgitg] = ss1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t0 = 0.0f, t1 = 0.0f;
    for (uint i = 0; i < ntg / 32u && i < 16u; i++) {
        t0 += red0[i];
        if (has_out1) t1 += red1[i];
    }
    const float inv0 = rsqrt(t0 / (float)E + a.eps);
    const float inv1 = has_out1 ? rsqrt(t1 / (float)E + a.eps) : 0.0f;
    for (uint c = tid; c < E; c += ntg) {
        float m0 = 0.0f, m1 = 0.0f;
        for (uint s = 0; s < S && s < 4u; s++) {
            const float sv = streams[((uint64_t)tok * S + s) * E + c];
            m0 += f0[s] * sv;
            if (has_out1) m1 += f1[s] * sv;
        }
        out0[(uint64_t)tok * E + c] = m0 * inv0 * norm_weight0[c];
        if (has_out1) out1[(uint64_t)tok * E + c] = m1 * inv1 * norm_weight1[c];
    }
}

struct ds4_metal_args_m5_relu2 {
    uint32_t n;
    float scale;
    uint32_t vec4;
    uint32_t pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_clamped_relu2(
        constant ds4_metal_args_m5_relu2 &a,
        device const float *x,
        device float *out,
        uint gid [[thread_position_in_grid]]) {
    if (a.vec4) {
        const uint n4 = a.n >> 2;
        if (gid >= n4) return;
        const float4 xv = ((device const float4 *)x)[gid];
        const float inv = 1.0f / a.scale;
        const float4 t = a.scale * tanh(xv * inv);
        const float4 r = max(t, float4(0.0f));
        ((device float4 *)out)[gid] = r * r;
        return;
    }
    if (gid >= a.n) return;
    const float t = a.scale * tanh(x[gid] / a.scale);
    const float r = t > 0.0f ? t : 0.0f;
    out[gid] = r * r;
}

struct ds4_metal_args_m5_gdp_conv {
    uint32_t n_tokens;
    uint32_t channels;
    uint32_t conv;
    uint32_t pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_gdp_conv_silu(
        constant ds4_metal_args_m5_gdp_conv &a,
        device const float *x,
        device const float *w,
        device float *state,
        device float *out,
        uint gid [[thread_position_in_grid]]) {
    const uint c = gid;
    const uint C = a.channels, K = a.conv;
    if (c >= C || K < 2u || K > 4u) return;
    const uint hist = K - 1u;
    float h0 = state[c * hist + 0u];
    float h1 = K > 2u ? state[c * hist + 1u] : 0.0f;
    float h2 = K > 3u ? state[c * hist + 2u] : 0.0f;
    float w0 = w[c * K + 0u], w1 = w[c * K + 1u], w2 = 0.0f, w3 = 0.0f;
    if (K > 2u) w2 = w[c * K + 2u];
    if (K > 3u) w3 = w[c * K + 3u];
    for (uint t = 0; t < a.n_tokens; t++) {
        const float xv = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        if (K == 2u) { acc = fma(w1, xv, w0 * h0); h0 = xv; }
        else if (K == 3u) { acc = fma(w2, xv, fma(w1, h1, w0 * h0)); h0 = h1; h1 = xv; }
        else { acc = fma(w3, xv, fma(w2, h2, fma(w1, h1, w0 * h0))); h0 = h1; h1 = h2; h2 = xv; }
        out[(uint64_t)t * C + c] = acc / (1.0f + exp(-acc));
    }
    state[c * hist + 0u] = h0;
    if (K > 2u) state[c * hist + 1u] = h1;
    if (K > 3u) state[c * hist + 2u] = h2;
}

struct ds4_metal_args_m5_gdp_conv3 {
    uint32_t n_tokens;
    uint32_t c0, c1, c2;
    uint32_t conv;
    uint32_t pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_gdp_conv3_silu(
        constant ds4_metal_args_m5_gdp_conv3 &a,
        device const float *x0, device const float *w0, device float *s0, device float *o0,
        device const float *x1, device const float *w1, device float *s1, device float *o1,
        device const float *x2, device const float *w2, device float *s2, device float *o2,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const uint gid = tgpig.x * ntg3.x + tid;
    const uint K = a.conv;
    uint c, C;
    device const float *x, *w;
    device float *state, *out;
    if (gid < a.c0) { c = gid; C = a.c0; x = x0; w = w0; state = s0; out = o0; }
    else if (gid < a.c0 + a.c1) { c = gid - a.c0; C = a.c1; x = x1; w = w1; state = s1; out = o1; }
    else { c = gid - a.c0 - a.c1; C = a.c2; x = x2; w = w2; state = s2; out = o2; }
    if (c >= C || K < 2u || K > 4u) return;
    const uint hist = K - 1u;
    const uint t_tile = a.pad0;
    const uint t0 = t_tile ? tgpig.y * t_tile : 0u;
    if (t0 >= a.n_tokens) return;
    const uint t1 = t_tile ? min(a.n_tokens, t0 + t_tile) : a.n_tokens;
    float h0, h1 = 0.0f, h2 = 0.0f;
    if (t0 == 0u) {
        h0 = state[c * hist + 0u];
        if (K > 2u) h1 = state[c * hist + 1u];
        if (K > 3u) h2 = state[c * hist + 2u];
        if (t_tile) {
            state[c * hist + 0u] = x[(uint64_t)(a.n_tokens - hist + 0u) * C + c];
            if (K > 2u) state[c * hist + 1u] = x[(uint64_t)(a.n_tokens - hist + 1u) * C + c];
            if (K > 3u) state[c * hist + 2u] = x[(uint64_t)(a.n_tokens - hist + 2u) * C + c];
        }
    } else {
        h0 = x[(uint64_t)(t0 - hist + 0u) * C + c];
        if (K > 2u) h1 = x[(uint64_t)(t0 - hist + 1u) * C + c];
        if (K > 3u) h2 = x[(uint64_t)(t0 - hist + 2u) * C + c];
    }
    float w0v = w[c * K + 0u], w1v = w[c * K + 1u], w2v = 0.0f, w3v = 0.0f;
    if (K > 2u) w2v = w[c * K + 2u];
    if (K > 3u) w3v = w[c * K + 3u];
    for (uint t = t0; t < t1; t++) {
        const float xv = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        if (K == 2u) { acc = fma(w1v, xv, w0v * h0); h0 = xv; }
        else if (K == 3u) { acc = fma(w2v, xv, fma(w1v, h1, w0v * h0)); h0 = h1; h1 = xv; }
        else { acc = fma(w3v, xv, fma(w2v, h2, fma(w1v, h1, w0v * h0))); h0 = h1; h1 = h2; h2 = xv; }
        out[(uint64_t)t * C + c] = acc / (1.0f + exp(-acc));
    }
    if (!t_tile) {
        state[c * hist + 0u] = h0;
        if (K > 2u) state[c * hist + 1u] = h1;
        if (K > 3u) state[c * hist + 2u] = h2;
    }
}

/* layer: own: Mistral 5 float4 channel-vectorized GDP conv3 + SiLU */
kernel void kernel_m5_gdp_conv3_silu_vec4(
        constant ds4_metal_args_m5_gdp_conv3 &a,
        device const float *x0, device const float *w0, device float *s0, device float *o0,
        device const float *x1, device const float *w1, device float *s1, device float *o1,
        device const float *x2, device const float *w2, device float *s2, device float *o2,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const uint gid4 = tgpig.x * ntg3.x + tid;
    const uint K = a.conv;
    const uint c0_4 = a.c0 >> 2u, c1_4 = a.c1 >> 2u, c2_4 = a.c2 >> 2u;
    uint c4, C4;
    device const float4 *x4;
    device const float *w;
    device float *state;
    device float4 *out4;
    if (gid4 < c0_4) { c4 = gid4; C4 = c0_4; x4 = (device const float4 *)x0; w = w0; state = s0; out4 = (device float4 *)o0; }
    else if (gid4 < c0_4 + c1_4) { c4 = gid4 - c0_4; C4 = c1_4; x4 = (device const float4 *)x1; w = w1; state = s1; out4 = (device float4 *)o1; }
    else { c4 = gid4 - c0_4 - c1_4; C4 = c2_4; x4 = (device const float4 *)x2; w = w2; state = s2; out4 = (device float4 *)o2; }
    if (c4 >= C4 || K < 2u || K > 4u) return;
    const uint hist = K - 1u;
    const uint t_tile = a.pad0;
    const uint t0 = t_tile ? tgpig.y * t_tile : 0u;
    if (t0 >= a.n_tokens) return;
    const uint t1 = t_tile ? min(a.n_tokens, t0 + t_tile) : a.n_tokens;
    const uint cb = c4 << 2u;
    float4 h0, h1 = 0.0f, h2 = 0.0f;
    if (t0 == 0u) {
        h0 = float4(state[(cb + 0u) * hist], state[(cb + 1u) * hist], state[(cb + 2u) * hist], state[(cb + 3u) * hist]);
        if (K > 2u) h1 = float4(state[(cb + 0u) * hist + 1u], state[(cb + 1u) * hist + 1u], state[(cb + 2u) * hist + 1u], state[(cb + 3u) * hist + 1u]);
        if (K > 3u) h2 = float4(state[(cb + 0u) * hist + 2u], state[(cb + 1u) * hist + 2u], state[(cb + 2u) * hist + 2u], state[(cb + 3u) * hist + 2u]);
        if (t_tile) {
            const float4 s_last0 = x4[(uint64_t)(a.n_tokens - hist + 0u) * C4 + c4];
            state[(cb + 0u) * hist] = s_last0.x; state[(cb + 1u) * hist] = s_last0.y;
            state[(cb + 2u) * hist] = s_last0.z; state[(cb + 3u) * hist] = s_last0.w;
            if (K > 2u) {
                const float4 s_last1 = x4[(uint64_t)(a.n_tokens - hist + 1u) * C4 + c4];
                state[(cb + 0u) * hist + 1u] = s_last1.x; state[(cb + 1u) * hist + 1u] = s_last1.y;
                state[(cb + 2u) * hist + 1u] = s_last1.z; state[(cb + 3u) * hist + 1u] = s_last1.w;
            }
            if (K > 3u) {
                const float4 s_last2 = x4[(uint64_t)(a.n_tokens - hist + 2u) * C4 + c4];
                state[(cb + 0u) * hist + 2u] = s_last2.x; state[(cb + 1u) * hist + 2u] = s_last2.y;
                state[(cb + 2u) * hist + 2u] = s_last2.z; state[(cb + 3u) * hist + 2u] = s_last2.w;
            }
        }
    } else {
        h0 = x4[(uint64_t)(t0 - hist + 0u) * C4 + c4];
        if (K > 2u) h1 = x4[(uint64_t)(t0 - hist + 1u) * C4 + c4];
        if (K > 3u) h2 = x4[(uint64_t)(t0 - hist + 2u) * C4 + c4];
    }
    const float4 w0v = float4(w[(cb + 0u) * K], w[(cb + 1u) * K], w[(cb + 2u) * K], w[(cb + 3u) * K]);
    const float4 w1v = float4(w[(cb + 0u) * K + 1u], w[(cb + 1u) * K + 1u], w[(cb + 2u) * K + 1u], w[(cb + 3u) * K + 1u]);
    const float4 w2v = K > 2u ? float4(w[(cb + 0u) * K + 2u], w[(cb + 1u) * K + 2u], w[(cb + 2u) * K + 2u], w[(cb + 3u) * K + 2u]) : float4(0.0f);
    const float4 w3v = K > 3u ? float4(w[(cb + 0u) * K + 3u], w[(cb + 1u) * K + 3u], w[(cb + 2u) * K + 3u], w[(cb + 3u) * K + 3u]) : float4(0.0f);
    for (uint t = t0; t < t1; t++) {
        const float4 xv = x4[(uint64_t)t * C4 + c4];
        float4 acc = 0.0f;
        if (K == 2u) { acc = fma(w1v, xv, w0v * h0); h0 = xv; }
        else if (K == 3u) { acc = fma(w2v, xv, fma(w1v, h1, w0v * h0)); h0 = h1; h1 = xv; }
        else { acc = fma(w3v, xv, fma(w2v, h2, fma(w1v, h1, w0v * h0))); h0 = h1; h1 = h2; h2 = xv; }
        out4[(uint64_t)t * C4 + c4] = acc / (1.0f + exp(-acc));
    }
    if (!t_tile) {
        state[(cb + 0u) * hist] = h0.x; state[(cb + 1u) * hist] = h0.y;
        state[(cb + 2u) * hist] = h0.z; state[(cb + 3u) * hist] = h0.w;
        if (K > 2u) {
            state[(cb + 0u) * hist + 1u] = h1.x; state[(cb + 1u) * hist + 1u] = h1.y;
            state[(cb + 2u) * hist + 1u] = h1.z; state[(cb + 3u) * hist + 1u] = h1.w;
        }
        if (K > 3u) {
            state[(cb + 0u) * hist + 2u] = h2.x; state[(cb + 1u) * hist + 2u] = h2.y;
            state[(cb + 2u) * hist + 2u] = h2.z; state[(cb + 3u) * hist + 2u] = h2.w;
        }
    }
}

struct ds4_metal_args_m5_gdp_conv3_snap {
    uint32_t n_tokens;
    uint32_t c0, c1, c2;
    uint32_t conv;
    uint32_t snap_tokens;
};

/* layer: own: Mistral 5 GDP conv3 state snapshot */
kernel void kernel_m5_gdp_conv3_silu_snap(
        constant ds4_metal_args_m5_gdp_conv3_snap &a,
        device const float *x0, device const float *w0, device float *s0, device float *o0,
        device const float *x1, device const float *w1, device float *s1, device float *o1,
        device const float *x2, device const float *w2, device float *s2, device float *o2,
        device float *snap,
        uint gid [[thread_position_in_grid]]) {
    const uint K = a.conv;
    uint c, C, c_base;
    device const float *x, *w;
    device float *state, *out;
    if (gid < a.c0) { c = gid; C = a.c0; c_base = 0u; x = x0; w = w0; state = s0; out = o0; }
    else if (gid < a.c0 + a.c1) { c = gid - a.c0; C = a.c1; c_base = a.c0; x = x1; w = w1; state = s1; out = o1; }
    else { c = gid - a.c0 - a.c1; C = a.c2; c_base = a.c0 + a.c1; x = x2; w = w2; state = s2; out = o2; }
    if (c >= C || K < 2u || K > 4u) return;
    const uint hist = K - 1u;
    const uint64_t snap_stride = (uint64_t)(a.c0 + a.c1 + a.c2) * hist;
    const uint64_t snap_off = (uint64_t)(c_base + c) * hist;
    float h0 = state[c * hist + 0u];
    float h1 = K > 2u ? state[c * hist + 1u] : 0.0f;
    float h2 = K > 3u ? state[c * hist + 2u] : 0.0f;
    float w0v = w[c * K + 0u], w1v = w[c * K + 1u], w2v = 0.0f, w3v = 0.0f;
    if (K > 2u) w2v = w[c * K + 2u];
    if (K > 3u) w3v = w[c * K + 3u];
    for (uint t = 0; t < a.n_tokens; t++) {
        const float xv = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        if (K == 2u) { acc = fma(w1v, xv, w0v * h0); h0 = xv; }
        else if (K == 3u) { acc = fma(w2v, xv, fma(w1v, h1, w0v * h0)); h0 = h1; h1 = xv; }
        else { acc = fma(w3v, xv, fma(w2v, h2, fma(w1v, h1, w0v * h0))); h0 = h1; h1 = h2; h2 = xv; }
        out[(uint64_t)t * C + c] = acc / (1.0f + exp(-acc));
        if (t < a.snap_tokens) {
            device float *sn = snap + (uint64_t)t * snap_stride + snap_off;
            sn[0u] = h0;
            if (K > 2u) sn[1u] = h1;
            if (K > 3u) sn[2u] = h2;
        }
    }
    state[c * hist + 0u] = h0;
    if (K > 2u) state[c * hist + 1u] = h1;
    if (K > 3u) state[c * hist + 2u] = h2;
}

struct ds4_metal_args_m5_gdp_gates {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t householder;
    uint32_t clamped;
    float lower_bound;
    float pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_gdp_gates(
        constant ds4_metal_args_m5_gdp_gates &a,
        device const float *decay_logits,
        device const float *beta_logits,
        device const float *a_log,
        device const float *dt_bias,
        device float *g_out,
        device float *beta_out,
        uint gid [[thread_position_in_grid]]) {
    const uint H = a.n_heads;
    const uint t = gid / H, h = gid % H;
    if (t >= a.n_tokens) return;
    const float x = decay_logits[(uint64_t)t * H + h] + dt_bias[h];
    const float sp = x > 20.0f ? x : (x < -20.0f ? exp(x) : log(1.0f + exp(x)));
    float g = -exp(a_log[h]) * sp;
    if (a.clamped && g < a.lower_bound) g = a.lower_bound;
    g_out[(uint64_t)t * H + h] = g;
    const uint house = a.householder;
    device const float *bl = beta_logits + (uint64_t)t * H * house + (uint64_t)h * house;
    for (uint f = 0; f < house; f++)
        beta_out[((uint64_t)t * H + h) * house + f] = 1.0f / (1.0f + exp(-bl[f]));
}

struct ds4_metal_args_m5_gdp_scan {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t house;
    uint32_t key_dim;
    uint32_t value_dim;
    uint32_t pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_gdp_scan(
        constant ds4_metal_args_m5_gdp_scan &a,
        device const float *q_conv,
        device const float *k_conv,
        device const float *v_conv,
        device const float *g_in,
        device const float *beta_in,
        device float *state,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint H = a.n_heads, D = a.key_dim, V = a.value_dim, house = a.house;
    const uint v0 = tgpig.x * 16u + (uint)sgitg * 4u;
    const uint h = tgpig.y;
    if (h >= H || v0 >= V || D != 128u || V != 64u || house != 3u) return;
    const uint d0 = (uint)tiisg * 4u;
    threadgroup float4 qk[4][32];
    threadgroup float beta_s[3];
    threadgroup float decay_s;
    device float *sbase = state + ((uint64_t)h * V + v0) * D + d0;
    float4 s0 = *(device const float4 *)(sbase + 0u * D);
    float4 s1 = *(device const float4 *)(sbase + 1u * D);
    float4 s2 = *(device const float4 *)(sbase + 2u * D);
    float4 s3 = *(device const float4 *)(sbase + 3u * D);
    for (uint t = 0u; t < a.n_tokens; t++) {
        if (sgitg < 3u) {
            device const float *kf = k_conv + (((uint64_t)t * H + h) * 3u + (uint)sgitg) * D + d0;
            const float4 kv = *(device const float4 *)kf;
            const float kn = simd_sum(dot(kv, kv));
            qk[sgitg][tiisg] = kv * rsqrt(kn + 1.0e-6f);
            if (tiisg == 0u) beta_s[sgitg] = beta_in[((uint64_t)t * H + h) * 3u + (uint)sgitg];
        } else {
            device const float *qf = q_conv + ((uint64_t)t * H + h) * D + d0;
            const float4 qv = *(device const float4 *)qf;
            const float qn = simd_sum(dot(qv, qv));
            qk[3][tiisg] = qv * (rsqrt(qn + 1.0e-6f) * 0.08838834764831845f);
            if (tiisg == 0u) decay_s = exp(g_in[(uint64_t)t * H + h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float decay = decay_s;
        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        device const float *vbase = v_conv + ((uint64_t)t * H + h) * 3u * V + v0;
#pragma unroll
        for (uint f = 0u; f < 3u; f++) {
            const float4 kf = qk[f][tiisg];
            const float bf = beta_s[f];
            const float4 vv = *(device const float4 *)(vbase + (uint64_t)f * V);
            const float p0 = simd_sum(dot(s0, kf));
            const float p1 = simd_sum(dot(s1, kf));
            const float p2 = simd_sum(dot(s2, kf));
            const float p3 = simd_sum(dot(s3, kf));
            s0 = fma(kf, (vv.x - p0) * bf, s0);
            s1 = fma(kf, (vv.y - p1) * bf, s1);
            s2 = fma(kf, (vv.z - p2) * bf, s2);
            s3 = fma(kf, (vv.w - p3) * bf, s3);
        }
        const float4 qf = qk[3][tiisg];
        const float o0 = simd_sum(dot(s0, qf));
        const float o1 = simd_sum(dot(s1, qf));
        const float o2 = simd_sum(dot(s2, qf));
        const float o3 = simd_sum(dot(s3, qf));
        if (tiisg == 0u)
            *(device float4 *)(out + ((uint64_t)t * H + h) * V + v0) = float4(o0, o1, o2, o3);
        if (t + 1u < a.n_tokens) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    *(device float4 *)(sbase + 0u * D) = s0;
    *(device float4 *)(sbase + 1u * D) = s1;
    *(device float4 *)(sbase + 2u * D) = s2;
    *(device float4 *)(sbase + 3u * D) = s3;
}

/* layer: own: Mistral 5 barrier-free 4-row GDP scan for prefill */
kernel void kernel_m5_gdp_scan_pf(
        constant ds4_metal_args_m5_gdp_scan &a,
        device const float *q_conv,
        device const float *k_conv,
        device const float *v_conv,
        device const float *g_in,
        device const float *beta_in,
        device float *state,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint H = a.n_heads, D = a.key_dim, V = a.value_dim, house = a.house;
    const uint v0 = tgpig.x * 4u;
    const uint h = tgpig.y;
    if (h >= H || v0 >= V || D != 128u || V != 64u || house != 3u) return;
    const uint d0 = (uint)tiisg * 4u;
    device float *sbase = state + ((uint64_t)h * V + v0) * D + d0;
    float4 s0 = *(device const float4 *)(sbase + 0u * D);
    float4 s1 = *(device const float4 *)(sbase + 1u * D);
    float4 s2 = *(device const float4 *)(sbase + 2u * D);
    float4 s3 = *(device const float4 *)(sbase + 3u * D);
    for (uint t = 0u; t < a.n_tokens; t++) {
        const float decay = exp(g_in[(uint64_t)t * H + h]);
        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        device const float *kbase = k_conv + ((uint64_t)t * H + h) * 3u * D + d0;
        device const float *vbase = v_conv + ((uint64_t)t * H + h) * 3u * V + v0;
        device const float *beta = beta_in + ((uint64_t)t * H + h) * 3u;
#pragma unroll
        for (uint f = 0u; f < 3u; f++) {
            const float4 kv = *(device const float4 *)(kbase + (uint64_t)f * D);
            const float4 kf = kv * rsqrt(simd_sum(dot(kv, kv)) + 1.0e-6f);
            const float bf = beta[f];
            const float4 vv = *(device const float4 *)(vbase + (uint64_t)f * V);
            const float p0 = simd_sum(dot(s0, kf));
            const float p1 = simd_sum(dot(s1, kf));
            const float p2 = simd_sum(dot(s2, kf));
            const float p3 = simd_sum(dot(s3, kf));
            s0 = fma(kf, (vv.x - p0) * bf, s0);
            s1 = fma(kf, (vv.y - p1) * bf, s1);
            s2 = fma(kf, (vv.z - p2) * bf, s2);
            s3 = fma(kf, (vv.w - p3) * bf, s3);
        }
        const float4 qv = *(device const float4 *)(q_conv + ((uint64_t)t * H + h) * D + d0);
        const float4 qf = qv * (rsqrt(simd_sum(dot(qv, qv)) + 1.0e-6f) * 0.08838834764831845f);
        const float o0 = simd_sum(dot(s0, qf));
        const float o1 = simd_sum(dot(s1, qf));
        const float o2 = simd_sum(dot(s2, qf));
        const float o3 = simd_sum(dot(s3, qf));
        if (tiisg == 0u)
            *(device float4 *)(out + ((uint64_t)t * H + h) * V + v0) = float4(o0, o1, o2, o3);
    }
    *(device float4 *)(sbase + 0u * D) = s0;
    *(device float4 *)(sbase + 1u * D) = s1;
    *(device float4 *)(sbase + 2u * D) = s2;
    *(device float4 *)(sbase + 3u * D) = s3;
}

struct ds4_metal_args_m5_gdp_scan_snap {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t house;
    uint32_t key_dim;
    uint32_t value_dim;
    uint32_t snap_tokens;
};

/* layer: own: Mistral 5 GDP scan state snapshot */
kernel void kernel_m5_gdp_scan_snap(
        constant ds4_metal_args_m5_gdp_scan_snap &a,
        device const float *q_conv,
        device const float *k_conv,
        device const float *v_conv,
        device const float *g_in,
        device const float *beta_in,
        device float *state,
        device float *out,
        device float *state_snap,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint H = a.n_heads, D = a.key_dim, V = a.value_dim, house = a.house;
    const uint v0 = tgpig.x * 16u + (uint)sgitg * 4u;
    const uint h = tgpig.y;
    if (h >= H || v0 >= V || D != 128u || V != 64u || house != 3u) return;
    const uint d0 = (uint)tiisg * 4u;
    const uint64_t s_off = ((uint64_t)h * V + v0) * D + d0;
    const uint64_t snap_stride = (uint64_t)H * V * D;
    threadgroup float4 qk[4][32];
    threadgroup float beta_s[3];
    threadgroup float decay_s;
    device float *sbase = state + s_off;
    float4 s0 = *(device const float4 *)(sbase + 0u * D);
    float4 s1 = *(device const float4 *)(sbase + 1u * D);
    float4 s2 = *(device const float4 *)(sbase + 2u * D);
    float4 s3 = *(device const float4 *)(sbase + 3u * D);
    for (uint t = 0u; t < a.n_tokens; t++) {
        if (sgitg < 3u) {
            device const float *kf = k_conv + (((uint64_t)t * H + h) * 3u + (uint)sgitg) * D + d0;
            const float4 kv = *(device const float4 *)kf;
            const float kn = simd_sum(dot(kv, kv));
            qk[sgitg][tiisg] = kv * rsqrt(kn + 1.0e-6f);
            if (tiisg == 0u) beta_s[sgitg] = beta_in[((uint64_t)t * H + h) * 3u + (uint)sgitg];
        } else {
            device const float *qf = q_conv + ((uint64_t)t * H + h) * D + d0;
            const float4 qv = *(device const float4 *)qf;
            const float qn = simd_sum(dot(qv, qv));
            qk[3][tiisg] = qv * (rsqrt(qn + 1.0e-6f) * 0.08838834764831845f);
            if (tiisg == 0u) decay_s = exp(g_in[(uint64_t)t * H + h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float decay = decay_s;
        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        device const float *vbase = v_conv + ((uint64_t)t * H + h) * 3u * V + v0;
#pragma unroll
        for (uint f = 0u; f < 3u; f++) {
            const float4 kf = qk[f][tiisg];
            const float bf = beta_s[f];
            const float4 vv = *(device const float4 *)(vbase + (uint64_t)f * V);
            const float p0 = simd_sum(dot(s0, kf));
            const float p1 = simd_sum(dot(s1, kf));
            const float p2 = simd_sum(dot(s2, kf));
            const float p3 = simd_sum(dot(s3, kf));
            s0 = fma(kf, (vv.x - p0) * bf, s0);
            s1 = fma(kf, (vv.y - p1) * bf, s1);
            s2 = fma(kf, (vv.z - p2) * bf, s2);
            s3 = fma(kf, (vv.w - p3) * bf, s3);
        }
        if (t < a.snap_tokens) {
            device float *sn = state_snap + (uint64_t)t * snap_stride + s_off;
            *(device float4 *)(sn + 0u * D) = s0;
            *(device float4 *)(sn + 1u * D) = s1;
            *(device float4 *)(sn + 2u * D) = s2;
            *(device float4 *)(sn + 3u * D) = s3;
        }
        const float4 qf = qk[3][tiisg];
        const float o0 = simd_sum(dot(s0, qf));
        const float o1 = simd_sum(dot(s1, qf));
        const float o2 = simd_sum(dot(s2, qf));
        const float o3 = simd_sum(dot(s3, qf));
        if (tiisg == 0u)
            *(device float4 *)(out + ((uint64_t)t * H + h) * V + v0) = float4(o0, o1, o2, o3);
        if (t + 1u < a.n_tokens) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    *(device float4 *)(sbase + 0u * D) = s0;
    *(device float4 *)(sbase + 1u * D) = s1;
    *(device float4 *)(sbase + 2u * D) = s2;
    *(device float4 *)(sbase + 3u * D) = s3;
}

struct ds4_metal_args_m5_gdp_decode {
    uint32_t n_heads;
    uint32_t conv;
    uint32_t clamped;
    float lower_bound;
    float eps;
    uint32_t pad0;
};

static inline float m5_conv_step_silu(
        device const float *x,
        device const float *w,
        device float *st,
        uint c,
        uint K) {
    const uint hist = K - 1u;
    const float h0 = st[c * hist + 0u];
    const float h1 = K > 2u ? st[c * hist + 1u] : 0.0f;
    const float h2 = K > 3u ? st[c * hist + 2u] : 0.0f;
    const float xv = x[c];
    float acc;
    if (K == 2u) {
        acc = fma(w[c * 2u + 1u], xv, w[c * 2u + 0u] * h0);
        st[c * hist + 0u] = xv;
    } else if (K == 3u) {
        acc = fma(w[c * 3u + 2u], xv, fma(w[c * 3u + 1u], h1, w[c * 3u + 0u] * h0));
        st[c * hist + 0u] = h1;
        st[c * hist + 1u] = xv;
    } else {
        acc = fma(w[c * 4u + 3u], xv, fma(w[c * 4u + 2u], h2, fma(w[c * 4u + 1u], h1, w[c * 4u + 0u] * h0)));
        st[c * hist + 0u] = h1;
        st[c * hist + 1u] = h2;
        st[c * hist + 2u] = xv;
    }
    return acc / (1.0f + exp(-acc));
}

/* layer: own: Mistral 5 fused single-token GDP conv3, gates, state scan, and norm-gate */
kernel void kernel_m5_gdp_decode_fused(
        constant ds4_metal_args_m5_gdp_decode &a,
        device const float *qraw,
        device const float *kraw,
        device const float *vraw,
        device const float *gate_proj,
        device const float *decay_logits,
        device const float *beta_logits,
        device const float *wq,
        device const float *wk,
        device const float *wv,
        device const float *a_log,
        device const float *dt_bias,
        device const float *o_norm_w,
        device float *conv_state,
        device float *ssm_state,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.y;
    const uint H = a.n_heads;
    const uint K = a.conv;
    if (h >= H || K < 2u || K > 4u) return;
    const uint hist = K - 1u;
    const uint qdim = H * 128u;
    const uint kdim = qdim * 3u;
    device float *cs_q = conv_state;
    device float *cs_k = conv_state + (uint64_t)qdim * hist;
    device float *cs_v = conv_state + (uint64_t)(qdim + kdim) * hist;
    threadgroup float4 qk[4][32];
    threadgroup float v_tg[3][64];
    threadgroup float o_tg[64];
    threadgroup float beta_s[3];
    threadgroup float decay_s;
    const uint d0 = (uint)lane * 4u;
    if (sg < 3u) {
        const uint f = (uint)sg;
        const uint cb = (h * 3u + f) * 128u + d0;
        const float4 kv = float4(
            m5_conv_step_silu(kraw, wk, cs_k, cb + 0u, K),
            m5_conv_step_silu(kraw, wk, cs_k, cb + 1u, K),
            m5_conv_step_silu(kraw, wk, cs_k, cb + 2u, K),
            m5_conv_step_silu(kraw, wk, cs_k, cb + 3u, K));
        const float kn = simd_sum(dot(kv, kv));
        qk[f][lane] = kv * rsqrt(kn + 1.0e-6f);
        if (lane == 0u) beta_s[f] = 1.0f / (1.0f + exp(-beta_logits[h * 3u + f]));
    } else if (sg == 3u) {
        const uint cb = h * 128u + d0;
        const float4 qv = float4(
            m5_conv_step_silu(qraw, wq, cs_q, cb + 0u, K),
            m5_conv_step_silu(qraw, wq, cs_q, cb + 1u, K),
            m5_conv_step_silu(qraw, wq, cs_q, cb + 2u, K),
            m5_conv_step_silu(qraw, wq, cs_q, cb + 3u, K));
        const float qn = simd_sum(dot(qv, qv));
        qk[3][lane] = qv * (rsqrt(qn + 1.0e-6f) * 0.08838834764831845f);
        if (lane == 0u) {
            const float gx = decay_logits[h] + dt_bias[h];
            const float sp = gx > 20.0f ? gx : (gx < -20.0f ? exp(gx) : log(1.0f + exp(gx)));
            float gv = -exp(a_log[h]) * sp;
            if (a.clamped && gv < a.lower_bound) gv = a.lower_bound;
            decay_s = exp(gv);
        }
    } else if (sg < 7u) {
        const uint f = (uint)sg - 4u;
        const uint v = (uint)lane * 2u;
        const uint cb = (h * 3u + f) * 64u + v;
        v_tg[f][v + 0u] = m5_conv_step_silu(vraw, wv, cs_v, cb + 0u, K);
        v_tg[f][v + 1u] = m5_conv_step_silu(vraw, wv, cs_v, cb + 1u, K);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint v0 = (uint)sg * 8u;
    device float *sbase = ssm_state + ((uint64_t)h * 64u + v0) * 128u + d0;
    const float decay = decay_s;
    float4 s0 = *(device const float4 *)(sbase + 0u * 128u) * decay;
    float4 s1 = *(device const float4 *)(sbase + 1u * 128u) * decay;
    float4 s2 = *(device const float4 *)(sbase + 2u * 128u) * decay;
    float4 s3 = *(device const float4 *)(sbase + 3u * 128u) * decay;
    float4 s4 = *(device const float4 *)(sbase + 4u * 128u) * decay;
    float4 s5 = *(device const float4 *)(sbase + 5u * 128u) * decay;
    float4 s6 = *(device const float4 *)(sbase + 6u * 128u) * decay;
    float4 s7 = *(device const float4 *)(sbase + 7u * 128u) * decay;
#pragma unroll
    for (uint f = 0u; f < 3u; f++) {
        const float4 kf = qk[f][lane];
        const float bf = beta_s[f];
        const float4 va = *(threadgroup const float4 *)(v_tg[f] + v0);
        const float4 vb = *(threadgroup const float4 *)(v_tg[f] + v0 + 4u);
        s0 = fma(kf, (va.x - simd_sum(dot(s0, kf))) * bf, s0);
        s1 = fma(kf, (va.y - simd_sum(dot(s1, kf))) * bf, s1);
        s2 = fma(kf, (va.z - simd_sum(dot(s2, kf))) * bf, s2);
        s3 = fma(kf, (va.w - simd_sum(dot(s3, kf))) * bf, s3);
        s4 = fma(kf, (vb.x - simd_sum(dot(s4, kf))) * bf, s4);
        s5 = fma(kf, (vb.y - simd_sum(dot(s5, kf))) * bf, s5);
        s6 = fma(kf, (vb.z - simd_sum(dot(s6, kf))) * bf, s6);
        s7 = fma(kf, (vb.w - simd_sum(dot(s7, kf))) * bf, s7);
    }
    const float4 qf = qk[3][lane];
    const float o0 = simd_sum(dot(s0, qf));
    const float o1 = simd_sum(dot(s1, qf));
    const float o2 = simd_sum(dot(s2, qf));
    const float o3 = simd_sum(dot(s3, qf));
    const float o4 = simd_sum(dot(s4, qf));
    const float o5 = simd_sum(dot(s5, qf));
    const float o6 = simd_sum(dot(s6, qf));
    const float o7 = simd_sum(dot(s7, qf));
    *(device float4 *)(sbase + 0u * 128u) = s0;
    *(device float4 *)(sbase + 1u * 128u) = s1;
    *(device float4 *)(sbase + 2u * 128u) = s2;
    *(device float4 *)(sbase + 3u * 128u) = s3;
    *(device float4 *)(sbase + 4u * 128u) = s4;
    *(device float4 *)(sbase + 5u * 128u) = s5;
    *(device float4 *)(sbase + 6u * 128u) = s6;
    *(device float4 *)(sbase + 7u * 128u) = s7;
    if (lane == 0u) {
        *(threadgroup float4 *)(o_tg + v0) = float4(o0, o1, o2, o3);
        *(threadgroup float4 *)(o_tg + v0 + 4u) = float4(o4, o5, o6, o7);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint base = h * 64u;
        const uint d_a = (uint)lane;
        const uint d_b = d_a + 32u;
        const float ga = gate_proj[base + d_a];
        const float gb = gate_proj[base + d_b];
        const float xa = o_tg[d_a] * (ga / (1.0f + exp(-ga)));
        const float xb = o_tg[d_b] * (gb / (1.0f + exp(-gb)));
        const float ss = simd_sum(fma(xb, xb, xa * xa));
        const float inv = rsqrt(fma(ss, 1.0f / 64.0f, a.eps));
        out[base + d_a] = fma(xa * inv, o_norm_w[base + d_a], 0.0f);
        out[base + d_b] = fma(xb * inv, o_norm_w[base + d_b], 0.0f);
    }
}

struct ds4_metal_args_m5_gdp_norm_gate {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t head_dim;
    float eps;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_gdp_norm_gate(
        constant ds4_metal_args_m5_gdp_norm_gate &a,
        device const float *x,
        device const float *gate,
        device const float *weight,
        device float *out,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint gid = tg.x;
    const uint D = a.head_dim, H = a.n_heads;
    const uint t = gid / H, h = gid % H;
    if (t >= a.n_tokens) return;
    const uint64_t base = ((uint64_t)t * H + h) * D;
    float vals[8];
    float ss = 0.0f;
    uint idx = 0u;
    for (uint d = tiisg; d < D; d += 32u, idx++) {
        const float gv = gate[base + d];
        const float gated = x[base + d] * (gv / (1.0f + exp(-gv)));
        if (idx < 8u) vals[idx] = gated;
        ss = fma(gated, gated, ss);
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(fma(ss, precise::divide(1.0f, (float)D), a.eps));
    idx = 0u;
    for (uint d = tiisg; d < D; d += 32u, idx++) {
        float gated;
        if (idx < 8u) {
            gated = vals[idx];
        } else {
            const float gv = gate[base + d];
            gated = x[base + d] * (gv / (1.0f + exp(-gv)));
        }
        out[base + d] = fma(gated * inv, weight[h * D + d], 0.0f);
    }
}


struct ds4_metal_args_m5_idx_scores {
    uint32_t n_tokens;
    uint32_t n_keys;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t pos0;
    float scale;
    uint32_t chunk;
    uint32_t pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_idx_scores_block(
        constant ds4_metal_args_m5_idx_scores &a,
        device const float *q,
        device const float *weights,
        device const float *keys,
        device float *scores,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint H = a.n_heads, D = a.head_dim, NK = a.n_keys;
    if (H > 4u || D > 128u) return;
    const uint t0 = tgpig.x * 8u;
    const uint j0 = tgpig.y * 32u;
    if (t0 >= a.n_tokens || j0 >= NK) return;
    const uint nj = min(32u, NK - j0);
    threadgroup float ks[128][33];
    for (uint i = tid; i < nj * D; i += 256u) {
        const uint j = i / D, d = i % D;
        ks[d][j] = keys[(uint64_t)(j0 + j) * D + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bt = tid / 32u, bk = tid % 32u;
    const uint t = t0 + bt;
    if (t >= a.n_tokens) return;
    const uint j = j0 + bk;
    if (j >= NK) return;
    float s = 0.0f;
    if (j <= a.pos0 + t) {
        for (uint h = 0; h < H; h++) {
            device const float *qh = q + ((uint64_t)t * H + h) * D;
            float dot = 0.0f;
            for (uint d = 0; d < D; d++) dot += qh[d] * ks[d][bk];
            if (dot < 0.0f) dot = 0.0f;
            s += dot * weights[(uint64_t)t * H + h];
        }
        s *= a.scale;
    } else {
        s = -3.0e38f;
    }
    scores[(uint64_t)t * NK + j] = s;
}

/* layer: own: Mistral 5 single-read 0-ULP multi-row indexer scores for T=1..8, H=4, D=128 */
kernel void kernel_m5_idx_scores_rows(
        constant ds4_metal_args_m5_idx_scores &a,
        device const float *q,
        device const float *weights,
        device const float *keys,
        device float *scores,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint T = a.n_tokens, NK = a.n_keys;
    if (T == 0u || T > 8u || a.n_heads != 4u || a.head_dim != 128u) return;
    threadgroup float q_tg[8u * 4u * 128u];
    threadgroup float w_tg[8u * 4u];
    const uint q_n = T * 512u;
    for (uint i = (uint)tid; i < q_n; i += 256u) q_tg[i] = q[i];
    if ((uint)tid < T * 4u) w_tg[tid] = weights[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgpig.x * 8u + (uint)sg;
    if (row >= NK) return;
    device const float *kr = keys + (uint64_t)row * 128u;
    const float k0 = kr[(uint)lane];
    const float k1 = kr[(uint)lane + 32u];
    const float k2 = kr[(uint)lane + 64u];
    const float k3 = kr[(uint)lane + 96u];

    for (uint t = 0u; t < T; t++) {
        if (row > a.pos0 + t) {
            if (lane == 0u) scores[(uint64_t)t * NK + row] = -INFINITY;
            continue;
        }
        float score = 0.0f;
        for (uint h = 0u; h < 4u; h++) {
            threadgroup const float *qh = q_tg + (t * 4u + h) * 128u;
            float partial = 0.0f;
            partial += qh[(uint)lane] * k0;
            partial += qh[(uint)lane + 32u] * k1;
            partial += qh[(uint)lane + 64u] * k2;
            partial += qh[(uint)lane + 96u] * k3;
            partial += simd_shuffle_down(partial, 16u);
            partial += simd_shuffle_down(partial, 8u);
            partial += simd_shuffle_down(partial, 4u);
            partial += simd_shuffle_down(partial, 2u);
            partial += simd_shuffle_down(partial, 1u);
            if (lane == 0u) {
                score += max(partial * a.scale, 0.0f) * w_tg[t * 4u + h];
            }
        }
        if (lane == 0u) scores[(uint64_t)t * NK + row] = score;
    }
}

#ifdef DS4_METAL_HAS_TENSOR
/* layer: own: Mistral 5 pack indexer Q and K to contiguous half for direct NAX matmul2d */
kernel void kernel_m5_idx_pack_half(
        constant ds4_metal_args_m5_idx_scores &a,
        device const float *q,
        device const float *keys,
        device half *q_h,
        device half *k_h,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tgpig.x * 4u + (uint)sg;
    const uint t_pad = a.chunk;
    const uint k_pad = a.pad0;
    const uint q_rows = a.n_heads * t_pad;
    const uint d4 = (uint)lane * 4u;
    if (row < q_rows) {
        const uint h = row / t_pad;
        const uint t = row - h * t_pad;
        const half4 v = t < a.n_tokens
            ? half4(*(device const float4 *)(q + ((uint64_t)t * a.n_heads + h) * 128u + d4))
            : half4(0.0h);
        *(device half4 *)(q_h + (uint64_t)row * 128u + d4) = v;
    } else {
        const uint k = row - q_rows;
        if (k < k_pad) {
            const half4 v = k < a.n_keys
                ? half4(*(device const float4 *)(keys + (uint64_t)k * 128u + d4))
                : half4(0.0h);
            *(device half4 *)(k_h + (uint64_t)k * 128u + d4) = v;
        }
    }
}

/* layer: own: Mistral 5 direct contiguous NAX matmul2d indexer scores (64x128, 0-barrier H-loop) */
kernel void kernel_m5_idx_scores_nax(
        constant ds4_metal_args_m5_idx_scores &a,
        device const half *q_h,
        device const float *weights,
        device const half *k_h,
        device float *scores,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    (void)sg; (void)lane;
    const uint H = a.n_heads, D = a.head_dim, NK = a.n_keys;
    if (H == 0u || H > 4u || D != 128u) return;
    const uint t0 = tgpig.x * 64u;
    const uint j0 = tgpig.y * 128u;
    if (t0 >= a.n_tokens || j0 >= NK) return;
    const uint nt = min(64u, a.n_tokens - t0);
    const uint nj = min(128u, NK - j0);
    if (j0 > a.pos0 + t0 + nt - 1u) {
        for (uint idx = tid; idx < nt * nj; idx += 128u) {
            const uint dt = idx / nj, dj = idx % nj;
            scores[(uint64_t)(t0 + dt) * NK + (j0 + dj)] = -3.0e38f;
        }
        return;
    }
    const uint t_pad = a.chunk;
    threadgroup float w_tg[4u * 64u];
    for (uint idx = tid; idx < H * 64u; idx += 128u) {
        const uint h = idx >> 6u, dt = idx & 63u;
        w_tg[idx] = dt < nt ? weights[(uint64_t)(t0 + dt) * H + h] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto K_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(k_h + (uint64_t)j0 * 128u), dextents<int32_t, 2>(128, 128));
    auto Q0_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(q_h + (uint64_t)t0 * 128u), dextents<int32_t, 2>(128, 64));

    constexpr auto d_mul = matmul2d_descriptor(64, 128, 128, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
    matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    auto sT = op_mul.get_destination_cooperative_tensor<decltype(Q0_ten), decltype(K_ten), float>();
    auto dT = op_mul.get_destination_cooperative_tensor<decltype(Q0_ten), decltype(K_ten), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
        if (sT.is_valid_element(i)) sT[i] = 0.0f;
    }

    for (uint h = 0u; h < H; h++) {
        auto Qh_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            (device half *)(q_h + ((uint64_t)h * t_pad + t0) * 128u), dextents<int32_t, 2>(128, 64));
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
            const uint tr = t0 + (uint)idx[1];
            const uint jc = j0 + (uint)idx[0];
            sT[i] = jc <= a.pos0 + tr ? sT[i] * a.scale : -3.0e38f;
        }
    }
    if (nt == 64u && nj == 128u) {
        auto S_ten = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            scores + (uint64_t)t0 * NK + j0, dextents<int32_t, 2>(128, 64), array<int, 2>({1, (int)NK}));
        sT.store(S_ten);
    } else {
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto idx = sT.get_multidimensional_index(i);
                const uint dt = (uint)idx[1], dj = (uint)idx[0];
                if (dt < nt && dj < nj) scores[(uint64_t)(t0 + dt) * NK + (j0 + dj)] = sT[i];
            }
        }
    }
}
#endif

struct ds4_metal_args_m5_sel {
    uint32_t n_tokens;
    uint32_t pos0;
    uint32_t topk;
    uint32_t n_keys;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_sel_counts(
        constant ds4_metal_args_m5_sel &a,
        device uint32_t *n_sel,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n_tokens) return;
    const uint avail = a.pos0 + gid + 1u;
    n_sel[gid] = avail < a.topk ? avail : a.topk;
}

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_sel_identity(
        constant ds4_metal_args_m5_sel &a,
        device int32_t *sel,
        uint gid [[thread_position_in_grid]]) {
    const uint rows = a.n_tokens * a.topk;
    if (gid >= rows) return;
    const uint t = gid / a.topk, k = gid % a.topk;
    const uint avail = a.pos0 + t + 1u;
    sel[gid] = k < avail ? (int32_t)k : -1;
}

struct ds4_metal_args_m5_router {
    uint32_t n_tokens;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t bias_logit;
    float routed_scale;
    uint32_t pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_router_topk(
        constant ds4_metal_args_m5_router &a,
        device const float *logits,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint t = tgpig.x;
    if (t >= a.n_tokens) return;
    const uint N = a.n_expert, K = a.n_used;
    if (N > 512u || K == 0u || K > N) return;
    const uint nsg = ntg3.x / 32u;
    if (a.pad0 == 1u && N == 512u && K <= 16u && ntg3.x == 128u) {
        threadgroup float cand_k[64];
        threadgroup float cand_s[64];
        threadgroup int32_t cand_i[64];
        const float4 lg4 = ((device const float4 *)(logits + (uint64_t)t * 512u))[tid];
        const float4 b4 = ((device const float4 *)bias)[tid];
        const float lg_a[4] = { lg4.x, lg4.y, lg4.z, lg4.w };
        const float b_a[4] = { b4.x, b4.y, b4.z, b4.w };
        float kv[4], sv[4];
        int32_t iv[4];
        for (uint j = 0u; j < 4u; j++) {
            const float sc = 1.0f / (1.0f + exp(-lg_a[j]));
            sv[j] = sc;
            const float key = a.bias_logit ? (lg_a[j] + b_a[j]) : (sc + b_a[j]);
            kv[j] = isnan(key) ? -INFINITY : key;
            iv[j] = (int32_t)((uint)tid * 4u + j);
        }
        for (uint k = 0u; k < K; k++) {
            float lv = kv[0];
            int32_t lidx = iv[0];
            for (uint j = 1u; j < 4u; j++) {
                if (kv[j] > lv || (kv[j] == lv && iv[j] < lidx)) { lv = kv[j]; lidx = iv[j]; }
            }
            const float top = simd_max(lv);
            const int32_t win = simd_min((lv == top && lidx != 0x7fffffff) ? lidx : 0x7fffffff);
            float my_sc = 0.0f;
            ushort win_lane = 0u;
            if (win != 0x7fffffff) {
                win_lane = (ushort)(((uint)win >> 2u) & 31u);
                if (tiisg == win_lane) {
                    const uint slot = (uint)win & 3u;
                    my_sc = sv[slot];
                    kv[slot] = -INFINITY;
                    iv[slot] = 0x7fffffff;
                }
            }
            const float chosen_sc = simd_broadcast(my_sc, win_lane);
            if (tiisg == 0u) {
                const uint dst = (uint)sgitg * K + k;
                cand_k[dst] = top;
                cand_s[dst] = chosen_sc;
                cand_i[dst] = win;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg != 0u) return;
        const uint n_cand = 4u * K;
        float ck0 = (uint)tiisg < n_cand ? cand_k[tiisg] : -INFINITY;
        float cs0 = (uint)tiisg < n_cand ? cand_s[tiisg] : 0.0f;
        int32_t ci0 = (uint)tiisg < n_cand ? cand_i[tiisg] : 0x7fffffff;
        const uint c1 = 32u + (uint)tiisg;
        float ck1 = c1 < n_cand ? cand_k[c1] : -INFINITY;
        float cs1 = c1 < n_cand ? cand_s[c1] : 0.0f;
        int32_t ci1 = c1 < n_cand ? cand_i[c1] : 0x7fffffff;
        float my_w = 0.0f;
        int32_t my_e = 0;
        for (uint k = 0u; k < K; k++) {
            float lv = ck0;
            int32_t lidx = ci0;
            if (ck1 > lv || (ck1 == lv && ci1 < lidx)) { lv = ck1; lidx = ci1; }
            const float top = simd_max(lv);
            const int32_t win = simd_min((lv == top && lidx != 0x7fffffff) ? lidx : 0x7fffffff);
            if ((uint)win >= N) {
                if ((uint)tiisg >= k && (uint)tiisg < K) { my_e = 0; my_w = 0.0f; }
                break;
            }
            float my_sc = 0.0f;
            ushort win_lane = 0u;
            if (ci0 == win) { my_sc = cs0; ck0 = -INFINITY; ci0 = 0x7fffffff; win_lane = tiisg; }
            else if (ci1 == win) { my_sc = cs1; ck1 = -INFINITY; ci1 = 0x7fffffff; win_lane = tiisg; }
            const uint wl = simd_max((uint)win_lane);
            const float chosen_sc = simd_broadcast(my_sc, (ushort)wl);
            if ((uint)tiisg == k) { my_e = win; my_w = chosen_sc; }
        }
        const float sum = simd_sum((uint)tiisg < K ? my_w : 0.0f);
        if ((uint)tiisg < K) {
            selected[(uint64_t)t * K + tiisg] = my_e;
            weights[(uint64_t)t * K + tiisg] = sum > 0.0f ? my_w * (a.routed_scale / sum) : my_w;
        }
        return;
    }
    if (nsg > 1u && K <= 32u && nsg * K <= 256u) {
        threadgroup float cand_k[256];
        threadgroup float cand_s[256];
        threadgroup int32_t cand_i[256];
        float kv[2] = { -INFINITY, -INFINITY };
        float sv[2] = { 0.0f, 0.0f };
        int32_t iv[2] = { 0x7fffffff, 0x7fffffff };
        device const float *lg_row = logits + (uint64_t)t * N;
        for (uint i = 0u; i < 2u; i++) {
            const uint e = (uint)tid + i * ntg3.x;
            if (e < N) {
                const float lg = lg_row[e];
                const float sc = 1.0f / (1.0f + exp(-lg));
                sv[i] = sc;
                kv[i] = a.bias_logit ? (lg + bias[e]) : (sc + bias[e]);
                iv[i] = (int32_t)e;
            }
        }
        for (uint k = 0u; k < K; k++) {
            float lv = kv[0];
            int32_t lidx = iv[0];
            if (kv[1] > lv || (kv[1] == lv && iv[1] < lidx)) { lv = kv[1]; lidx = iv[1]; }
            for (ushort off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_xor(lv, off);
                const int32_t oi = simd_shuffle_xor(lidx, off);
                if (ov > lv || (ov == lv && oi < lidx)) { lv = ov; lidx = oi; }
            }
            float my_sc = 0.0f;
            ushort win_lane = 0u;
            if (iv[0] == lidx && lidx != 0x7fffffff) { my_sc = sv[0]; kv[0] = -INFINITY; iv[0] = 0x7fffffff; win_lane = tiisg; }
            else if (iv[1] == lidx && lidx != 0x7fffffff) { my_sc = sv[1]; kv[1] = -INFINITY; iv[1] = 0x7fffffff; win_lane = tiisg; }
            const uint wl = simd_max((uint)win_lane);
            const float chosen_sc = simd_broadcast(my_sc, (ushort)wl);
            if (tiisg == 0u) {
                const uint dst = (uint)sgitg * K + k;
                cand_k[dst] = lv;
                cand_s[dst] = chosen_sc;
                cand_i[dst] = lidx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg != 0u) return;
        const uint n_cand = nsg * K;
        const uint c_slots = (n_cand + 31u) >> 5u;
        float ck[8], cs[8];
        int32_t ci[8];
        for (uint i = 0u; i < c_slots; i++) {
            const uint c = (i << 5u) + (uint)tiisg;
            if (c < n_cand) { ck[i] = cand_k[c]; cs[i] = cand_s[c]; ci[i] = cand_i[c]; }
            else { ck[i] = -INFINITY; cs[i] = 0.0f; ci[i] = 0x7fffffff; }
        }
        float my_w = 0.0f;
        int32_t my_e = 0;
        for (uint k = 0u; k < K; k++) {
            float lv = -INFINITY;
            int32_t lidx = 0x7fffffff;
            uint lpos = 0xffffffffu;
            for (uint i = 0u; i < c_slots; i++) {
                if (ck[i] > lv || (ck[i] == lv && ci[i] < lidx)) {
                    lv = ck[i]; lidx = ci[i]; lpos = (i << 5u) + (uint)tiisg;
                }
            }
            for (ushort off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_xor(lv, off);
                const int32_t oi = simd_shuffle_xor(lidx, off);
                const uint op = simd_shuffle_xor(lpos, off);
                if (ov > lv || (ov == lv && oi < lidx)) { lv = ov; lidx = oi; lpos = op; }
            }
            if ((uint)lidx >= N) {
                if ((uint)tiisg >= k && (uint)tiisg < K) { my_e = 0; my_w = 0.0f; }
                break;
            }
            const uint lane = lpos & 31u;
            const uint slot = lpos >> 5u;
            float my_sc = 0.0f;
            if ((uint)tiisg == lane) { my_sc = cs[slot]; ck[slot] = -INFINITY; ci[slot] = 0x7fffffff; }
            const float chosen_sc = simd_broadcast(my_sc, (ushort)lane);
            if ((uint)tiisg == k) { my_e = lidx; my_w = chosen_sc; }
        }
        const float sum = simd_sum((uint)tiisg < K ? my_w : 0.0f);
        if ((uint)tiisg < K) {
            selected[(uint64_t)t * K + tiisg] = my_e;
            weights[(uint64_t)t * K + tiisg] = sum > 0.0f ? my_w * (a.routed_scale / sum) : my_w;
        }
        return;
    }
    if (sgitg != 0u) return;
    float kv[16];
    float sv[16];
    const uint n_slots = (N + 31u) >> 5u;
    for (uint i = 0u; i < n_slots; i++) {
        const uint e = (i << 5u) + (uint)tiisg;
        if (e < N) {
            const float lg = logits[(uint64_t)t * N + e];
            const float sc = 1.0f / (1.0f + exp(-lg));
            sv[i] = sc;
            kv[i] = a.bias_logit ? (lg + bias[e]) : (sc + bias[e]);
        } else {
            sv[i] = 0.0f;
            kv[i] = -INFINITY;
        }
    }
    float sum = 0.0f;
    for (uint k = 0u; k < K; k++) {
        float lv = -INFINITY;
        int32_t lidx = 0x7fffffff;
        for (uint i = 0u; i < n_slots; i++) {
            const int32_t e = (int32_t)((i << 5u) + (uint)tiisg);
            if (kv[i] > lv || (kv[i] == lv && e < lidx)) { lv = kv[i]; lidx = e; }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(lv, off);
            const int32_t oi = simd_shuffle_xor(lidx, off);
            if (ov > lv || (ov == lv && oi < lidx)) { lv = ov; lidx = oi; }
        }
        if ((uint)lidx >= N) {
            if (tiisg == 0u) {
                for (uint r = k; r < K; r++) {
                    selected[(uint64_t)t * K + r] = 0;
                    weights[(uint64_t)t * K + r] = 0.0f;
                }
            }
            break;
        }
        const uint lane = (uint)lidx & 31u;
        const uint slot = (uint)lidx >> 5u;
        float my_sc = 0.0f;
        if ((uint)tiisg == lane) {
            my_sc = sv[slot];
            kv[slot] = -INFINITY;
        }
        const float chosen_sc = simd_broadcast(my_sc, (ushort)lane);
        if (tiisg == 0u) {
            selected[(uint64_t)t * K + k] = lidx;
            weights[(uint64_t)t * K + k] = chosen_sc;
            sum += chosen_sc;
        }
    }
    if (tiisg == 0u && sum > 0.0f) {
        const float scale = a.routed_scale / sum;
        for (uint k = 0u; k < K; k++) weights[(uint64_t)t * K + k] *= scale;
    }
}

struct ds4_metal_args_m5_weighted_sum {
    uint32_t n_tokens;
    uint32_t n_used;
    uint32_t width;
    uint32_t pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_weighted_sum(
        constant ds4_metal_args_m5_weighted_sum &a,
        device const float *parts,
        device const float *weights,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    if (a.pad0) {
        const uint row = tgpig.y;
        const uint w4 = a.width >> 2;
        const uint c = tgpig.x * ntg3.x + tid;
        if (row >= a.n_tokens) return;
        threadgroup float sw[32];
        const bool use_tg = a.n_used <= 32u;
        if (use_tg && tid < a.n_used) sw[tid] = weights[(uint64_t)row * a.n_used + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c >= w4) return;
        device const float4 *p4 = (device const float4 *)parts + (uint64_t)row * a.n_used * w4 + c;
        float4 acc = 0.0f;
        for (uint k = 0; k < a.n_used; k++) {
            const float w = use_tg ? sw[k] : weights[(uint64_t)row * a.n_used + k];
            acc = fma(float4(w), p4[(uint64_t)k * w4], acc);
        }
        ((device float4 *)out)[(uint64_t)row * w4 + c] = acc;
        return;
    }
    const uint gid = tgpig.x * ntg3.x + tid;
    const uint row = gid / a.width, c = gid % a.width;
    if (row >= a.n_tokens) return;
    float acc = 0.0f;
    for (uint k = 0; k < a.n_used; k++)
        acc += weights[(uint64_t)row * a.n_used + k] *
               parts[((uint64_t)row * a.n_used + k) * a.width + c];
    out[(uint64_t)row * a.width + c] = acc;
}

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_weighted_sum_masked(
        constant ds4_metal_args_m5_weighted_sum &a,
        device const float *parts,
        device const float *weights,
        device const int *selected,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    if (a.pad0) {
        const uint row = tgpig.y;
        const uint w4 = a.width >> 2;
        const uint c = tgpig.x * ntg3.x + tid;
        if (row >= a.n_tokens) return;
        threadgroup float sw[32];
        threadgroup int ss[32];
        const bool use_tg = a.n_used <= 32u;
        if (use_tg && tid < a.n_used) {
            sw[tid] = weights[(uint64_t)row * a.n_used + tid];
            ss[tid] = selected[(uint64_t)row * a.n_used + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c >= w4) return;
        device const float4 *p4 = (device const float4 *)parts + (uint64_t)row * a.n_used * w4 + c;
        float4 acc = 0.0f;
        for (uint k = 0; k < a.n_used; k++) {
            const int ex = use_tg ? ss[k] : selected[(uint64_t)row * a.n_used + k];
            if (ex < 0) continue;
            const float w = use_tg ? sw[k] : weights[(uint64_t)row * a.n_used + k];
            acc = fma(float4(w), p4[(uint64_t)k * w4], acc);
        }
        ((device float4 *)out)[(uint64_t)row * w4 + c] = acc;
        return;
    }
    const uint gid = tgpig.x * ntg3.x + tid;
    const uint row = gid / a.width, c = gid % a.width;
    if (row >= a.n_tokens) return;
    float acc = 0.0f;
    for (uint k = 0; k < a.n_used; k++) {
        if (selected[(uint64_t)row * a.n_used + k] < 0) continue;
        acc += weights[(uint64_t)row * a.n_used + k] *
               parts[((uint64_t)row * a.n_used + k) * a.width + c];
    }
    out[(uint64_t)row * a.width + c] = acc;
}

#define M5_MOE_EXACT_SCALE 1099511627776.0f
static inline long m5_moe_exact_term(float c) {
    return (long)rint(clamp(c, -4194304.0f, 4194304.0f) * M5_MOE_EXACT_SCALE);
}

/* layer: own: Mistral 5 associative int64 fixed-point routed expert combine */
kernel void kernel_m5_weighted_sum_masked_i64(
        constant ds4_metal_args_m5_weighted_sum &a,
        device const float *parts,
        device const float *weights,
        device const int *selected,
        device long *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const uint gid = tgpig.x * ntg3.x + tid;
    const uint total = a.n_tokens * a.width;
    if (gid >= total) return;
    const uint row = gid / a.width, c = gid % a.width;
    long acc = 0;
    for (uint k = 0; k < a.n_used; k++) {
        if (selected[(uint64_t)row * a.n_used + k] < 0) continue;
        const float term = weights[(uint64_t)row * a.n_used + k] *
                           parts[((uint64_t)row * a.n_used + k) * a.width + c];
        acc += m5_moe_exact_term(term);
    }
    out[gid] = acc;
}

/* layer: own: Mistral 5 float32 to associative int64 fixed-point conversion */
kernel void kernel_m5_f32_to_exact_i64(
        constant uint32_t &n,
        device const float *in_f32,
        device long *out_i64,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const uint gid = tgpig.x * ntg3.x + tid;
    if (gid >= n) return;
    out_i64[gid] = m5_moe_exact_term(in_f32[gid]);
}

struct ds4_metal_args_m5_weighted_sum_norm {
    uint32_t n_tokens;
    uint32_t n_used;
    uint32_t width;
    float eps;
    uint32_t vec4;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

/* layer: own: Mistral 5 fused expert weighted sum and RMS norm */
kernel void kernel_m5_weighted_sum_rms_norm(
        constant ds4_metal_args_m5_weighted_sum_norm &a,
        device const float *parts,
        device const float *weights,
        device const float *norm_weight,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint row = tgpig.x;
    if (row >= a.n_tokens) return;
    const uint ntg = ntg3.x;
    const uint W = a.width;
    threadgroup float sw[32];
    threadgroup float red[16];
    const bool use_tg = a.n_used <= 32u;
    if (use_tg && tid < a.n_used) sw[tid] = weights[(uint64_t)row * a.n_used + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.vec4) {
        const uint w4 = W >> 2;
        device const float4 *p4 = (device const float4 *)parts + (uint64_t)row * a.n_used * w4;
        device const float4 *nw4 = (device const float4 *)norm_weight;
        device float4 *o4 = (device float4 *)out + (uint64_t)row * w4;
        float4 vals[4];
        float ss = 0.0f;
        uint idx = 0u;
        for (uint c = tid; c < w4; c += ntg, idx++) {
            float4 acc = 0.0f;
            for (uint k = 0u; k < a.n_used; k++) {
                const float w = use_tg ? sw[k] : weights[(uint64_t)row * a.n_used + k];
                acc = fma(float4(w), p4[(uint64_t)k * w4 + c], acc);
            }
            vals[idx] = acc;
            ss += dot(acc, acc);
        }
        ss = simd_sum(ss);
        if (tiisg == 0u) red[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0u; i < ntg / 32u && i < 16u; i++) tot += red[i];
        const float inv = rsqrt(tot / (float)W + a.eps);
        idx = 0u;
        for (uint c = tid; c < w4; c += ntg, idx++) o4[c] = vals[idx] * inv * nw4[c];
        return;
    }
    device const float *pr = parts + (uint64_t)row * a.n_used * W;
    device float *orow = out + (uint64_t)row * W;
    float ss = 0.0f;
    for (uint c = tid; c < W; c += ntg) {
        float acc = 0.0f;
        for (uint k = 0u; k < a.n_used; k++) {
            const float w = use_tg ? sw[k] : weights[(uint64_t)row * a.n_used + k];
            acc = fma(w, pr[(uint64_t)k * W + c], acc);
        }
        orow[c] = acc;
        ss += acc * acc;
    }
    ss = simd_sum(ss);
    if (tiisg == 0u) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0u; i < ntg / 32u && i < 16u; i++) tot += red[i];
    const float inv = rsqrt(tot / (float)W + a.eps);
    for (uint c = tid; c < W; c += ntg) orow[c] = orow[c] * inv * norm_weight[c];
}

struct ds4_metal_args_m5_layernorm {
    uint32_t n_tokens;
    uint32_t width;
    float eps;
    uint32_t pad0;
};

/* layer: own: Mistral 5 wide residual, GDP, sparse MQA and latent MoE math */
kernel void kernel_m5_layernorm(
        constant ds4_metal_args_m5_layernorm &a,
        device const float *x,
        device const float *weight,
        device const float *bias,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint ntg = ntg3.x;
    const uint t = tgpig.x;
    if (t >= a.n_tokens) return;
    const uint W = a.width;
    threadgroup float red[16];
    threadgroup float red2[16];
    if (a.pad0 && (W & 3u) == 0u && W <= 4096u) {
        const uint W4 = W >> 2;
        device const float4 *x4 = (device const float4 *)(x + (uint64_t)t * W);
        device const float4 *w4 = (device const float4 *)weight;
        device const float4 *b4 = (device const float4 *)bias;
        device float4 *o4 = (device float4 *)(out + (uint64_t)t * W);
        float4 vx[4];
        float s = 0.0f;
        uint idx = 0u;
        for (uint c = tid; c < W4; c += ntg, idx++) {
            const float4 v = x4[c];
            vx[idx] = v;
            s += (v.x + v.y) + (v.z + v.w);
        }
        s = simd_sum(s);
        if (tiisg == 0) red[sgitg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < ntg / 32u && i < 16u; i++) tot += red[i];
        const float mean = tot / (float)W;
        float ss = 0.0f;
        for (uint k = 0; k < idx; k++) {
            const float4 d = vx[k] - mean;
            ss += dot(d, d);
        }
        ss = simd_sum(ss);
        if (tiisg == 0) red2[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tots = 0.0f;
        for (uint i = 0; i < ntg / 32u && i < 16u; i++) tots += red2[i];
        const float inv = rsqrt(tots / (float)W + a.eps);
        idx = 0u;
        for (uint c = tid; c < W4; c += ntg, idx++) {
            o4[c] = fma((vx[idx] - mean) * inv, w4[c], b4[c]);
        }
        return;
    }
    float s = 0.0f;
    for (uint c = tid; c < W; c += ntg) s += x[(uint64_t)t * W + c];
    s = simd_sum(s);
    if (tiisg == 0) red[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < ntg / 32u && i < 16u; i++) tot += red[i];
    const float mean = tot / (float)W;
    float ss = 0.0f;
    for (uint c = tid; c < W; c += ntg) {
        const float d = x[(uint64_t)t * W + c] - mean;
        ss += d * d;
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red2[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tots = 0.0f;
    for (uint i = 0; i < ntg / 32u && i < 16u; i++) tots += red2[i];
    const float inv = rsqrt(tots / (float)W + a.eps);
    for (uint c = tid; c < W; c += ntg) {
        const uint64_t at = (uint64_t)t * W + c;
        out[at] = (x[at] - mean) * inv * weight[c] + bias[c];
    }
}


struct ds4_metal_args_m5_moe_io {
    uint32_t n_rows;
    uint32_t dim;
    uint32_t pad0;
    uint32_t pad1;
};

/* layer: own: Mistral 5 grouped MoE row gather/scatter */
kernel void kernel_m5_moe_gather(
        constant ds4_metal_args_m5_moe_io &a,
        device const float *x,
        device const int32_t *idx,
        device float *out,
        uint gid [[thread_position_in_grid]]) {
    const uint c = gid % a.dim, r = gid / a.dim;
    if (r >= a.n_rows) return;
    out[(uint64_t)r * a.dim + c] = x[(uint64_t)idx[r] * a.dim + c];
}

/* layer: own: Mistral 5 grouped MoE row gather/scatter */
kernel void kernel_m5_moe_scatter(
        constant ds4_metal_args_m5_moe_io &a,
        device float *dst,
        device const float *src,
        device const int32_t *idx,
        uint gid [[thread_position_in_grid]]) {
    const uint c = gid % a.dim, r = gid / a.dim;
    if (r >= a.n_rows) return;
    dst[(uint64_t)idx[r] * a.dim + c] = src[(uint64_t)r * a.dim + c];
}

/* layer: own: Mistral 5 MTP embed-hidden concat */
kernel void kernel_m5_concat2(
        constant ds4_metal_args_m5_moe_io &a,
        device const float *x0,
        device const float *x1,
        device float *out,
        uint gid [[thread_position_in_grid]]) {
    const uint dim2 = a.dim * 2u;
    const uint r = gid / dim2, c = gid % dim2;
    if (r >= a.n_rows) return;
    out[(uint64_t)r * dim2 + c] = c < a.dim ? x0[(uint64_t)r * a.dim + c] : x1[(uint64_t)r * a.dim + (c - a.dim)];
}

struct ds4_metal_args_m5_gate_latent {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t n_f32_out;
    uint32_t n_q8_out;
    uint32_t f32_tgs;
    uint32_t pad0;
};

/* layer: own: Mistral 5 joined F32 router gate + Q8_0 latent down matvec for T=1..8 (1 row/SG, unrolled T, 0-ULP) */
template <uint T_FIXED>
kernel void kernel_m5_moe_gate_latent_mv_t(
        constant ds4_metal_args_m5_gate_latent &a,
        device const float *x,
        device const float *w_f32,
        device const char *w_q8,
        device float *out_f32,
        device float *out_q8,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint E = a.in_dim;
    if ((E & 127u) != 0u) return;
    if (tgpig.x < a.f32_tgs) {
        const uint r0 = tgpig.x * 4u + (uint)sg;
        if (r0 >= a.n_f32_out) return;
        device const float *wr0 = w_f32 + (uint64_t)r0 * E;
        float acc[T_FIXED];
        #pragma unroll
        for (uint t = 0u; t < T_FIXED; t++) acc[t] = 0.0f;
        for (uint k = (uint)lane * 4u; k < E; k += 128u) {
            const float4 w0 = *(device const float4 *)(wr0 + k);
            #pragma unroll
            for (uint t = 0u; t < T_FIXED; t++) {
                const float4 xv = *(device const float4 *)(x + (uint64_t)t * E + k);
                float s = acc[t];
                s = precise::fma(w0.w, xv.w, s);
                s = precise::fma(w0.z, xv.z, s);
                s = precise::fma(w0.y, xv.y, s);
                s = precise::fma(w0.x, xv.x, s);
                acc[t] = s;
            }
        }
        #pragma unroll
        for (uint t = 0u; t < T_FIXED; t++) {
            const float s0 = simd_sum(acc[t]);
            if (lane == 0u) out_f32[(uint64_t)t * a.n_f32_out + r0] = s0;
        }
        return;
    }
    const uint qr0 = (tgpig.x - a.f32_tgs) * 4u + (uint)sg;
    if (qr0 >= a.n_q8_out) return;
    const uint nb = E / 32u;
    const uint64_t row_bytes = (uint64_t)nb * sizeof(block_q8_0);
    device const block_q8_0 *b0 = (device const block_q8_0 *)(w_q8 + (uint64_t)qr0 * row_bytes);
    const short ix = (short)(lane / 4u);
    const short il = (short)(lane % 4u);
    float acc[T_FIXED];
    #pragma unroll
    for (uint t = 0u; t < T_FIXED; t++) acc[t] = 0.0f;
    for (uint ib = (uint)ix; ib < nb; ib += 8u) {
        device const int8_t *qs0 = b0[ib].qs + il * 8;
        const char4 q0a = char4(*(device const packed_char4 *)qs0);
        const char4 q0b = char4(*(device const packed_char4 *)(qs0 + 4));
        const float d0 = (float)b0[ib].d;
        const uint x_off = ib * 32u + (uint)il * 8u;
        #pragma unroll
        for (uint t = 0u; t < T_FIXED; t++) {
            device const float *yb = x + (uint64_t)t * E + x_off;
            const float4 y0 = *(device const float4 *)yb;
            const float4 y1 = *(device const float4 *)(yb + 4u);
            float s0 = (float)q0a.x * y0.x;
            s0 = precise::fma((float)q0a.y, y0.y, s0);
            s0 = precise::fma((float)q0a.z, y0.z, s0);
            s0 = precise::fma((float)q0a.w, y0.w, s0);
            s0 = precise::fma((float)q0b.x, y1.x, s0);
            s0 = precise::fma((float)q0b.y, y1.y, s0);
            s0 = precise::fma((float)q0b.z, y1.z, s0);
            s0 = precise::fma((float)q0b.w, y1.w, s0);
            acc[t] = precise::fma(s0, d0, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < T_FIXED; t++) {
        const float s0 = simd_sum(acc[t]);
        if (lane == 0u) out_q8[(uint64_t)t * a.n_q8_out + qr0] = s0;
    }
}

#define M5_GATE_LATENT_MV_INSTANCE(T_) \
template [[host_name("kernel_m5_moe_gate_latent_mv_t" #T_)]] \
kernel void kernel_m5_moe_gate_latent_mv_t<T_>( \
        constant ds4_metal_args_m5_gate_latent &, device const float *, device const float *, \
        device const char *, device float *, device float *, uint3, ushort, ushort);
M5_GATE_LATENT_MV_INSTANCE(1) M5_GATE_LATENT_MV_INSTANCE(2) M5_GATE_LATENT_MV_INSTANCE(3) M5_GATE_LATENT_MV_INSTANCE(4)
M5_GATE_LATENT_MV_INSTANCE(5) M5_GATE_LATENT_MV_INSTANCE(6) M5_GATE_LATENT_MV_INSTANCE(7) M5_GATE_LATENT_MV_INSTANCE(8)

struct ds4_m5_args_mv_join6 {
    uint32_t end[6];
    uint32_t pad[2];
};

/* layer: own: Mistral 5 6-way GDP and 5-way MQA joined Q8_0 decode matvec */
kernel void kernel_m5_join6_q8_mv(
        constant ds4_m5_args_mv_join6 &join,
        constant ds4_metal_args_mul_mv &a0, constant ds4_metal_args_mul_mv &a1,
        constant ds4_metal_args_mul_mv &a2, constant ds4_metal_args_mul_mv &a3,
        constant ds4_metal_args_mul_mv &a4, constant ds4_metal_args_mul_mv &a5,
        device const char *x,
        device const char *w0, device const char *w1, device const char *w2,
        device const char *w3, device const char *w4, device const char *w5,
        device char *o0, device char *o1, device char *o2,
        device char *o3, device char *o4, device char *o5,
        threadgroup char *shared [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint at = group.x;
    const uint which = (at >= join.end[0] ? 1u : 0u) + (at >= join.end[1] ? 1u : 0u) +
                       (at >= join.end[2] ? 1u : 0u) + (at >= join.end[3] ? 1u : 0u) +
                       (at >= join.end[4] ? 1u : 0u);
    ds4_metal_args_mul_mv args = a0;
    device const char *w = w0;
    device char *o = o0;
    if (which == 1u) { args = a1; w = w1; o = o1; }
    else if (which == 2u) { args = a2; w = w2; o = o2; }
    else if (which == 3u) { args = a3; w = w3; o = o3; }
    else if (which == 4u) { args = a4; w = w4; o = o4; }
    else if (which == 5u) { args = a5; w = w5; o = o5; }
    const uint3 own = uint3(which ? at - join.end[which - 1u] : at, 0u, 0u);
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, ds4_metal_args_mul_mv>(args, w, x, o, shared, own, lane, sg);
}

/* layer: own: Mistral 5 6-way GDP and 5-way MQA joined Q8_0 multi-row verify matvec */
template <short T_>
kernel void kernel_m5_join6_q8_mv_rows(
        constant ds4_m5_args_mv_join6 &join,
        constant ds4_metal_args_mul_mv &a0, constant ds4_metal_args_mul_mv &a1,
        constant ds4_metal_args_mul_mv &a2, constant ds4_metal_args_mul_mv &a3,
        constant ds4_metal_args_mul_mv &a4, constant ds4_metal_args_mul_mv &a5,
        device const char *x,
        device const char *w0, device const char *w1, device const char *w2,
        device const char *w3, device const char *w4, device const char *w5,
        device char *o0, device char *o1, device char *o2,
        device char *o3, device char *o4, device char *o5,
        threadgroup char *shared [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint at = group.x;
    const uint which = (at >= join.end[0] ? 1u : 0u) + (at >= join.end[1] ? 1u : 0u) +
                       (at >= join.end[2] ? 1u : 0u) + (at >= join.end[3] ? 1u : 0u) +
                       (at >= join.end[4] ? 1u : 0u);
    ds4_metal_args_mul_mv args = a0;
    device const char *w = w0;
    device char *o = o0;
    if (which == 1u) { args = a1; w = w1; o = o1; }
    else if (which == 2u) { args = a2; w = w2; o = o2; }
    else if (which == 3u) { args = a3; w = w3; o = o3; }
    else if (which == 4u) { args = a4; w = w4; o = o4; }
    else if (which == 5u) { args = a5; w = w5; o = o5; }
    const uint3 own = uint3(which ? at - join.end[which - 1u] : at, 0u, 0u);
    kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T_, false, ds4_metal_args_mul_mv>(
        args, (uint)args.ne0, w, x, o, shared, own, lane, sg);
}

#define M5_JOIN6_Q8_ROWS_INSTANCE(T_) \
template [[host_name("kernel_m5_join6_q8_mv_tok" #T_)]] \
kernel void kernel_m5_join6_q8_mv_rows<T_>( \
        constant ds4_m5_args_mv_join6 &, \
        constant ds4_metal_args_mul_mv &, constant ds4_metal_args_mul_mv &, \
        constant ds4_metal_args_mul_mv &, constant ds4_metal_args_mul_mv &, \
        constant ds4_metal_args_mul_mv &, constant ds4_metal_args_mul_mv &, \
        device const char *, \
        device const char *, device const char *, device const char *, \
        device const char *, device const char *, device const char *, \
        device char *, device char *, device char *, \
        device char *, device char *, device char *, \
        threadgroup char *, uint3, ushort, ushort);
M5_JOIN6_Q8_ROWS_INSTANCE(2) M5_JOIN6_Q8_ROWS_INSTANCE(3) M5_JOIN6_Q8_ROWS_INSTANCE(4) M5_JOIN6_Q8_ROWS_INSTANCE(5)
M5_JOIN6_Q8_ROWS_INSTANCE(6) M5_JOIN6_Q8_ROWS_INSTANCE(7) M5_JOIN6_Q8_ROWS_INSTANCE(8)

struct ds4_m5_args_q8_relu2 {
    float scale;
    uint32_t vec4;
    uint32_t pad0;
    uint32_t pad1;
};

static inline void m5_apply_clamped_relu2_rows(
        device float *dst_f32,
        int r0,
        int ne01,
        uint dst_stride,
        short n_tok,
        float scale,
        bool vec4) {
    const float inv = 1.0f / scale;
    for (short t = 0; t < n_tok; t++) {
        device float *row_out = dst_f32 + (uint64_t)t * dst_stride;
        #pragma unroll
        for (short row = 0; row < N_R0_Q8_0; row++) {
            const int rr = r0 + (int)row;
            if (rr < ne01) {
                const float xv = row_out[rr];
                const float tv = scale * tanh(vec4 ? (xv * inv) : (xv / scale));
                const float rv = tv > 0.0f ? tv : 0.0f;
                row_out[rr] = rv * rv;
            }
        }
    }
}

/* layer: own: Mistral 5 Q8_0 shared/dense W1 decode matvec with fused clamped_relu2 epilogue */
kernel void kernel_m5_q8_0_relu2_mv(
        constant ds4_metal_args_mul_mv &args,
        constant ds4_m5_args_q8_relu2 &ra,
        device const char *src0,
        device const char *src1,
        device char *dst,
        threadgroup char *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(
        args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    if (sgitg == 0u && tiisg == 0u) {
        m5_apply_clamped_relu2_rows((device float *)dst, (int)(tgpig.x * N_R0_Q8_0),
                                    args.ne01, (uint)args.ne0, 1, ra.scale, ra.vec4 != 0u);
    }
}

/* layer: own: Mistral 5 Q8_0 shared/dense W1 multi-row matvec with fused clamped_relu2 epilogue */
template <short T_>
kernel void kernel_m5_q8_0_relu2_mv_rows(
        constant ds4_metal_args_mul_mv &args,
        constant ds4_m5_args_q8_relu2 &ra,
        device const char *src0,
        device const char *src1,
        device char *dst,
        threadgroup char *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T_>(
        args, (uint)args.ne0, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    if (sgitg == 0u && tiisg == 0u) {
        m5_apply_clamped_relu2_rows((device float *)dst, (int)(tgpig.x * N_R0_Q8_0),
                                    args.ne01, (uint)args.ne0, T_, ra.scale, ra.vec4 != 0u);
    }
}

#define M5_Q8_RELU2_ROWS_INSTANCE(T_) \
template [[host_name("kernel_m5_q8_0_relu2_mv_tok" #T_)]] \
kernel void kernel_m5_q8_0_relu2_mv_rows<T_>( \
        constant ds4_metal_args_mul_mv &, constant ds4_m5_args_q8_relu2 &, \
        device const char *, device const char *, device char *, \
        threadgroup char *, uint3, ushort, ushort);
M5_Q8_RELU2_ROWS_INSTANCE(2) M5_Q8_RELU2_ROWS_INSTANCE(3) M5_Q8_RELU2_ROWS_INSTANCE(4) M5_Q8_RELU2_ROWS_INSTANCE(5)
M5_Q8_RELU2_ROWS_INSTANCE(6) M5_Q8_RELU2_ROWS_INSTANCE(7) M5_Q8_RELU2_ROWS_INSTANCE(8)

#ifdef DS4_METAL_HAS_TENSOR
struct ds4_metal_args_m5_gdp_wy {
    uint32_t n_tokens;
    uint32_t tok0;
    uint32_t n_chunks;
    uint32_t n_heads;
};

/* layer: own: Mistral 5 chunked WY NAX GDP prep (C=16 tokens, 48 Householder steps, FP16 NAX) */
kernel void kernel_m5_gdp_wy_prep(
        constant ds4_metal_args_m5_gdp_wy &a,
        device const float *q_conv,
        device const float *k_conv,
        device const float *v_conv,
        device const float *g_in,
        device const float *beta_in,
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
    const uint H = a.n_heads;
    if (c >= a.n_chunks || h >= H) return;
    const uint t0 = a.tok0 + c * 16u;
    const uint rem = t0 < a.n_tokens ? min(16u, a.n_tokens - t0) : 0u;
    const uint64_t ch = (uint64_t)h * a.n_chunks + c;

    threadgroup float A_tg[48u * 48u];
    threadgroup half A2_tg[48u * 48u];
    threadgroup float L_tg[16u];
    threadgroup float exp_L[16u];
    threadgroup float exp_diff[16u][16u];
    threadgroup float beta_tg[48u];

    device half *W_ptr = W_out + ch * (48u * 128u);
    device half *K_ptr = K_sc_out + ch * (48u * 128u);
    device half *U_ptr = U_raw_out + ch * (48u * 64u);
    device half *Q_ptr = Q_sc_out + ch * (16u * 128u);
    device half *QKT_ptr = QKT_out + ch * (16u * 48u);

    const uint d4 = (uint)lane * 4u;
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < 16u; i++) {
            if (i < rem) acc += g_in[(uint64_t)(t0 + i) * H + h];
            L_tg[i] = acc;
            exp_L[i] = exp(acc);
        }
        decay_out[ch] = exp_L[15u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = (uint)tid; idx < 256u; idx += 128u) {
        const uint i = idx >> 4u, j = idx & 15u;
        exp_diff[i][j] = (j <= i) ? exp(L_tg[i] - L_tg[j]) : 0.0f;
    }

    for (uint s = (uint)sg; s < 48u; s += 4u) {
        const uint i = s / 3u, f = s % 3u;
        half4 kf = half4(0.0h);
        float bf = 0.0f;
        if (i < rem) {
            device const float *kp = k_conv + (((uint64_t)(t0 + i) * H + h) * 3u + f) * 128u + d4;
            const float4 kv = *(device const float4 *)kp;
            kf = half4(kv * rsqrt(simd_sum(dot(kv, kv)) + 1.0e-6f));
            bf = beta_in[((uint64_t)(t0 + i) * H + h) * 3u + f];
        }
        *(device half4 *)(K_ptr + s * 128u + d4) = kf;
        if (lane == 0u) beta_tg[s] = bf;
    }
    for (uint i = (uint)sg; i < 16u; i += 4u) {
        half4 qf = half4(0.0h);
        if (i < rem) {
            device const float *qp = q_conv + ((uint64_t)(t0 + i) * H + h) * 128u + d4;
            const float4 qv = *(device const float4 *)qp;
            qf = half4(qv * (rsqrt(simd_sum(dot(qv, qv)) + 1.0e-6f) * 0.08838834764831845f));
        }
        *(device half4 *)(Q_ptr + i * 128u + d4) = qf;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    auto K_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(K_ptr, dextents<int32_t, 2>(128, 48));
    auto A_ten = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(A_tg, dextents<int32_t, 2>(48, 48));
    auto Q_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_ptr, dextents<int32_t, 2>(128, 16));
    auto QK_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(A2_tg, dextents<int32_t, 2>(48, 16));

    constexpr auto kk_desc = matmul2d_descriptor(48, 48, 128, false, true, false);
    matmul2d<kk_desc, execution_simdgroups<4>> op_kk;
    op_kk.run(K_ten, K_ten, A_ten);

    constexpr auto qk_desc = matmul2d_descriptor(16, 48, 128, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    op_qk.run(Q_ten, K_ten, QK_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = (uint)tid; idx < 16u * 48u; idx += 128u) {
        const uint i = idx / 48u, r = idx % 48u;
        const uint ri = r / 3u;
        const float qk = (i < rem && r <= i * 3u + 2u) ? (exp_diff[i][ri] * (float)A2_tg[idx]) : 0.0f;
        QKT_ptr[idx] = (half)qk;
    }
    for (uint i = (uint)sg; i < 16u; i += 4u) {
        const float sc = i < rem ? exp_L[i] : 0.0f;
        device half4 *qp = (device half4 *)(Q_ptr + i * 128u + d4);
        *qp = half4(float4(*qp) * sc);
    }
    for (uint idx = (uint)tid; idx < 48u * 48u; idx += 128u) {
        const uint s = idx / 48u, r = idx % 48u;
        float val = 0.0f;
        if (r == s) {
            val = 1.0f;
        } else if (r < s) {
            const uint si = s / 3u, ri = r / 3u;
            val = beta_tg[s] * exp_diff[si][ri] * A_tg[idx];
        }
        A_tg[idx] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 3u) {
        const uint b0 = (uint)sg * 16u;
        const uint col = (uint)lane & 15u;
        float inv_col[16];
        for (uint r = 0u; r < 16u; r++) inv_col[r] = (r == col) ? 1.0f : 0.0f;
        if (lane < 16u) {
            for (uint r = 1u; r < 16u; r++) {
                const float mij = A_tg[(b0 + r) * 48u + b0 + col];
                float s = (col < r) ? -mij : 0.0f;
                for (uint k = 1u; k < r; k++) {
                    const float mik = simd_shuffle(mij, (ushort)k);
                    if (col < k) s = fma(-mik, inv_col[k], s);
                }
                if (col < r) inv_col[r] = s;
            }
            for (uint r = 0u; r < 16u; r++) {
                if (col <= r) A_tg[(b0 + r) * 48u + b0 + col] = inv_col[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float *Tf = (threadgroup float *)A2_tg;
    if (sg < 3u) {
        const uint rb = (sg == 0u) ? 16u : 32u;
        const uint cb = (sg == 1u) ? 16u : 0u;
        for (uint pass = 0u; pass < 8u; pass++) {
            const uint idx = pass * 32u + (uint)lane;
            const uint r = idx >> 4u, c = idx & 15u;
            float sum = 0.0f;
            for (uint k = c; k < 16u; k++) {
                sum = fma(A_tg[(rb + r) * 48u + cb + k], A_tg[(cb + k) * 48u + cb + c], sum);
            }
            Tf[sg * 256u + idx] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint blk = (uint)sg >> 1u;
        const uint rb = (blk + 1u) * 16u;
        const uint sub = ((uint)sg & 1u) * 32u + (uint)lane;
        for (uint pass = 0u; pass < 4u; pass++) {
            const uint idx = pass * 64u + sub;
            const uint r = idx >> 4u, c = idx & 15u;
            float sum = 0.0f;
            for (uint k = 0u; k <= r; k++) {
                sum = fma(A_tg[(rb + r) * 48u + rb + k], Tf[blk * 256u + k * 16u + c], sum);
            }
            if (blk == 0u) A_tg[(16u + r) * 48u + c] = -sum;
            else Tf[768u + idx] = -sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = (uint)tid; idx < 256u; idx += 128u) {
        const uint r = idx >> 4u, c = idx & 15u;
        float sum = Tf[512u + idx];
        for (uint k = 0u; k < 16u; k++) {
            sum = fma(A_tg[(32u + r) * 48u + 16u + k], A_tg[(16u + k) * 48u + c], sum);
        }
        Tf[256u + idx] = -sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        const uint sub = (uint)sg * 32u + (uint)lane;
        for (uint pass = 0u; pass < 4u; pass++) {
            const uint idx = pass * 64u + sub;
            const uint r = idx >> 4u, c = idx & 15u;
            float sum = 0.0f;
            for (uint k = 0u; k <= r; k++) {
                sum = fma(A_tg[(32u + r) * 48u + 32u + k], Tf[256u + k * 16u + c], sum);
            }
            A_tg[(32u + r) * 48u + c] = sum;
        }
    } else {
        const uint sub = ((uint)sg - 2u) * 32u + (uint)lane;
        for (uint pass = 0u; pass < 4u; pass++) {
            const uint idx = pass * 64u + sub;
            const uint r = idx >> 4u, c = idx & 15u;
            A_tg[(32u + r) * 48u + 16u + c] = Tf[768u + idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = (uint)tid; idx < 48u * 48u; idx += 128u) {
        const uint s = idx / 48u, r = idx % 48u;
        A2_tg[idx] = (r <= s) ? (half)(A_tg[idx] * beta_tg[r] * exp_L[r / 3u]) : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto A2_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(A2_tg, dextents<int32_t, 2>(48, 48));
    auto W_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(128, 48));
    constexpr auto w_desc = matmul2d_descriptor(48, 128, 48, false, false, false);
    matmul2d<w_desc, execution_simdgroups<4>> op_w;
    op_w.run(A2_ten, K_ten, W_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = (uint)tid; idx < 48u * 48u; idx += 128u) {
        const uint s = idx / 48u, r = idx % 48u;
        A2_tg[idx] = (r <= s) ? (half)(A_tg[idx] * beta_tg[r]) : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *V_tg = (threadgroup half *)A_tg;
    for (uint idx = (uint)tid; idx < 48u * 16u; idx += 128u) {
        const uint s = idx >> 4u, v4 = (idx & 15u) * 4u;
        const uint i = s / 3u, f = s % 3u;
        half4 vv = half4(0.0h);
        if (i < rem) {
            vv = half4(*(device const float4 *)(v_conv + (((uint64_t)(t0 + i) * H + h) * 3u + f) * 64u + v4));
        }
        *(threadgroup half4 *)(V_tg + s * 64u + v4) = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto V_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(V_tg, dextents<int32_t, 2>(64, 48));
    auto U_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(U_ptr, dextents<int32_t, 2>(64, 48));
    constexpr auto u_desc = matmul2d_descriptor(48, 64, 48, false, false, false);
    matmul2d<u_desc, execution_simdgroups<4>> op_u;
    op_u.run(A2_ten, V_ten, U_ten);

    for (uint s = (uint)sg; s < 48u; s += 4u) {
        const uint i = s / 3u;
        const float sc = i < rem ? exp_diff[15u][i] : 0.0f;
        device half4 *kp = (device half4 *)(K_ptr + s * 128u + d4);
        *kp = half4(float4(*kp) * sc);
    }
}

/* layer: own: Mistral 5 chunked WY NAX GDP state recurrence (16 value rows per TG -> 96 TGs, 6.5KB TG mem) */
kernel void kernel_m5_gdp_wy_scan(
        constant ds4_metal_args_m5_gdp_wy &a,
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
    const uint v0 = tgpig.x * 16u;
    const uint h = tgpig.y;
    const uint H = a.n_heads;
    if (h >= H || v0 >= 64u) return;

    threadgroup half S_h[16u * 128u];
    threadgroup half WS_h[48u * 16u];
    threadgroup float O_tg[16u * 16u];

    device float *sbase = state + ((uint64_t)h * 64u + v0) * 128u;
    for (uint idx = (uint)tid; idx < 16u * 32u; idx += 128u) {
        *(threadgroup half4 *)(S_h + idx * 4u) = half4(*(device const float4 *)(sbase + idx * 4u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto Sh_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(S_h, dextents<int32_t, 2>(128, 16));
    auto WSh_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(WS_h, dextents<int32_t, 2>(16, 48));
    auto O_ten = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(O_tg, dextents<int32_t, 2>(16, 16));

    constexpr auto ws_desc = matmul2d_descriptor(48, 16, 128, false, true, false);
    constexpr auto qs_desc = matmul2d_descriptor(16, 16, 128, false, true, false);
    constexpr auto qu_desc = matmul2d_descriptor(16, 16, 48, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto uk_desc = matmul2d_descriptor(16, 128, 48, true, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ws_desc, execution_simdgroups<4>> op_ws;
    matmul2d<qs_desc, execution_simdgroups<4>> op_qs;
    matmul2d<qu_desc, execution_simdgroups<4>> op_qu;
    matmul2d<uk_desc, execution_simdgroups<4>> op_uk;

    for (uint c = 0u; c < a.n_chunks; c++) {
        const uint t0 = a.tok0 + c * 16u;
        const uint rem = t0 < a.n_tokens ? min(16u, a.n_tokens - t0) : 0u;
        const uint64_t ch = (uint64_t)h * a.n_chunks + c;

        device const half *W_ptr = W_in + ch * (48u * 128u);
        device const half *K_ptr = K_sc_in + ch * (48u * 128u);
        device const half *U_ptr = U_raw_in + ch * (48u * 64u);
        device const half *Q_ptr = Q_sc_in + ch * (16u * 128u);
        device const half *QKT_ptr = QKT_in + ch * (16u * 48u);
        const half dec_h = (half)decay_in[ch];

        auto W_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)W_ptr, dextents<int32_t, 2>(128, 48));
        auto K_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)K_ptr, dextents<int32_t, 2>(128, 48));
        auto Q_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)Q_ptr, dextents<int32_t, 2>(128, 16));
        auto QKT_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)QKT_ptr, dextents<int32_t, 2>(48, 16));

        op_ws.run(W_ten, Sh_ten, WSh_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = (uint)tid; idx < 48u * 4u; idx += 128u) {
            const uint s = idx >> 2u, v4 = (idx & 3u) * 4u;
            const half4 ur = *(device const half4 *)(U_ptr + s * 64u + v0 + v4);
            const half4 ws = *(threadgroup const half4 *)(WS_h + s * 16u + v4);
            *(threadgroup half4 *)(WS_h + s * 16u + v4) = ur - ws;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qs.run(Q_ten, Sh_ten, O_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qu.run(QKT_ten, WSh_ten, O_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = (uint)tid; idx < rem * 4u; idx += 128u) {
            const uint i = idx >> 2u, v4 = (idx & 3u) * 4u;
            *(device float4 *)(out + ((uint64_t)(t0 + i) * H + h) * 64u + v0 + v4) =
                *(threadgroup const float4 *)(O_tg + i * 16u + v4);
        }

        for (uint idx = (uint)tid; idx < 16u * 32u; idx += 128u) {
            *(threadgroup half4 *)(S_h + idx * 4u) *= dec_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_uk.run(WSh_ten, K_ten, Sh_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = (uint)tid; idx < 16u * 32u; idx += 128u) {
        *(device float4 *)(sbase + idx * 4u) = float4(*(threadgroup const half4 *)(S_h + idx * 4u));
    }
}

/* layer: own: Mistral 5 single-wave V_TILE=32 chunked WY NAX GDP state recurrence (48 TGs on 80-core Ultra, 13.3KB TG mem) */
kernel void kernel_m5_gdp_wy_scan_v32(
        constant ds4_metal_args_m5_gdp_wy &a,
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
    const uint H = a.n_heads;
    if (h >= H || v0 >= 64u) return;

    threadgroup half S_h[32u * 128u];
    threadgroup half WS_h[48u * 32u];
    threadgroup float O_tg[16u * 32u];

    device float *sbase = state + ((uint64_t)h * 64u + v0) * 128u;
    for (uint idx = (uint)tid; idx < 32u * 32u; idx += 128u) {
        *(threadgroup half4 *)(S_h + idx * 4u) = half4(*(device const float4 *)(sbase + idx * 4u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto Sh_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(S_h, dextents<int32_t, 2>(128, 32));
    auto WSh_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(WS_h, dextents<int32_t, 2>(32, 48));
    auto O_ten = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(O_tg, dextents<int32_t, 2>(32, 16));

    constexpr auto ws_desc = matmul2d_descriptor(48, 32, 128, false, true, false);
    constexpr auto qs_desc = matmul2d_descriptor(16, 32, 128, false, true, false);
    constexpr auto qu_desc = matmul2d_descriptor(16, 32, 48, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto uk_desc = matmul2d_descriptor(32, 128, 48, true, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ws_desc, execution_simdgroups<4>> op_ws;
    matmul2d<qs_desc, execution_simdgroups<4>> op_qs;
    matmul2d<qu_desc, execution_simdgroups<4>> op_qu;
    matmul2d<uk_desc, execution_simdgroups<4>> op_uk;

    for (uint c = 0u; c < a.n_chunks; c++) {
        const uint t0 = a.tok0 + c * 16u;
        const uint rem = t0 < a.n_tokens ? min(16u, a.n_tokens - t0) : 0u;
        const uint64_t ch = (uint64_t)h * a.n_chunks + c;

        device const half *W_ptr = W_in + ch * (48u * 128u);
        device const half *K_ptr = K_sc_in + ch * (48u * 128u);
        device const half *U_ptr = U_raw_in + ch * (48u * 64u);
        device const half *Q_ptr = Q_sc_in + ch * (16u * 128u);
        device const half *QKT_ptr = QKT_in + ch * (16u * 48u);
        const half dec_h = (half)decay_in[ch];

        auto W_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)W_ptr, dextents<int32_t, 2>(128, 48));
        auto K_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)K_ptr, dextents<int32_t, 2>(128, 48));
        auto Q_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)Q_ptr, dextents<int32_t, 2>(128, 16));
        auto QKT_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)QKT_ptr, dextents<int32_t, 2>(48, 16));

        op_ws.run(W_ten, Sh_ten, WSh_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = (uint)tid; idx < 48u * 8u; idx += 128u) {
            const uint s = idx >> 3u, v4 = (idx & 7u) * 4u;
            const half4 ur = *(device const half4 *)(U_ptr + s * 64u + v0 + v4);
            const half4 ws = *(threadgroup const half4 *)(WS_h + s * 32u + v4);
            *(threadgroup half4 *)(WS_h + s * 32u + v4) = ur - ws;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qs.run(Q_ten, Sh_ten, O_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qu.run(QKT_ten, WSh_ten, O_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = (uint)tid; idx < rem * 8u; idx += 128u) {
            const uint i = idx >> 3u, v4 = (idx & 7u) * 4u;
            *(device float4 *)(out + ((uint64_t)(t0 + i) * H + h) * 64u + v0 + v4) =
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
#endif
