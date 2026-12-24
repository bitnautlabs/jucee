#ifdef DS4_METAL_HAS_TENSOR
#include <metal_stdlib>
using namespace metal;

struct ds4_qwen35_fused_args {
    int32_t n_tokens, cache_len, q_pos0, cache_cap;
    int32_t n_head, n_kv;
    float   scale;
    int32_t nsplit;
};

kernel void kernel_qwen35_attn_fused_mpp_d256(
        constant ds4_qwen35_fused_args & args,
        device const float * q,
        device const half  * kcache,
        device const half  * vcache,
        device       float * out,
        device       float * partial,
        device       float * pm,
        device       float * pl,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 16, TN = 64, NK = 64, D = 256, NT = 128;
    constexpr uint NSL = D / NK;

    const uint q0   = tgpig.x * TM;
    const uint head = tgpig.y;
    if (q0 >= (uint)args.n_tokens || head >= (uint)args.n_head) return;
    const uint kvh = head * (uint)args.n_kv / (uint)args.n_head;

    const int32_t kv_end = min((int32_t)(q0 + TM) + args.q_pos0, args.cache_len);
    if (kv_end <= 0) return;
    const uint ntile = (uint)((kv_end + TN - 1) / TN);
    const uint ns = max(1, args.nsplit);
    const uint z  = tgpig.z;
    const uint t_beg = (uint)(((uint64_t)z * ntile) / ns);
    const uint t_end = (uint)(((uint64_t)(z + 1u) * ntile) / ns);

    threadgroup half  qts[NSL][TM * NK];
    threadgroup float alpha_s[TM];
    threadgroup float rsum_s[TM];
    threadgroup half  kts[TN * NK];
    threadgroup half  pts[TM * TN];
    threadgroup float tss[TN * TM];
    #define vts kts
    float rmax = -INFINITY, rsum = 0.0f;

    const uint64_t q_stride  = (uint64_t)args.n_head * D;
    const uint64_t kv_stride = (uint64_t)args.cache_cap * D;
    const device half *kb = kcache + (uint64_t)kvh * kv_stride;
    const device half *vb = vcache + (uint64_t)kvh * kv_stride;
    device const float *qh = q + (uint64_t)head * D;

    const uint r  = tid >> 3;
    const uint jj = tid & 7u;
    const bool valid_row = q0 + r < (uint)args.n_tokens;

    const uint mbase = ((tid >> 3) & 1u) * 8u + (tid & 1u) * 4u;
    const uint cbase = ((tid >> 1) & 1u) + ((tid >> 2) & 1u) * 2u
                     + ((tid >> 4) & 1u) * 4u
                     + ((tid >> 5) & 1u) * 16u + ((tid >> 6) & 1u) * 32u;

    auto tq0 = tensor(qts[0], dextents<int32_t, 2>(NK, TM));
    auto tk = tensor(kts, dextents<int32_t, 2>(NK, TN));
    auto td = tensor(tss, dextents<int32_t, 2>(TM, TN), array<int32_t, 2>({1, TM}));
    auto tv = tensor(vts, dextents<int32_t, 2>(NK, TN));
    auto tp = tensor(pts, dextents<int32_t, 2>(TN, TM));

    matmul2d<matmul2d_descriptor(TN, TM, NK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mmq;
    auto cS = mmq.get_destination_cooperative_tensor<decltype(tk), decltype(tq0), float>();
    matmul2d<matmul2d_descriptor(NK, TM, TN, true, true, false,
        matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mmp;
    auto cO = mmp.get_destination_cooperative_tensor<decltype(tv), decltype(tp), float>();

    float O_reg[NSL * 8];
    #pragma unroll
    for (uint i = 0; i < NSL * 8u; i++) O_reg[i] = 0.0f;
    {
        const uint m = tid >> 3, k8 = (tid & 7u) * 8u;
        FOR_UNROLL (uint d = 0; d < NSL; d++) {
            half4 v0 = half4(0.0f), v1 = half4(0.0f);
            if (q0 + m < (uint)args.n_tokens) {
                device const float *row = qh + (uint64_t)(q0 + m) * q_stride + d * NK + k8;
                float4 f0 = *(device const float4 *)(row);
                float4 f1 = *(device const float4 *)(row + 4);
                v0 = half4(f0.x*args.scale, f0.y*args.scale, f0.z*args.scale, f0.w*args.scale);
                v1 = half4(f1.x*args.scale, f1.y*args.scale, f1.z*args.scale, f1.w*args.scale);
            }
            *(threadgroup half4 *)(qts[d] + m * NK + k8)      = v0;
            *(threadgroup half4 *)(qts[d] + m * NK + k8 + 4u) = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tile = t_beg; tile < t_end; tile++) {
        const int32_t key0 = (int32_t)(tile * TN);
        const bool full_tile = key0 + (int32_t)TN <= args.q_pos0 + (int32_t)q0 + 1 &&
                               key0 + (int32_t)TN <= args.cache_len;

        #pragma unroll
        for (uint i = 0; i < cS.get_capacity(); i++)
            if (cS.is_valid_element(i)) cS[i] = 0.0f;

        FOR_UNROLL (uint d = 0; d < NSL; d++) {
            auto tq = tensor(qts[d], dextents<int32_t, 2>(NK, TM));
            {
                const uint c = tid >> 1, k8 = (tid & 1u) * 32u;
                const int32_t key = key0 + (int32_t)c;
                device const half *src = kb + (uint64_t)key * D + d * NK + k8;
                const bool ok = key < args.cache_len;
                half4 vv[8];
                #pragma unroll
                for (uint u = 0; u < 8u; u++)
                    vv[u] = ok ? *(device const half4 *)(src + u * 4u) : half4(0.0f);
                #pragma unroll
                for (uint u = 0; u < 8u; u++)
                    *(threadgroup half4 *)(kts + c * NK + k8 + u * 4u) = vv[u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mmq.run(tk, tq, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cS.store(td);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mx = -INFINITY;
        if (full_tile && valid_row) {
            #pragma unroll
            for (uint u = 0; u < 8u; u++) mx = max(mx, tss[(jj*8u+u)*TM + r]);
        } else if (valid_row) {
            #pragma unroll
            for (uint u = 0; u < 8u; u++) {
                const uint cc = jj*8u+u;
                const int32_t key = key0 + (int32_t)cc;
                if (key <= args.q_pos0 + (int32_t)(q0+r) && key < args.cache_len)
                    mx = max(mx, tss[cc*TM + r]);
            }
        }
        mx = max(mx, simd_shuffle_xor(mx, 1u));
        mx = max(mx, simd_shuffle_xor(mx, 2u));
        mx = max(mx, simd_shuffle_xor(mx, 4u));

        const float prev = rmax;
        const float cur  = max(prev, mx);
        const float alpha = prev == -INFINITY ? 0.0f : exp2(prev - cur);
        float sum = 0.0f;
        if (full_tile && valid_row) {
            #pragma unroll
            for (uint u = 0; u < 8u; u++) {
                const uint cc = jj*8u+u;
                const float e = exp2(tss[cc*TM + r] - cur);
                pts[r*TN + cc] = half(e);
                sum += e;
            }
        } else {
            #pragma unroll
            for (uint u = 0; u < 8u; u++) {
                const uint cc = jj*8u+u;
                const int32_t key = key0 + (int32_t)cc;
                const bool vis = valid_row && key <= args.q_pos0 + (int32_t)(q0+r) && key < args.cache_len;
                const float e = vis ? exp2(tss[cc*TM + r] - cur) : 0.0f;
                pts[r*TN + cc] = half(e);
                sum += e;
            }
        }
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        sum += simd_shuffle_xor(sum, 4u);
        rmax = cur; rsum = rsum*alpha + sum;
        if (jj == 0u) alpha_s[r] = alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float a4[4];
        #pragma unroll
        for (uint k = 0; k < 4u; k++) a4[k] = alpha_s[mbase + k];

        FOR_UNROLL (uint d = 0; d < NSL; d++) {
            #pragma clang fp contract(off)
            {
                const uint c = tid >> 1, k8 = (tid & 1u) * 32u;
                const int32_t key = key0 + (int32_t)c;
                device const half *src = vb + (uint64_t)key * D + d * NK + k8;
                threadgroup half *dst = vts + c * NK + k8;
                const bool ok = key < args.cache_len;
                half4 vv[8];
                #pragma unroll
                for (uint u = 0; u < 8u; u++)
                    vv[u] = ok ? *(device const half4 *)(src + u * 4u) : half4(0.0f);
                #pragma unroll
                for (uint u = 0; u < 8u; u++)
                    *(threadgroup half4 *)(dst + u * 4u) = vv[u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mmp.run(tv, tp, cO);
            {
                #pragma clang fp contract(off)
                #pragma unroll
                for (uint w = 0; w < 8u; w++) {
                    const uint i = d*8u + w;
                    O_reg[i] = O_reg[i] * a4[w & 3u] + cO[w];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (jj == 0u) rsum_s[r] = rsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv4[4];
    #pragma unroll
    for (uint k = 0; k < 4u; k++) {
        const float rs = rsum_s[mbase + k];
        inv4[k] = rs > 0.0f ? 1.0f/rs : 0.0f;
    }
    if (ns == 1u) {
        #pragma unroll
        for (uint i = 0; i < NSL * 8u; i++) {
            const uint m = mbase + (i & 3u);
            if (q0 + m < (uint)args.n_tokens) {
                const uint nn = (i >> 3)*NK + cbase + 8u*((i & 7u) >> 2u);
                out[((uint64_t)(q0+m)*args.n_head + head)*D + nn] =
                    O_reg[i] * inv4[i & 3u];
            }
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < NSL * 8u; i++) {
            const uint m = mbase + (i & 3u);
            if (q0 + m < (uint)args.n_tokens) {
                const uint nn = (i >> 3)*NK + cbase + 8u*((i & 7u) >> 2u);
                const uint64_t slot = ((uint64_t)z*args.n_tokens + (q0+m))*args.n_head + head;
                partial[slot * D + nn] = O_reg[i];
            }
        }
        if (valid_row && jj == 0u) {
            const uint64_t slot = ((uint64_t)z*args.n_tokens + (q0+r))*args.n_head + head;
            pm[slot] = rmax; pl[slot] = rsum;
        }
    }
}

kernel void kernel_qwen35_attn_fused_combine(
        constant ds4_qwen35_fused_args & args,
        device const float * partial,
        device const float * pm,
        device const float * pl,
        device       float * out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    constexpr uint D = 256;
    const uint tok  = tgpig.x;
    const uint head = tgpig.y;
    const uint ns   = max(1, args.nsplit);
    if (tok >= (uint)args.n_tokens) return;

    float M = -INFINITY;
    for (uint z = 0u; z < ns; z++)
        M = max(M, pm[((uint64_t)z*args.n_tokens + tok)*args.n_head + head]);
    if (M == -INFINITY) {
        device float *dz = out + ((uint64_t)tok*args.n_head + head)*D;
        #pragma unroll
        for (uint i = 0; i < D/32u; i++) dz[tid*(D/32u) + i] = 0.0f;
        return;
    }
    float L = 0.0f;
    float acc[D/32u];
    #pragma unroll
    for (uint i = 0; i < D/32u; i++) acc[i] = 0.0f;
    for (uint z = 0u; z < ns; z++) {
        const uint64_t slot = ((uint64_t)z*args.n_tokens + tok)*args.n_head + head;
        const float e = exp2(pm[slot] - M);
        L += pl[slot] * e;
        device const float *po = partial + slot * D;
        #pragma unroll
        for (uint i = 0; i < D/32u; i++) acc[i] += po[tid*(D/32u) + i] * e;
    }
    const float inv = L > 0.0f ? 1.0f/L : 0.0f;
    device float *dst = out + ((uint64_t)tok*args.n_head + head)*D;
    #pragma unroll
    for (uint i = 0; i < D/32u; i++) dst[tid*(D/32u) + i] = acc[i] * inv;
}
#endif
