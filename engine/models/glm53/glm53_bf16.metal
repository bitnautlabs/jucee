kernel void kernel_glm53_embedding_bf16(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const int                *tokens,
        device float                    *out,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= args.in_dim || row >= args.n_rows) return;
    const int token = tokens[row];
    out[(ulong)row * args.in_dim + d] =
        token >= 0 && (uint)token < args.out_dim
            ? core_bf16_to_f32(weights[(ulong)(uint)token * args.in_dim + d])
            : 0.0f;
}

kernel void kernel_glm53_cvt_f32_bf16_pad(
        device const float  *src,
        device ushort       *dst,
        constant uint       &count,
        constant uint       &count_padded,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= count_padded) return;
    if (gid >= count) { dst[gid] = 0; return; }
    const uint u = as_type<uint>(src[gid]);
    dst[gid] = (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

kernel void kernel_glm53_cols_compact(
        device const float *src,
        device       float *dst,
        constant uint      &src_cols,
        constant uint      &dst_cols,
        constant uint      &n,
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[(gid / dst_cols) * src_cols + gid % dst_cols];
}

kernel void kernel_glm53_cvt_f32_bf16(
        device const float  *src,
        device ushort       *dst,
        constant uint       &count,
        uint gid [[thread_position_in_grid]],
        uint tit [[threads_per_grid]]) {
    for (uint i = gid; i < count; i += tit) {
        const uint u = as_type<uint>(src[i]);
        dst[i] = (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
}

struct ds4_metal_args_glm53_hc_expand_pre_bf16 {
    uint n_embd;
    uint rows;
    uint ntgs;
    uint has_expand;
    uint has_add;
    uint sinkhorn_iters;
    float eps;
    float hc_eps;
    float norm_eps;
    uint split_in_stride;
    uint split_out_stride;
};

/* layer: faster than core: GLM-5.3 96-TG 4-warp BF16 HC expand+pre pass 1 saturates 80-core GPU and reuses unpacked BF16 weights across rows at 0-ULP */
kernel void kernel_glm53_hc_expand_pre_bf16_p1(
        constant ds4_metal_args_glm53_hc_expand_pre_bf16 &args,
        device const ushort *weights,
        device       float  *x,
        device const float  *block_out,
        device const float  *block_add,
        device const float  *residual_prev,
        device const float  *split_in,
        device       float  *partials,
        threadgroup  float  *shmem [[threadgroup(0)]],
        uint3  tgp  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr uint SLICE = 1024u;
    const uint E = args.n_embd;
    const uint n = 4u * E;
    const uint tg_slice = tgp.x;
    const uint mg = tgp.y;
    const uint r = tgp.z;
    if (r >= args.rows) return;
    const uint m = mg * 4u + (uint)sg;
    const uint base_i = tg_slice * SLICE;
    const uint h = base_i / E;

    threadgroup float *xs = shmem;
    threadgroup float *ssq_sh = xs + SLICE;

    device const uint4 *w = (device const uint4 *)(weights + (ulong)m * n + base_i + (uint)lane * 32u);
    float4 w0[4], w1[4];
    for (uint q = 0; q < 4u; q++) {
        const uint4 wv = w[q];
        w0[q] = core_bf16x4_lo(wv.xy);
        w1[q] = core_bf16x4_lo(wv.zw);
    }

    const ulong rw = (ulong)r;
    device float *xr = x + rw * n;
    device const float *br = block_out + rw * E;
    device const float *ar = block_add + rw * E;
    device const float *pr = residual_prev + rw * n;
    device const float *sr = split_in + rw * args.split_in_stride;
    if (args.has_expand != 0u) {
        const float s4 = sr[4u + h];
        const float s5 = sr[8u + 0u * 4u + h];
        const float s6 = sr[8u + 1u * 4u + h];
        const float s7 = sr[8u + 2u * 4u + h];
        const float s8 = sr[8u + 3u * 4u + h];
        for (uint sub = 0u; sub < 8u; sub++) {
            const uint k = (uint)sg * 8u + sub;
            const uint t = k * 32u + (uint)lane;
            const uint i = base_i + t;
            const uint d = i - h * E;
            const float block_v = args.has_add != 0u ? (br[d] + ar[d]) : br[d];
            float vr = block_v * s4;
            vr += s5 * pr[d];
            vr += s6 * pr[E + d];
            vr += s7 * pr[2u * E + d];
            vr += s8 * pr[3u * E + d];
            if (mg == 0u) xr[i] = vr;
            xs[t] = vr;
            if (mg == 0u) {
                const float ss = simd_sum(vr * vr);
                if (lane == 0u) ssq_sh[k] = ss;
            }
        }
    } else {
        for (uint sub = 0u; sub < 8u; sub++) {
            const uint k = (uint)sg * 8u + sub;
            const uint t = k * 32u + (uint)lane;
            const float vr = xr[base_i + t];
            xs[t] = vr;
            if (mg == 0u) {
                const float ss = simd_sum(vr * vr);
                if (lane == 0u) ssq_sh[k] = ss;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float4 *xv = (threadgroup const float4 *)xs + (uint)lane * 8u;
    float acc = 0.0f;
    for (uint q = 0; q < 4u; q++) {
        acc += dot(xv[2u * q], w0[q]) + dot(xv[2u * q + 1u], w1[q]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        partials[(rw * 32u + tg_slice) * 32u + m] = acc;
    }
    if (mg == 0u && tid == 0u) {
        float total_ss = 0.0f;
        for (uint k = 0u; k < 32u; k++) total_ss += ssq_sh[k];
        partials[(rw * 32u + tg_slice) * 32u + 24u] = total_ss;
    }
}

/* layer: faster than core: GLM-5.3 BF16 HC expand+pre pass 2 pairs with 96-TG pass 1 at 0-ULP */
kernel void kernel_glm53_hc_expand_pre_bf16_p2(
        constant ds4_metal_args_glm53_hc_expand_pre_bf16 &args,
        device const float  *hc_scale,
        device const float  *hc_base,
        device const float  *norm_weight,
        device const float  *x,
        device       float  *split,
        device       float  *mix,
        device       float  *collapsed,
        device       float  *normed,
        device const float  *partials,
        threadgroup  float  *shmem [[threadgroup(0)]],
        uint   rw   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    constexpr uint MIX = 24u;
    if (rw >= args.rows) return;
    const uint E = args.n_embd;
    const uint n = 4u * E;
    const uint ntgs = args.ntgs;
    x += (ulong)rw * n;
    split += (ulong)rw * args.split_out_stride;
    mix += (ulong)rw * MIX;
    collapsed += (ulong)rw * E;
    normed += (ulong)rw * E;
    partials += (ulong)rw * 32u * 32u;

    threadgroup float  *red  = shmem;
    threadgroup float  *tm   = red + 32;
    threadgroup float  *pre4 = tm + 32;
    threadgroup float  *pbuf = pre4 + 4;
    threadgroup float4 *row  = (threadgroup float4 *)pbuf;

    for (uint t = tid; t < ntgs * 32u; t += ntg) {
        pbuf[t] = (t & 31u) <= MIX ? partials[t] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid <= MIX) {
        float t = 0.0f;
        for (uint k = 0; k < ntgs; k++) t += pbuf[k * 32u + tid];
        tm[tid] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f / sqrt(tm[MIX] / (float)n + args.eps);
    if (tid < MIX) mix[tid] = tm[tid] * scale;

    const float epsv = args.hc_eps;
    if (tid == 0) {
        const float pre_scale = hc_scale[0];
        const float post_scale = hc_scale[1];

        const float4 pre_z =
            float4(tm[0], tm[1], tm[2], tm[3]) * scale * pre_scale +
            *((device const float4 *)hc_base);
        const float4 pre = 1.0f / (1.0f + exp(-pre_z)) + epsv;
        *((device float4 *)split) = pre;
        pre4[0] = pre.x;
        pre4[1] = pre.y;
        pre4[2] = pre.z;
        pre4[3] = pre.w;

        const float4 post_z =
            float4(tm[4], tm[5], tm[6], tm[7]) * scale * post_scale +
            *((device const float4 *)(hc_base + 4));
        *((device float4 *)(split + 4)) = 2.0f / (1.0f + exp(-post_z));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float p0 = pre4[0], p1 = pre4[1], p2 = pre4[2], p3 = pre4[3];
    const uint e4 = E >> 2;
    float sumf = 0.0f;
    for (uint i = tid; i < e4; i += ntg) {
        const float4 s0 = ((device const float4 *)x)[i];
        const float4 s1 = ((device const float4 *)x)[e4 + i];
        const float4 s2 = ((device const float4 *)x)[2u * e4 + i];
        const float4 s3 = ((device const float4 *)x)[3u * e4 + i];
        float4 v = 0.0f;
        v += s0 * p0;
        v += s1 * p1;
        v += s2 * p2;
        v += s3 * p3;
        row[i] = v;
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);
    if (lane == 0) red[sg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(lane < nsg ? red[lane] : 0.0f);
    const float norm_scale = rsqrt(sumf / float(E) + args.norm_eps);

    if (tid == 0) {
        const float comb_scale = hc_scale[2];
        float4 r0 = float4(tm[8], tm[9], tm[10], tm[11]) * scale * comb_scale +
                    *((device const float4 *)(hc_base + 8));
        float4 r1 = float4(tm[12], tm[13], tm[14], tm[15]) * scale * comb_scale +
                    *((device const float4 *)(hc_base + 12));
        float4 r2 = float4(tm[16], tm[17], tm[18], tm[19]) * scale * comb_scale +
                    *((device const float4 *)(hc_base + 16));
        float4 r3 = float4(tm[20], tm[21], tm[22], tm[23]) * scale * comb_scale +
                    *((device const float4 *)(hc_base + 20));

        const float m0 = max(max(r0.x, r0.y), max(r0.z, r0.w));
        const float m1 = max(max(r1.x, r1.y), max(r1.z, r1.w));
        const float m2 = max(max(r2.x, r2.y), max(r2.z, r2.w));
        const float m3 = max(max(r3.x, r3.y), max(r3.z, r3.w));

        r0 = exp(r0 - m0);
        r1 = exp(r1 - m1);
        r2 = exp(r2 - m2);
        r3 = exp(r3 - m3);

        r0 = r0 * (1.0f / (r0.x + r0.y + r0.z + r0.w)) + epsv;
        r1 = r1 * (1.0f / (r1.x + r1.y + r1.z + r1.w)) + epsv;
        r2 = r2 * (1.0f / (r2.x + r2.y + r2.z + r2.w)) + epsv;
        r3 = r3 * (1.0f / (r3.x + r3.y + r3.z + r3.w)) + epsv;

        float4 col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
        r0 *= col_inv;
        r1 *= col_inv;
        r2 *= col_inv;
        r3 *= col_inv;

        for (uint iter = 1; iter < args.sinkhorn_iters; ++iter) {
            r0 *= 1.0f / (r0.x + r0.y + r0.z + r0.w + epsv);
            r1 *= 1.0f / (r1.x + r1.y + r1.z + r1.w + epsv);
            r2 *= 1.0f / (r2.x + r2.y + r2.z + r2.w + epsv);
            r3 *= 1.0f / (r3.x + r3.y + r3.z + r3.w + epsv);

            col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
            r0 *= col_inv;
            r1 *= col_inv;
            r2 *= col_inv;
            r3 *= col_inv;
        }

        *((device float4 *)(split + 8)) = r0;
        *((device float4 *)(split + 12)) = r1;
        *((device float4 *)(split + 16)) = r2;
        *((device float4 *)(split + 20)) = r3;
    }
    device float4 *c4 = (device float4 *)collapsed;
    device float4 *o4 = (device float4 *)normed;
    device const float4 *w4 = (device const float4 *)norm_weight;
    for (uint i = tid; i < e4; i += ntg) {
        const float4 v = row[i];
        c4[i] = v;
        o4[i] = (v * norm_scale) * w4[i];
    }
}
