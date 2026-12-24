struct ds4_metal_args_core_hc_split_sinkhorn {
    int32_t  n_hc;
    int32_t  sinkhorn_iters;
    int64_t  n_rows;
    int64_t  mix_hc;
    uint64_t nb01;
    uint64_t nb1;
    float    eps;
};

struct ds4_metal_args_core_hc_weighted_sum {
    int64_t  n_embd;
    int64_t  n_hc;
    int64_t  n_tokens;
    uint64_t nb_x0;
    uint64_t nb_x1;
    uint64_t nb_x2;
    uint64_t nb_w0;
    uint64_t nb_w1;
    uint64_t nb0;
    uint64_t nb1;
};

struct ds4_metal_args_core_hc_split_weighted_sum {
    int64_t  n_embd;
    int32_t  n_hc;
    int32_t  sinkhorn_iters;
    int64_t  n_rows;
    int64_t  mix_hc;
    uint64_t nb_mix1;
    uint64_t nb_split1;
    uint64_t nb_x0;
    uint64_t nb_x1;
    uint64_t nb_x2;
    uint64_t nb0;
    uint64_t nb1;
    float    eps;
};

struct ds4_metal_args_core_hc_split_weighted_sum_norm {
    int64_t  n_embd;
    int32_t  n_hc;
    int32_t  sinkhorn_iters;
    int64_t  n_rows;
    int64_t  mix_hc;
    uint64_t nb_mix1;
    uint64_t nb_split1;
    uint64_t nb_x0;
    uint64_t nb_x1;
    uint64_t nb_x2;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb_norm1;
    float    eps;
    float    norm_eps;
};

struct ds4_metal_args_core_hc_expand {
    int64_t  n_embd;
    int64_t  n_hc;
    int64_t  n_tokens;
    uint64_t nb_block0;
    uint64_t nb_block1;
    uint64_t nb_add0;
    uint64_t nb_add1;
    uint64_t nb_res0;
    uint64_t nb_res1;
    uint64_t nb_res2;
    uint64_t nb_post0;
    uint64_t nb_post1;
    uint64_t nb_comb0;
    uint64_t nb_comb1;
    uint64_t nb_comb2;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    int32_t  has_add;
};

#ifdef DS4_METAL_HC_STABLE
static inline float  ds4_hc_sigmoid(float  z)  { return 0.5f * tanh(0.5f * z) + 0.5f; }
static inline float4 ds4_hc_sigmoid(float4 z)  { return 0.5f * tanh(0.5f * z) + 0.5f; }
static inline float  ds4_hc_twice_sigmoid(float  z) { return 1.0f + tanh(0.5f * z); }
static inline float4 ds4_hc_twice_sigmoid(float4 z) { return 1.0f + tanh(0.5f * z); }
#else
static inline float  ds4_hc_sigmoid(float  z)  { return 1.0f / (1.0f + exp(-z)); }
static inline float4 ds4_hc_sigmoid(float4 z)  { return 1.0f / (1.0f + exp(-z)); }
static inline float  ds4_hc_twice_sigmoid(float  z) { return 2.0f / (1.0f + exp(-z)); }
static inline float4 ds4_hc_twice_sigmoid(float4 z) { return 2.0f / (1.0f + exp(-z)); }
#endif

kernel void kernel_core_hc_split_sinkhorn(
        constant ds4_metal_args_core_hc_split_sinkhorn & args,
        device  const float * mixes,
        device  const float * scale,
        device  const float * base,
        device        float * dst,
        uint tid [[thread_position_in_grid]]) {
    if ((int64_t) tid >= args.n_rows) {
        return;
    }

    constexpr int HC_MAX = 16;
    const int HC = args.n_hc;
    if (HC <= 0 || HC > HC_MAX) {
        return;
    }

    device const float * mix = mixes + ((int64_t) tid)*args.mix_hc;
    device       float * out = dst    + ((int64_t) tid)*args.mix_hc;

    const float epsv       = args.eps;
    const float pre_scale  = scale[0];
    const float post_scale = scale[1];
    const float comb_scale = scale[2];

    if (HC == 4) {
        const float4 pre_z =
            *((device const float4 *) mix) * pre_scale +
            *((device const float4 *) base);
        *((device float4 *) out) = ds4_hc_sigmoid(pre_z) + epsv;

        const float4 post_z =
            *((device const float4 *) (mix  + 4)) * post_scale +
            *((device const float4 *) (base + 4));
        *((device float4 *) (out + 4)) = ds4_hc_twice_sigmoid(post_z);

        float4 r0 =
            *((device const float4 *) (mix  +  8)) * comb_scale +
            *((device const float4 *) (base +  8));
        float4 r1 =
            *((device const float4 *) (mix  + 12)) * comb_scale +
            *((device const float4 *) (base + 12));
        float4 r2 =
            *((device const float4 *) (mix  + 16)) * comb_scale +
            *((device const float4 *) (base + 16));
        float4 r3 =
            *((device const float4 *) (mix  + 20)) * comb_scale +
            *((device const float4 *) (base + 20));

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

        for (int iter = 1; iter < args.sinkhorn_iters; ++iter) {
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

        *((device float4 *) (out +  8)) = r0;
        *((device float4 *) (out + 12)) = r1;
        *((device float4 *) (out + 16)) = r2;
        *((device float4 *) (out + 20)) = r3;
        return;
    }

    for (int i = 0; i < HC; ++i) {
        const float z = mix[i] * pre_scale + base[i];
        out[i] = ds4_hc_sigmoid(z) + epsv;
    }

    for (int i = 0; i < HC; ++i) {
        const int off = HC + i;
        const float z = mix[off] * post_scale + base[off];
        out[off] = ds4_hc_twice_sigmoid(z);
    }

    float c[HC_MAX*HC_MAX];

    for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
        float row_max = -INFINITY;
        for (int src_hc = 0; src_hc < HC; ++src_hc) {
            const int idx = src_hc + dst_hc*HC;
            const int off = 2*HC + idx;
            const float v = mix[off] * comb_scale + base[off];
            c[idx] = v;
            row_max = max(row_max, v);
        }

        float row_sum = 0.0f;
        for (int src_hc = 0; src_hc < HC; ++src_hc) {
            const int idx = src_hc + dst_hc*HC;
            const float v = exp(c[idx] - row_max);
            c[idx] = v;
            row_sum += v;
        }

        const float inv_sum = 1.0f / row_sum;
        for (int src_hc = 0; src_hc < HC; ++src_hc) {
            const int idx = src_hc + dst_hc*HC;
            c[idx] = c[idx] * inv_sum + epsv;
        }
    }

    for (int src_hc = 0; src_hc < HC; ++src_hc) {
        float sum = 0.0f;
        for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
            sum += c[src_hc + dst_hc*HC];
        }

        const float inv_denom = 1.0f / (sum + epsv);
        for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
            c[src_hc + dst_hc*HC] *= inv_denom;
        }
    }

    for (int iter = 1; iter < args.sinkhorn_iters; ++iter) {
        for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
            float sum = 0.0f;
            for (int src_hc = 0; src_hc < HC; ++src_hc) {
                sum += c[src_hc + dst_hc*HC];
            }

            const float inv_denom = 1.0f / (sum + epsv);
            for (int src_hc = 0; src_hc < HC; ++src_hc) {
                c[src_hc + dst_hc*HC] *= inv_denom;
            }
        }

        for (int src_hc = 0; src_hc < HC; ++src_hc) {
            float sum = 0.0f;
            for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
                sum += c[src_hc + dst_hc*HC];
            }

            const float inv_denom = 1.0f / (sum + epsv);
            for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
                c[src_hc + dst_hc*HC] *= inv_denom;
            }
        }
    }

    for (int i = 0; i < HC*HC; ++i) {
        out[2*HC + i] = c[i];
    }
}

template <typename S>
kernel void kernel_core_hc_split_weighted_sum_impl(
        constant ds4_metal_args_core_hc_split_weighted_sum & args,
        device  const char  * mixes,
        device  const float * scale,
        device  const float * base,
        device  const char  * x,
        device        char  * split,
        device        char  * dst,
        threadgroup   float * pre_shmem [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint ntg [[threads_per_threadgroup]]) {
    if ((int64_t) row >= args.n_rows || args.n_hc != 4) {
        return;
    }

    device const float * mix = (device const float *) (mixes + (uint64_t)row*args.nb_mix1);
    device       float * out = (device       float *) (split + (uint64_t)row*args.nb_split1);

    if (tid == 0) {
        const float epsv       = args.eps;
        const float pre_scale  = scale[0];
        const float post_scale = scale[1];
        const float comb_scale = scale[2];

        const float4 pre_z =
            *((device const float4 *) mix) * pre_scale +
            *((device const float4 *) base);
        const float4 pre = 1.0f / (1.0f + exp(-pre_z)) + epsv;
        *((device float4 *) out) = pre;
        pre_shmem[0] = pre.x;
        pre_shmem[1] = pre.y;
        pre_shmem[2] = pre.z;
        pre_shmem[3] = pre.w;

        const float4 post_z =
            *((device const float4 *) (mix  + 4)) * post_scale +
            *((device const float4 *) (base + 4));
        *((device float4 *) (out + 4)) = 2.0f / (1.0f + exp(-post_z));

        float4 r0 =
            *((device const float4 *) (mix  +  8)) * comb_scale +
            *((device const float4 *) (base +  8));
        float4 r1 =
            *((device const float4 *) (mix  + 12)) * comb_scale +
            *((device const float4 *) (base + 12));
        float4 r2 =
            *((device const float4 *) (mix  + 16)) * comb_scale +
            *((device const float4 *) (base + 16));
        float4 r3 =
            *((device const float4 *) (mix  + 20)) * comb_scale +
            *((device const float4 *) (base + 20));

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

        for (int iter = 1; iter < args.sinkhorn_iters; ++iter) {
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

        *((device float4 *) (out +  8)) = r0;
        *((device float4 *) (out + 12)) = r1;
        *((device float4 *) (out + 16)) = r2;
        *((device float4 *) (out + 20)) = r3;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int64_t d = tid; d < args.n_embd; d += ntg) {
        float acc = 0.0f;
        acc += (float)*((device const S *) (x + d*args.nb_x0 + 0*args.nb_x1 + (uint64_t)row*args.nb_x2)) * pre_shmem[0];
        acc += (float)*((device const S *) (x + d*args.nb_x0 + 1*args.nb_x1 + (uint64_t)row*args.nb_x2)) * pre_shmem[1];
        acc += (float)*((device const S *) (x + d*args.nb_x0 + 2*args.nb_x1 + (uint64_t)row*args.nb_x2)) * pre_shmem[2];
        acc += (float)*((device const S *) (x + d*args.nb_x0 + 3*args.nb_x1 + (uint64_t)row*args.nb_x2)) * pre_shmem[3];
        *((device float *) (dst + d*args.nb0 + (uint64_t)row*args.nb1)) = acc;
    }
}

typedef decltype(kernel_core_hc_split_weighted_sum_impl<float>) kernel_core_hc_split_weighted_sum_t;

template [[host_name("kernel_core_hc_split_weighted_sum")]] kernel kernel_core_hc_split_weighted_sum_t kernel_core_hc_split_weighted_sum_impl<float>;

template [[host_name("kernel_core_hc_split_weighted_sum_sbf16")]] kernel kernel_core_hc_split_weighted_sum_t kernel_core_hc_split_weighted_sum_impl<bfloat>;

template <typename S4>
kernel void kernel_core_hc_split_weighted_sum_norm4_impl(
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & args,
        device  const char  * mixes,
        device  const float * scale,
        device  const float * base,
        device  const char  * x,
        device        char  * split,
        device        char  * dst,
        device  const char  * norm_weight,
        device        char  * norm_dst,
        threadgroup   float * shared [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    if ((int64_t)row >= args.n_rows || args.n_hc != 4 || (args.n_embd & 3) != 0) {
        return;
    }

    const uint n_embd = uint(args.n_embd);
    const uint n4 = n_embd >> 2;
    threadgroup float4 *row_shmem = (threadgroup float4 *)shared;
    threadgroup float *pre_shmem = shared + n_embd;
    threadgroup float *sum_shmem = pre_shmem + 4;

    device const float *mix = (device const float *)(mixes + (uint64_t)row * args.nb_mix1);
    device float *out = (device float *)(split + (uint64_t)row * args.nb_split1);

    if (sgitg == 0) {
        sum_shmem[tiisg] = 0.0f;
    }

    if (tid == 0) {
        const float epsv = args.eps;
        const float pre_scale = scale[0];
        const float post_scale = scale[1];
        const float comb_scale = scale[2];

        const float4 pre_z =
            *((device const float4 *)mix) * pre_scale +
            *((device const float4 *)base);
        const float4 pre = 1.0f / (1.0f + exp(-pre_z)) + epsv;
        *((device float4 *)out) = pre;
        pre_shmem[0] = pre.x;
        pre_shmem[1] = pre.y;
        pre_shmem[2] = pre.z;
        pre_shmem[3] = pre.w;

        const float4 post_z =
            *((device const float4 *)(mix + 4)) * post_scale +
            *((device const float4 *)(base + 4));
        *((device float4 *)(out + 4)) = 2.0f / (1.0f + exp(-post_z));

        float4 r0 =
            *((device const float4 *)(mix + 8)) * comb_scale +
            *((device const float4 *)(base + 8));
        float4 r1 =
            *((device const float4 *)(mix + 12)) * comb_scale +
            *((device const float4 *)(base + 12));
        float4 r2 =
            *((device const float4 *)(mix + 16)) * comb_scale +
            *((device const float4 *)(base + 16));
        float4 r3 =
            *((device const float4 *)(mix + 20)) * comb_scale +
            *((device const float4 *)(base + 20));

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

        for (int iter = 1; iter < args.sinkhorn_iters; ++iter) {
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

        *((device float4 *)(out + 8)) = r0;
        *((device float4 *)(out + 12)) = r1;
        *((device float4 *)(out + 16)) = r2;
        *((device float4 *)(out + 20)) = r3;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sumf = 0.0f;
    for (uint i = tid; i < n4; i += ntg) {
        device const S4 *x0 = (device const S4 *)(x + 0 * args.nb_x1 + (uint64_t)row * args.nb_x2);
        device const S4 *x1 = (device const S4 *)(x + 1 * args.nb_x1 + (uint64_t)row * args.nb_x2);
        device const S4 *x2 = (device const S4 *)(x + 2 * args.nb_x1 + (uint64_t)row * args.nb_x2);
        device const S4 *x3 = (device const S4 *)(x + 3 * args.nb_x1 + (uint64_t)row * args.nb_x2);
        float4 v = 0.0f;
        v += (float4)x0[i] * pre_shmem[0];
        v += (float4)x1[i] * pre_shmem[1];
        v += (float4)x2[i] * pre_shmem[2];
        v += (float4)x3[i] * pre_shmem[3];
        row_shmem[i] = v;
        sumf += dot(v, v);
    }

    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        sum_shmem[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = sum_shmem[tiisg];
    sumf = simd_sum(sumf);
    const float norm_arg = sumf / float(n_embd) + args.norm_eps;
    const float norm_scale = args.n_rows > 1 ? 1.0f / sqrt(norm_arg) : rsqrt(norm_arg);

    device float4 *dst4 = (device float4 *)(dst + (uint64_t)row * args.nb1);
    device const float4 *w4 = (device const float4 *)norm_weight;
    device float4 *norm4 = (device float4 *)(norm_dst + (uint64_t)row * args.nb_norm1);
    for (uint i = tid; i < n4; i += ntg) {
        const float4 v = row_shmem[i];
        dst4[i] = v;
        norm4[i] = (v * norm_scale) * w4[i];
    }
}

typedef decltype(kernel_core_hc_split_weighted_sum_norm4_impl<float4>) kernel_core_hc_split_weighted_sum_norm4_t;

template [[host_name("kernel_core_hc_split_weighted_sum_norm4")]] kernel kernel_core_hc_split_weighted_sum_norm4_t kernel_core_hc_split_weighted_sum_norm4_impl<float4>;

template [[host_name("kernel_core_hc_split_weighted_sum_norm4_sbf16")]] kernel kernel_core_hc_split_weighted_sum_norm4_t kernel_core_hc_split_weighted_sum_norm4_impl<bfloat4>;

kernel void kernel_core_hc_expand(
        constant ds4_metal_args_core_hc_expand & args,
        device  const char * block_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device  const char * block_add,
        device        char * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t n_elem = args.n_embd * args.n_hc * args.n_tokens;
    if ((int64_t) gid >= n_elem) {
        return;
    }

    const int64_t d      = ((int64_t) gid) % args.n_embd;
    const int64_t tmp    = ((int64_t) gid) / args.n_embd;
    const int64_t dst_hc = tmp % args.n_hc;
    const int64_t t      = tmp / args.n_hc;

    float block_v = *((device const float *) (block_out + d*args.nb_block0 + t*args.nb_block1));
    if (args.has_add) {
        block_v += *((device const float *) (block_add + d*args.nb_add0 + t*args.nb_add1));
    }
    const float post_v  = *((device const float *) (post      + dst_hc*args.nb_post0 + t*args.nb_post1));

    float acc = block_v * post_v;
    for (int64_t src_hc = 0; src_hc < args.n_hc; ++src_hc) {
        const float comb_v = *((device const float *) (comb     + dst_hc*args.nb_comb0 + src_hc*args.nb_comb1 + t*args.nb_comb2));
        const float res_v  = *((device const float *) (residual + d*args.nb_res0 + src_hc*args.nb_res1 + t*args.nb_res2));
        acc += comb_v * res_v;
    }

    *((device float *) (dst + d*args.nb0 + dst_hc*args.nb1 + t*args.nb2)) = acc;
}

template <typename S, bool RB = false>
kernel void kernel_core_hc_expand4_impl(
        constant ds4_metal_args_core_hc_expand & args,
        device  const char * block_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device  const char * block_add,
        device        char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    if (args.n_hc != 4) {
        return;
    }

    if ((args.has_add & 2) != 0) {
        const int64_t t = (int64_t)tgpig.y;
        if (t >= args.n_tokens) return;
        threadgroup float tg_post[4];
        threadgroup float tg_comb[16];
        if (tid < 4u) {
            tg_post[tid] = *((device const float *)(post + (uint64_t)tid * args.nb_post0 + (uint64_t)t * args.nb_post1));
        }
        if (tid < 16u) {
            const uint dh = tid >> 2, sh = tid & 3u;
            tg_comb[tid] = *((device const float *)(comb + (uint64_t)dh * args.nb_comb0 +
                                                    (uint64_t)sh * args.nb_comb1 + (uint64_t)t * args.nb_comb2));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int64_t d4 = (int64_t)tgpig.x * (int64_t)ntg.x + (int64_t)tid;
        const int64_t E4 = args.n_embd >> 2;
        if (d4 >= E4) return;
        const uint64_t boff = (uint64_t)t * args.nb_block1 + (uint64_t)d4 * 16u;
        float4 bv = *((device const float4 *)(block_out + boff));
        if ((args.has_add & 1) != 0) {
            bv += *((device const float4 *)(block_add + (uint64_t)t * args.nb_add1 + (uint64_t)d4 * 16u));
        }
        if constexpr (RB) {
            bv = float4(ds4_store_value<true>(bv.x), ds4_store_value<true>(bv.y),
                        ds4_store_value<true>(bv.z), ds4_store_value<true>(bv.w));
        }
        const uint64_t roff = (uint64_t)t * args.nb_res2 + (uint64_t)d4 * (4u * sizeof(S));
        float4 r0, r1, r2, r3;
        if constexpr (metal::is_same_v<S, float>) {
            r0 = *((device const float4 *)(residual + roff));
            r1 = *((device const float4 *)(residual + roff + args.nb_res1));
            r2 = *((device const float4 *)(residual + roff + 2u * args.nb_res1));
            r3 = *((device const float4 *)(residual + roff + 3u * args.nb_res1));
        } else {
            r0 = float4(*((device const bfloat4 *)(residual + roff)));
            r1 = float4(*((device const bfloat4 *)(residual + roff + args.nb_res1)));
            r2 = float4(*((device const bfloat4 *)(residual + roff + 2u * args.nb_res1)));
            r3 = float4(*((device const bfloat4 *)(residual + roff + 3u * args.nb_res1)));
        }
        const uint64_t doff = (uint64_t)t * args.nb2 + (uint64_t)d4 * (4u * sizeof(S));
        for (uint dh = 0u; dh < 4u; dh++) {
            float4 acc = bv * tg_post[dh];
            acc = fma(float4(tg_comb[dh * 4u + 0u]), r0, acc);
            acc = fma(float4(tg_comb[dh * 4u + 1u]), r1, acc);
            acc = fma(float4(tg_comb[dh * 4u + 2u]), r2, acc);
            acc = fma(float4(tg_comb[dh * 4u + 3u]), r3, acc);
            device char *dp = dst + doff + (uint64_t)dh * args.nb1;
            if constexpr (metal::is_same_v<S, float>) {
                if constexpr (RB) {
                    acc = float4(ds4_store_value<true>(acc.x), ds4_store_value<true>(acc.y),
                                 ds4_store_value<true>(acc.z), ds4_store_value<true>(acc.w));
                }
                *((device float4 *)dp) = acc;
            } else {
                *((device bfloat4 *)dp) = bfloat4(acc);
            }
        }
        return;
    }

    const int64_t gid = (int64_t)tgpig.x * (int64_t)ntg.x + (int64_t)tid;
    const int64_t n_elem = args.n_embd * args.n_tokens;
    if (gid >= n_elem) {
        return;
    }

    const int64_t d = gid % args.n_embd;
    const int64_t t = gid / args.n_embd;

    float block_v = *((device const float *) (block_out + d*args.nb_block0 + t*args.nb_block1));
    if (args.has_add & 1) {
        block_v += *((device const float *) (block_add + d*args.nb_add0 + t*args.nb_add1));
    }
    block_v = ds4_store_value<RB>(block_v);

    const float r0 = (float)*((device const S *) (residual + d*args.nb_res0 + 0*args.nb_res1 + t*args.nb_res2));
    const float r1 = (float)*((device const S *) (residual + d*args.nb_res0 + 1*args.nb_res1 + t*args.nb_res2));
    const float r2 = (float)*((device const S *) (residual + d*args.nb_res0 + 2*args.nb_res1 + t*args.nb_res2));
    const float r3 = (float)*((device const S *) (residual + d*args.nb_res0 + 3*args.nb_res1 + t*args.nb_res2));

    for (int64_t dst_hc = 0; dst_hc < 4; ++dst_hc) {
        float acc = block_v * *((device const float *) (post + dst_hc*args.nb_post0 + t*args.nb_post1));

        acc += *((device const float *) (comb + dst_hc*args.nb_comb0 + 0*args.nb_comb1 + t*args.nb_comb2)) * r0;
        acc += *((device const float *) (comb + dst_hc*args.nb_comb0 + 1*args.nb_comb1 + t*args.nb_comb2)) * r1;
        acc += *((device const float *) (comb + dst_hc*args.nb_comb0 + 2*args.nb_comb1 + t*args.nb_comb2)) * r2;
        acc += *((device const float *) (comb + dst_hc*args.nb_comb0 + 3*args.nb_comb1 + t*args.nb_comb2)) * r3;

        *((device S *) (dst + d*args.nb0 + dst_hc*args.nb1 + t*args.nb2)) = (S)ds4_store_value<RB>(acc);
    }
}

typedef decltype(kernel_core_hc_expand4_impl<float>) kernel_core_hc_expand4_t;

template [[host_name("kernel_core_hc_expand4")]] kernel kernel_core_hc_expand4_t kernel_core_hc_expand4_impl<float>;

template [[host_name("kernel_core_hc_expand4_rbf16")]] kernel kernel_core_hc_expand4_t kernel_core_hc_expand4_impl<float, true>;

template [[host_name("kernel_core_hc_expand4_sbf16")]] kernel kernel_core_hc_expand4_t kernel_core_hc_expand4_impl<bfloat>;

template <typename S, bool RB = false>
kernel void kernel_core_hc_weighted_sum_impl(
        constant ds4_metal_args_core_hc_weighted_sum & args,
        device  const char * x,
        device  const char * weights,
        device        char * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t n_elem = args.n_embd * args.n_tokens;
    if ((int64_t) gid >= n_elem) {
        return;
    }

    const int64_t d = ((int64_t) gid) % args.n_embd;
    const int64_t t = ((int64_t) gid) / args.n_embd;

    float acc = 0.0f;
    for (int64_t h = 0; h < args.n_hc; ++h) {
        const float xv = (float)*((device const S *) (x       + d*args.nb_x0 + h*args.nb_x1 + t*args.nb_x2));
        const float wv = *((device const float *) (weights + h*args.nb_w0 + t*args.nb_w1));
        acc += xv * wv;
    }

    *((device float *) (dst + d*args.nb0 + t*args.nb1)) = ds4_store_value<RB>(acc);
}

typedef decltype(kernel_core_hc_weighted_sum_impl<float>) kernel_core_hc_weighted_sum_t;

template [[host_name("kernel_core_hc_weighted_sum")]] kernel kernel_core_hc_weighted_sum_t kernel_core_hc_weighted_sum_impl<float>;

template [[host_name("kernel_core_hc_weighted_sum_rbf16")]] kernel kernel_core_hc_weighted_sum_t kernel_core_hc_weighted_sum_impl<float, true>;

struct ds4_metal_args_hc_project_rows {
    uint32_t in_dim;
    uint32_t n_rows;
    uint32_t k_slice;
    float    eps;
};

template <typename WT, bool BF16, typename S4>
kernel void kernel_hc_project_rows_part_impl(
        constant ds4_metal_args_hc_project_rows & args,
        device const char  * x,
        device const char  * weight_bytes,
        device       float * part,
        device       float * part_sq,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tpitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint ROWS = 32, KC = 64, OUT = 24;
    threadgroup float *xs = shmem;
    threadgroup float *ws = shmem + ROWS*KC;
    device const WT *weight = (device const WT *)weight_bytes;
    const uint K = args.in_dim;
    const uint row0 = tgpig.x*ROWS;
    const uint z = tgpig.y;
    const uint k_begin = z*args.k_slice;
    const uint xr = tpitg/16u, xc4 = tpitg%16u;

    simdgroup_float8x8 acc[3] = {
        make_filled_simdgroup_matrix<float, 8>(0.0f),
        make_filled_simdgroup_matrix<float, 8>(0.0f),
        make_filled_simdgroup_matrix<float, 8>(0.0f),
    };
    float sq[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint k0 = k_begin; k0 < k_begin + args.k_slice; k0 += KC) {
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            const uint r = xr + 8u*i;
            float4 v = 0.0f;
            if (row0 + r < args.n_rows) {
                v = (float4)((device const S4 *)x + ((ulong)(row0 + r)*K + k0)/4u)[xc4];
            }
            sq[i] += dot(v, v);
            ((threadgroup float4 *)(xs + r*KC))[xc4] = v;
        }
        FOR_UNROLL (short j = 0; j < (short)(OUT*KC/128u); ++j) {
            const uint e = tpitg + 128u*j;
            const uint n = e/KC, k = e%KC;
            const WT w = weight[(ulong)n*K + k0 + k];
            ws[k*OUT + n] = BF16 ? as_type<float>((uint)as_type<ushort>(w) << 16) : (float)w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kk = 0; kk < (short)KC; kk += 8) {
            simdgroup_float8x8 a;
            simdgroup_load(a, xs + (sgitg*8u)*KC + kk, KC);
            FOR_UNROLL (short c = 0; c < 3; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, ws + kk*OUT + c*8, OUT);
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short i = 0; i < 4; ++i) {
        float s = sq[i];
        s += simd_shuffle_xor(s, 8);
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 1);
        const uint row = row0 + xr + 8u*i;
        if (xc4 == 0u && row < args.n_rows) part_sq[(ulong)z*args.n_rows + row] = s;
    }
    threadgroup float *os = shmem;
    FOR_UNROLL (short c = 0; c < 3; ++c) {
        simdgroup_store(acc[c], os + (sgitg*8u)*OUT + c*8, OUT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tpitg; e < ROWS*OUT; e += 128u) {
        const uint row = row0 + e/OUT;
        if (row < args.n_rows) part[((ulong)z*args.n_rows + row)*OUT + e%OUT] = os[e];
    }
}

typedef decltype(kernel_hc_project_rows_part_impl<half, false, float4>) kernel_hc_project_rows_part_t;

template [[host_name("kernel_hc_project_rows_part_f16")]]  kernel kernel_hc_project_rows_part_t kernel_hc_project_rows_part_impl<half, false, float4>;

template [[host_name("kernel_hc_project_rows_part_bf16")]] kernel kernel_hc_project_rows_part_t kernel_hc_project_rows_part_impl<ushort, true, float4>;

template [[host_name("kernel_hc_project_rows_part_f16_sbf16")]]  kernel kernel_hc_project_rows_part_t kernel_hc_project_rows_part_impl<half, false, bfloat4>;

template [[host_name("kernel_hc_project_rows_part_bf16_sbf16")]] kernel kernel_hc_project_rows_part_t kernel_hc_project_rows_part_impl<ushort, true, bfloat4>;

kernel void kernel_hc_project_rows_finish(
        constant ds4_metal_args_hc_project_rows & args,
        device const float * part,
        device const float * part_sq,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const uint total = args.n_rows*24u;
    if (gid >= total) return;
    const uint row = gid/24u;
    const uint slices = args.in_dim/args.k_slice;
    float d = 0.0f, s = 0.0f;
    for (uint z = 0; z < slices; ++z) {
        d += part[(ulong)z*total + gid];
        s += part_sq[(ulong)z*args.n_rows + row];
    }
    dst[gid] = d*(1.0f/sqrt(s/(float)args.in_dim + args.eps));
}

kernel void kernel_hc_repeat_rows_sbf16(
        device const float *rows     [[buffer(0)]],
        device bfloat      *out      [[buffer(1)]],
        constant uint      &n_embd   [[buffer(2)]],
        constant uint      &n_hc     [[buffer(3)]],
        constant uint      &n_tokens [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    if ((uint64_t)gid >= (uint64_t)n_embd * n_tokens) return;
    const uint d = gid % n_embd;
    const uint64_t t = gid / n_embd;
    const bfloat v = (bfloat)rows[gid];
    device bfloat *o = out + t * n_hc * n_embd + d;
    for (uint h = 0; h < n_hc; h++) o[(uint64_t)h * n_embd] = v;
}

kernel void kernel_stream_bf16_to_f32(
        device const bfloat *src [[buffer(0)]],
        device float        *dst [[buffer(1)]],
        constant uint       &n   [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = (float)src[gid];
}

static __attribute__((always_inline)) inline void ds4_hc_comb_weights4_exact(
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & args,
        device volatile const float *mix,
        device const float *scale,
        device const float *base,
        device float *out) {
    const float epsv = args.eps;
    const float comb_scale = scale[2];

    device atomic_uint *mix_bits = (device atomic_uint *)mix;
    float4 m[4];
    for (int q = 0; q < 4; ++q) {
        m[q] = float4(
            as_type<float>(atomic_load_explicit(&mix_bits[8 + 4*q + 0], memory_order_relaxed)),
            as_type<float>(atomic_load_explicit(&mix_bits[8 + 4*q + 1], memory_order_relaxed)),
            as_type<float>(atomic_load_explicit(&mix_bits[8 + 4*q + 2], memory_order_relaxed)),
            as_type<float>(atomic_load_explicit(&mix_bits[8 + 4*q + 3], memory_order_relaxed)));
    }
    float4 r0 = m[0] * comb_scale + *((device const float4 *)(base + 8));
    float4 r1 = m[1] * comb_scale + *((device const float4 *)(base + 12));
    float4 r2 = m[2] * comb_scale + *((device const float4 *)(base + 16));
    float4 r3 = m[3] * comb_scale + *((device const float4 *)(base + 20));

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

    for (int iter = 1; iter < args.sinkhorn_iters; ++iter) {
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

    *((device float4 *)(out + 8)) = r0;
    *((device float4 *)(out + 12)) = r1;
    *((device float4 *)(out + 16)) = r2;
    *((device float4 *)(out + 20)) = r3;
}

template <bool RB, bool EXPAND = true>
void core_shared_down_hc_expand4_q8_0_row(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * shared_mid,
        device        char * shared_out,
        device  const char * routed_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    constexpr short NR0 = N_R0_Q8_0;

    const int nb = mv.ne00 / QK8_0;
    const int row0 = tgpig.x * NR0;

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    device const float *y = (device const float *)(shared_mid);
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    device const block_q8_0 *ax[NR0];
    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        const uint64_t off0 = (uint64_t)(row0 + row) * mv.nb01;
        ax[row] = (device const block_q8_0 *)(weight + off0);
    }

    float sumf[NR0] = { 0.0f };
    float yl[NQ];

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL(short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL(short row = 0; row < NR0; ++row) {
            device const int8_t *qs = ax[row][ib].qs + il * NQ;

            float sumq = 0.0f;
            FOR_UNROLL(short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq * ax[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32[NR0];
    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *)shmem + NW * row;
        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        const int d = row0 + row;
        if (d >= mv.ne01) {
            continue;
        }

        const float shared_v = ds4_store_value<RB>(simd_sum(shmem_f32[row][tiisg]));
        if (tiisg == 0 && sgitg == 0) {
            *((device float *)(shared_out + (uint64_t)d * sizeof(float))) = shared_v;

            float block_v = *((device const float *)(routed_out + (uint64_t)d * hc.nb_block0));
            block_v += shared_v;
            block_v = ds4_store_value<RB>(block_v);
            if (!EXPAND) {
                *((device float *)(dst + (uint64_t)d * sizeof(float))) = block_v;
                continue;
            }

            const float r0 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 0 * hc.nb_res1));
            const float r1 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 1 * hc.nb_res1));
            const float r2 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 2 * hc.nb_res1));
            const float r3 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 3 * hc.nb_res1));

            for (int64_t dst_hc = 0; dst_hc < 4; ++dst_hc) {
                float acc = block_v * *((device const float *)(post + dst_hc * hc.nb_post0));

                acc += *((device const float *)(comb + dst_hc * hc.nb_comb0 + 0 * hc.nb_comb1)) * r0;
                acc += *((device const float *)(comb + dst_hc * hc.nb_comb0 + 1 * hc.nb_comb1)) * r1;
                acc += *((device const float *)(comb + dst_hc * hc.nb_comb0 + 2 * hc.nb_comb1)) * r2;
                acc += *((device const float *)(comb + dst_hc * hc.nb_comb0 + 3 * hc.nb_comb1)) * r3;

                *((device float *)(dst + (uint64_t)d * hc.nb0 + dst_hc * hc.nb1)) = ds4_store_value<RB>(acc);
            }
        }
    }
}

template <bool RB, bool EXPAND = true>
kernel void kernel_core_shared_down_hc_expand4_q8_0_impl(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * shared_mid,
        device        char * shared_out,
        device  const char * routed_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (hc.n_hc != 4 || hc.n_tokens != 1) {
        return;
    }
    core_shared_down_hc_expand4_q8_0_row<RB, EXPAND>(mv, hc, weight, shared_mid, shared_out, routed_out,
                                                     residual, post, comb, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_core_shared_down_hc_expand4_q8_0_impl<false>) kernel_core_shared_down_hc_expand4_q8_0_t;

template [[host_name("kernel_core_shared_down_hc_expand4_q8_0")]] kernel kernel_core_shared_down_hc_expand4_q8_0_t kernel_core_shared_down_hc_expand4_q8_0_impl<false>;
template [[host_name("kernel_core_shared_down_add_q8_0_rbf16")]] kernel kernel_core_shared_down_hc_expand4_q8_0_t kernel_core_shared_down_hc_expand4_q8_0_impl<true, false>;

kernel void kernel_core_shared_down_hc_expand4_q8_0_rows(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * shared_mid,
        device        char * shared_out,
        device  const char * routed_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (hc.n_hc != 4) {
        return;
    }
    const uint64_t t = tgpig.x;
    core_shared_down_hc_expand4_q8_0_row<false>(mv, hc, weight,
                                                shared_mid + t * (uint64_t)mv.ne00 * sizeof(float),
                                                shared_out + t * hc.nb_add1,
                                                routed_out + t * hc.nb_block1,
                                                residual + t * hc.nb_res2,
                                                post + t * hc.nb_post1,
                                                comb + t * hc.nb_comb2,
                                                dst + t * hc.nb2,
                                                shmem, uint3(tgpig.y, 0, 0), tiisg, sgitg);
}

template [[host_name("kernel_core_hc_weighted_sum_sbf16")]] kernel kernel_core_hc_weighted_sum_t kernel_core_hc_weighted_sum_impl<bfloat>;

struct ds4_metal_args_core_output_hc_weights4 {
    float post_scale;
    float eps;
};

template <bool RB>
void core_q8_hc_expand4_q8_0_row(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * input,
        device        char * block_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    constexpr short NR0 = N_R0_Q8_0;

    const int nb = mv.ne00 / QK8_0;
    const int row0 = tgpig.x * NR0;

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    device const float *y = (device const float *)(input);
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    device const block_q8_0 *ax[NR0];
    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        const uint64_t off0 = (uint64_t)(row0 + row) * mv.nb01;
        ax[row] = (device const block_q8_0 *)(weight + off0);
    }

    float sumf[NR0] = { 0.0f };
    float yl[NQ];

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
        const float4 y0 = float4(*(device const packed_float4 *)yb);
        const float4 y1 = float4(*(device const packed_float4 *)(yb + 4));
        yl[0] = y0.x; yl[1] = y0.y; yl[2] = y0.z; yl[3] = y0.w;
        yl[4] = y1.x; yl[5] = y1.y; yl[6] = y1.z; yl[7] = y1.w;
#else
        FOR_UNROLL(short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }
#endif

        FOR_UNROLL(short row = 0; row < NR0; ++row) {
            sumf[row] += core_q8_0_block_dot(&ax[row][ib], il, yl);
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32[NR0];
    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *)shmem + NW * row;
        sumf[row] = simd_sum(sumf[row]);
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        FOR_UNROLL(short row = 0; row < NR0; ++row) {
            const int d = row0 + row;
            if (d >= mv.ne01) {
                continue;
            }

            const float sv = tiisg < (ushort)NSG ? shmem_f32[row][tiisg] : 0.0f;
            const float block_v = ds4_store_value<RB>(simd_sum(sv));
            if (tiisg == 0) {
                *((device float *)(block_out + (uint64_t)d * sizeof(float))) = block_v;

                const float r0 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 0 * hc.nb_res1));
                const float r1 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 1 * hc.nb_res1));
                const float r2 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 2 * hc.nb_res1));
                const float r3 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 3 * hc.nb_res1));

                for (int64_t dst_hc = 0; dst_hc < 4; ++dst_hc) {
                    float acc = block_v * *((device const float *)(post + dst_hc * hc.nb_post0));

                    acc += *((device const float *)(comb + dst_hc * hc.nb_comb0 + 0 * hc.nb_comb1)) * r0;
                    acc += *((device const float *)(comb + dst_hc * hc.nb_comb0 + 1 * hc.nb_comb1)) * r1;
                    acc += *((device const float *)(comb + dst_hc * hc.nb_comb0 + 2 * hc.nb_comb1)) * r2;
                    acc += *((device const float *)(comb + dst_hc * hc.nb_comb0 + 3 * hc.nb_comb1)) * r3;

                    *((device float *)(dst + (uint64_t)d * hc.nb0 + dst_hc * hc.nb1)) = ds4_store_value<RB>(acc);
                }
            }
        }
    }
}

template <bool RB>
kernel void kernel_core_q8_hc_expand4_q8_0_impl(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * input,
        device        char * block_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (hc.n_hc != 4 || hc.n_tokens != 1) {
        return;
    }
    core_q8_hc_expand4_q8_0_row<RB>(mv, hc, weight, input, block_out, residual, post, comb, dst,
                                    shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_core_q8_hc_expand4_q8_0_impl<false>) kernel_core_q8_hc_expand4_q8_0_t;

template [[host_name("kernel_core_q8_hc_expand4_q8_0")]] kernel kernel_core_q8_hc_expand4_q8_0_t kernel_core_q8_hc_expand4_q8_0_impl<false>;
template [[host_name("kernel_core_q8_hc_expand4_q8_0_rbf16")]] kernel kernel_core_q8_hc_expand4_q8_0_t kernel_core_q8_hc_expand4_q8_0_impl<true>;

template <bool RB>
void core_q8_hc_expand4_q8_0_vec_hc_row(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * input,
        device        char * block_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    constexpr short NR0 = N_R0_Q8_0;

    const int nb = mv.ne00 / QK8_0;
    const int row0 = tgpig.x * NR0;

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    device const float *y = (device const float *)(input);
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    device const block_q8_0 *ax[NR0];
    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        const uint64_t off0 = (uint64_t)(row0 + row) * mv.nb01;
        ax[row] = (device const block_q8_0 *)(weight + off0);
    }

    float sumf[NR0] = { 0.0f };
    float yl[NQ];

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
        const float4 y0 = float4(*(device const packed_float4 *)yb);
        const float4 y1 = float4(*(device const packed_float4 *)(yb + 4));
        yl[0] = y0.x; yl[1] = y0.y; yl[2] = y0.z; yl[3] = y0.w;
        yl[4] = y1.x; yl[5] = y1.y; yl[6] = y1.z; yl[7] = y1.w;
#else
        FOR_UNROLL(short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }
#endif

        FOR_UNROLL(short row = 0; row < NR0; ++row) {
            sumf[row] += core_q8_0_block_dot(&ax[row][ib], il, yl);
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32[NR0];
    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *)shmem + NW * row;
        sumf[row] = simd_sum(sumf[row]);
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        FOR_UNROLL(short row = 0; row < NR0; ++row) {
            const int d = row0 + row;
            if (d >= mv.ne01) {
                continue;
            }

            const float sv = tiisg < (ushort)NSG ? shmem_f32[row][tiisg] : 0.0f;
            const float block_v = ds4_store_value<RB>(simd_sum(sv));
            if (tiisg == 0) {
                *((device float *)(block_out + (uint64_t)d * sizeof(float))) = block_v;

                const float r0 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 0 * hc.nb_res1));
                const float r1 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 1 * hc.nb_res1));
                const float r2 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 2 * hc.nb_res1));
                const float r3 = *((device const float *)(residual + (uint64_t)d * hc.nb_res0 + 3 * hc.nb_res1));

                const float4 post4 = *((device const float4 *)post);
                const float4 comb0 = *((device const float4 *)(comb + 0 * hc.nb_comb1));
                const float4 comb1 = *((device const float4 *)(comb + 1 * hc.nb_comb1));
                const float4 comb2 = *((device const float4 *)(comb + 2 * hc.nb_comb1));
                const float4 comb3 = *((device const float4 *)(comb + 3 * hc.nb_comb1));
                float4 acc = block_v * post4;
                acc += comb0 * r0;
                acc += comb1 * r1;
                acc += comb2 * r2;
                acc += comb3 * r3;
                FOR_UNROLL (short dst_hc = 0; dst_hc < 4; ++dst_hc) {
                    *((device float *)(dst + (uint64_t)d * hc.nb0 +
                                       (uint64_t)dst_hc * hc.nb1)) = ds4_store_value<RB>(acc[dst_hc]);
                }
            }
        }
    }
}

template <bool RB>
kernel void kernel_core_q8_hc_expand4_q8_0_vec_hc_impl(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * input,
        device        char * block_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (hc.n_hc != 4 || hc.n_tokens != 1) {
        return;
    }
    core_q8_hc_expand4_q8_0_vec_hc_row<RB>(mv, hc, weight, input, block_out, residual, post, comb, dst,
                                           shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_core_q8_hc_expand4_q8_0_vec_hc_impl<false>) kernel_core_q8_hc_expand4_q8_0_vec_hc_t;

template [[host_name("kernel_core_q8_hc_expand4_q8_0_vec_hc")]] kernel kernel_core_q8_hc_expand4_q8_0_vec_hc_t kernel_core_q8_hc_expand4_q8_0_vec_hc_impl<false>;
template [[host_name("kernel_core_q8_hc_expand4_q8_0_vec_hc_rbf16")]] kernel kernel_core_q8_hc_expand4_q8_0_vec_hc_t kernel_core_q8_hc_expand4_q8_0_vec_hc_impl<true>;

kernel void kernel_core_q8_hc_expand4_q8_0_rows(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * input,
        device        char * block_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (hc.n_hc != 4) {
        return;
    }
    const uint64_t t = tgpig.x;
    core_q8_hc_expand4_q8_0_row<false>(mv, hc, weight,
                                       input + t * (uint64_t)mv.ne00 * sizeof(float),
                                       block_out + t * hc.nb_block1,
                                       residual + t * hc.nb_res2,
                                       post + t * hc.nb_post1,
                                       comb + t * hc.nb_comb2,
                                       dst + t * hc.nb2,
                                       shmem, uint3(tgpig.y, 0, 0), tiisg, sgitg);
}

kernel void kernel_core_q8_hc_expand4_q8_0_vec_hc_rows(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * input,
        device        char * block_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (hc.n_hc != 4) {
        return;
    }
    const uint64_t t = tgpig.x;
    core_q8_hc_expand4_q8_0_vec_hc_row<false>(mv, hc, weight,
                                              input + t * (uint64_t)mv.ne00 * sizeof(float),
                                              block_out + t * hc.nb_block1,
                                              residual + t * hc.nb_res2,
                                              post + t * hc.nb_post1,
                                              comb + t * hc.nb_comb2,
                                              dst + t * hc.nb2,
                                              shmem, uint3(tgpig.y, 0, 0), tiisg, sgitg);
}

template<short T, short NR0 = N_R0_Q8_0, bool RB = false>
void kernel_core_q8_hc_expand4_q8_0_vec_hc_tok_impl(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * input,
        device        char * block_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = mv.ne00 / QK8_0;
    const int row0 = tgpig.x * NR0;

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    device const block_q8_0 *ax[NR0];
    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        ax[row] = (device const block_q8_0 *)(weight + (uint64_t)(row0 + row) * mv.nb01);
    }

    float sumf[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t)
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.0f;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        float q[NR0][NQ];
        float d[NR0];
        FOR_UNROLL(short row = 0; row < NR0; ++row) {
            core_q8_0_load8(ax[row][ib].qs + il * NQ, q[row]);
            d[row] = ax[row][ib].d;
        }
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device const float *yb = (device const float *)input +
                (uint64_t)t * mv.ne00 + ib * QK8_0 + il * NQ;
            float yl[NQ];
            core_f32_load8(yb, yl);
            FOR_UNROLL(short row = 0; row < NR0; ++row) {
                float sumq = 0.0f;
                FOR_UNROLL(short i = 0; i < NQ; ++i) sumq += q[row][i] * yl[i];
                sumf[t][row] += sumq * d[row];
            }
        }
    }

    threadgroup float *sh = (threadgroup float *)shmem;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) sh[(t * NR0 + row) * NW + tiisg] = 0.0f;
            sumf[t][row] = simd_sum(sumf[t][row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t)
            FOR_UNROLL (short row = 0; row < NR0; ++row)
                sh[(t * NR0 + row) * NW + sgitg] = sumf[t][row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short p = sgitg; p < T * NR0; p += NSG) {
        const short t = p / NR0;
        const short row = p % NR0;
        device char *block_t = block_out + (uint64_t)t * hc.nb_block1;
        device const char *res_t = residual + (uint64_t)t * hc.nb_res2;
        device const char *post_t = post + (uint64_t)t * hc.nb_post1;
        device const char *comb_t = comb + (uint64_t)t * hc.nb_comb2;
        device char *dst_t = dst + (uint64_t)t * hc.nb2;
        {
            const int dd = row0 + row;
            if (dd >= mv.ne01) continue;
            const float block_v = ds4_store_value<RB>(simd_sum(sh[p * NW + tiisg]));
            if (tiisg == 0) {
                *((device float *)(block_t + (uint64_t)dd * sizeof(float))) = block_v;
                const float r0 = *((device const float *)(res_t + (uint64_t)dd * hc.nb_res0 + 0 * hc.nb_res1));
                const float r1 = *((device const float *)(res_t + (uint64_t)dd * hc.nb_res0 + 1 * hc.nb_res1));
                const float r2 = *((device const float *)(res_t + (uint64_t)dd * hc.nb_res0 + 2 * hc.nb_res1));
                const float r3 = *((device const float *)(res_t + (uint64_t)dd * hc.nb_res0 + 3 * hc.nb_res1));
                const float4 post4 = *((device const float4 *)post_t);
                const float4 comb0 = *((device const float4 *)(comb_t + 0 * hc.nb_comb1));
                const float4 comb1 = *((device const float4 *)(comb_t + 1 * hc.nb_comb1));
                const float4 comb2 = *((device const float4 *)(comb_t + 2 * hc.nb_comb1));
                const float4 comb3 = *((device const float4 *)(comb_t + 3 * hc.nb_comb1));
                float4 acc = block_v * post4;
                acc += comb0 * r0;
                acc += comb1 * r1;
                acc += comb2 * r2;
                acc += comb3 * r3;
                FOR_UNROLL (short dst_hc = 0; dst_hc < 4; ++dst_hc) {
                    *((device float *)(dst_t + (uint64_t)dd * hc.nb0 +
                                       (uint64_t)dst_hc * hc.nb1)) = ds4_store_value<RB>(acc[dst_hc]);
                }
            }
        }
    }
}

#define DS4_Q8_HC_VEC_TOK(T_) DS4_Q8_HC_VEC_TOK_RB(T_, , false) DS4_Q8_HC_VEC_TOK_RB(T_, _rbf16, true)
#define DS4_Q8_HC_VEC_TOK_RB(T_, S_, RB_) \
kernel void kernel_core_q8_hc_expand4_q8_0_vec_hc_tok##T_##S_( \
        constant ds4_metal_args_mul_mv        & mv, \
        constant ds4_metal_args_core_hc_expand & hc, \
        device  const char * weight, \
        device  const char * input, \
        device        char * block_out, \
        device  const char * residual, \
        device  const char * post, \
        device  const char * comb, \
        device        char * dst, \
        threadgroup   char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_core_q8_hc_expand4_q8_0_vec_hc_tok_impl<T_, N_R0_Q8_0, RB_>(mv, hc, weight, input, block_out, \
        residual, post, comb, dst, shmem, tgpig, tiisg, sgitg); \
} \
kernel void kernel_core_q8_hc_expand4_q8_0_vec_hc_tok##T_##_r8##S_( \
        constant ds4_metal_args_mul_mv        & mv, \
        constant ds4_metal_args_core_hc_expand & hc, \
        device  const char * weight, \
        device  const char * input, \
        device        char * block_out, \
        device  const char * residual, \
        device  const char * post, \
        device  const char * comb, \
        device        char * dst, \
        threadgroup   char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_core_q8_hc_expand4_q8_0_vec_hc_tok_impl<T_, 8, RB_>(mv, hc, weight, input, block_out, \
        residual, post, comb, dst, shmem, tgpig, tiisg, sgitg); \
}

DS4_Q8_HC_VEC_TOK(2) DS4_Q8_HC_VEC_TOK(3) DS4_Q8_HC_VEC_TOK(4) DS4_Q8_HC_VEC_TOK(5)
DS4_Q8_HC_VEC_TOK(6) DS4_Q8_HC_VEC_TOK(7) DS4_Q8_HC_VEC_TOK(8)

kernel void kernel_core_output_hc_weights4(
        constant ds4_metal_args_core_output_hc_weights4 & args,
        device  const float * pre,
        device  const float * hc_scale,
        device  const float * hc_base,
        device        float * dst,
        ushort tid [[thread_position_in_threadgroup]]) {
    device volatile float *stage = (device volatile float *)dst;

    for (uint i = tid; i < 4; i += 2) {
        stage[i] = pre[i] * hc_scale[0];
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint i = tid; i < 4; i += 2) {
        stage[i] = stage[i] + hc_base[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0) {
        const float4 x = *((device volatile float4 *)stage);
        *((device volatile float4 *)stage) = 1 / (1 + exp(-x));
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0) {
        const float4 x = *((device volatile float4 *)stage);
        *((device volatile float4 *)stage) =
            args.post_scale * x + args.eps;
    }
}

struct ds4_metal_args_hc_norm_mix {
    int32_t n;
    int32_t out_dim;
    float   eps;
};

kernel void kernel_core_hc_rms_norm_mix_f16(
        constant ds4_metal_args_hc_norm_mix & args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 8;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NR0 = 2;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;
    constexpr uint  VTHREADS = 1024u;
    constexpr short VSLICES  = VTHREADS/(NSG*NW);

    const uint n  = (uint)args.n;
    const uint n4 = n >> 2;

    device const float4 *x4 = (device const float4 *)x;

    threadgroup float *norm_shmem = (threadgroup float *)shmem;
    threadgroup float *mv_shmem   = (threadgroup float *)shmem + NW;

    for (short v = 0; v < VSLICES; ++v) {
        const uint vt = (uint)(sgitg + NSG*v)*NW + tiisg;
        float sumf = 0.0f;
        for (uint i00 = vt; i00 < n4; i00 += VTHREADS) {
            sumf += dot(x4[i00], x4[i00]);
        }
        sumf = simd_sum(sumf);
        if (tiisg == 0) {
            norm_shmem[sgitg + NSG*v] = sumf;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = norm_shmem[tiisg];
    total = simd_sum(total);
    const float mean  = total/(float)args.n;
    const float scale = 1.0f/sqrt(mean + args.eps);

    const int nb = args.n/NB;
    const int r0 = tgpig.x*NR0;

    device const half4 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax4[row] = (device const half4 *)
            (weight + (uint64_t)(r0 + row)*(uint64_t)n*sizeof(half));
    }

    float sumf_mv[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        float4 yl4[NF4];
        FOR_UNROLL (short i = 0; i < NF4; ++i) {
            yl4[i] = x4[(ib*NB + il*NF)/4 + i]*scale;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const half4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), yl4[i]);
            }

            sumf_mv[row] += sumq;
        }
    }

    device float * dst_f32 = (device float *) dst;
    helper_mv_reduce_and_write<NR0>(dst_f32, sumf_mv, r0, args.out_dim,
                                    tiisg, sgitg, NSG, (threadgroup char *)mv_shmem);
}

kernel void kernel_core_hc_rms_norm_mix_f16_cluster2(
        constant ds4_metal_args_hc_norm_mix & args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG_CLUSTER = 8;
    constexpr short NCLUSTER = 2;
    constexpr short NSG_TOTAL = NSG_CLUSTER * NCLUSTER;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NR0 = 2;
    constexpr short NB = 32;
    constexpr short NF = 16;
    constexpr short NF4 = NF/4;
    constexpr uint VTHREADS = 1024u;
    constexpr short VSLICES = VTHREADS/(NSG_TOTAL*NW);

    const uint n = (uint)args.n;
    const uint n4 = n >> 2;
    device const float4 *x4 = (device const float4 *)x;
    threadgroup float *norm_shmem = (threadgroup float *)shmem;
    threadgroup float *mv_shmem = norm_shmem + NW;

    for (short v = 0; v < VSLICES; ++v) {
        const uint vt = (uint)(sgitg + NSG_TOTAL*v)*NW + tiisg;
        float sumf = 0.0f;
        for (uint i00 = vt; i00 < n4; i00 += VTHREADS) {
            sumf += dot(x4[i00], x4[i00]);
        }
        sumf = simd_sum(sumf);
        if (tiisg == 0) {
            norm_shmem[sgitg + NSG_TOTAL*v] = sumf;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = norm_shmem[tiisg];
    total = simd_sum(total);
    const float mean = total/(float)args.n;
    const float scale = 1.0f/sqrt(mean + args.eps);

    const short cluster = sgitg / NSG_CLUSTER;
    const short local_sg = sgitg - cluster*NSG_CLUSTER;
    const int nb = args.n/NB;
    const int r0 = (int)tgpig.x*(NCLUSTER*NR0) + cluster*NR0;

    device const half4 *ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax4[row] = (device const half4 *)
            (weight + (uint64_t)(r0 + row)*(uint64_t)n*sizeof(half));
    }

    float sumf_mv[NR0] = { 0.f };
    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = local_sg*NF + ix;
    for (int ib = ib0; ib < nb; ib += NSG_CLUSTER*NF) {
        float4 yl4[NF4];
        FOR_UNROLL (short i = 0; i < NF4; ++i) {
            yl4[i] = x4[(ib*NB + il*NF)/4 + i]*scale;
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const half4 *xb4 = ax4[row] + (ib*NB + il*NF)/4;
            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), yl4[i]);
            }
            sumf_mv[row] += sumq;
        }
    }

    threadgroup float *cluster_shmem[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        cluster_shmem[row] = mv_shmem +
            ((uint)cluster*NR0 + row)*NW;
        if (local_sg == 0) {
            cluster_shmem[row][tiisg] = 0.0f;
        }
        sumf_mv[row] = simd_sum(sumf_mv[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            cluster_shmem[row][local_sg] = sumf_mv[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *mixes_f32 = (device float *)dst;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(cluster_shmem[row][tiisg]);
        if (tiisg == 0 && local_sg == 0 && r0 + row < args.out_dim) {
            mixes_f32[r0 + row] = tot;
        }
    }
}

template <typename XF4>
static __attribute__((noinline)) float ds4_hc_seam_sq_partial(XF4 x4, uint vt, uint n4) {
    float sumf = 0.0f;
    for (uint i00 = vt; i00 < n4; i00 += 1024u) {
        sumf += dot(x4[i00], x4[i00]);
    }
    return sumf;
}

static __attribute__((noinline)) float ds4_hc_seam_rms_scale(float total, int n, float eps) {
    const float mean = total/(float)n;
    return 1.0f/sqrt(mean + eps);
}

template <typename XF4, typename W4>
static __attribute__((noinline)) float2 ds4_hc_seam_mix_partial(XF4 x4, device const W4 *a0, device const W4 *a1,
                                                                float scale, int ib0, int nb, short il) {
    constexpr short NB = 32;
    constexpr short NF = 16;
    constexpr short NF4 = NF/4;
    constexpr short NSG_CLUSTER = 8;
    float s0 = 0.f, s1 = 0.f;
    for (int ib = ib0; ib < nb; ib += NSG_CLUSTER*NF) {
        float4 yl4[NF4];
        FOR_UNROLL (short i = 0; i < NF4; ++i) {
            yl4[i] = x4[(ib*NB + il*NF)/4 + i]*scale;
        }
        device const W4 *xb0 = a0 + (ib*NB + il*NF)/4;
        float sumq0 = 0.f;
        FOR_UNROLL (short i = 0; i < NF4; ++i) {
            sumq0 += dot(float4(xb0[i]), yl4[i]);
        }
        s0 += sumq0;
        device const W4 *xb1 = a1 + (ib*NB + il*NF)/4;
        float sumq1 = 0.f;
        FOR_UNROLL (short i = 0; i < NF4; ++i) {
            sumq1 += dot(float4(xb1[i]), yl4[i]);
        }
        s1 += sumq1;
    }
    return float2(s0, s1);
}

template <typename XC, typename XF4, bool PREV = false, int PART = 0,
          typename XS = device const float *, typename W4 = half4>
static inline void ds4_hc_rms_norm_mix_cluster2_pre_norm_body(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        XC x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        device const float * pre_prev,
        threadgroup  char  * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr short NSG_CLUSTER = 8;
    constexpr short NCLUSTER = 2;
    constexpr short NSG_TOTAL = NSG_CLUSTER * NCLUSTER;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NR0 = 2;
    constexpr short NB = 32;
    constexpr short NF = 16;
    constexpr short NF4 = NF/4;
    constexpr uint VTHREADS = 1024u;
    constexpr short VSLICES = VTHREADS/(NSG_TOTAL*NW);

    const uint n = (uint)args.n;
    const uint n4 = n >> 2;
    XF4 x4 = (XF4)x;
    threadgroup float *norm_shmem = (threadgroup float *)shmem;
    threadgroup float *mv_shmem = norm_shmem + NW;
    device volatile float *mixes_f32 =
        (device volatile float *)dst;

    if (PART != 1) {
    for (short v = 0; v < VSLICES; ++v) {
        const uint vt = (uint)(sgitg + NSG_TOTAL*v)*NW + tiisg;
        float sumf = ds4_hc_seam_sq_partial<XF4>(x4, vt, n4);
        sumf = simd_sum(sumf);
        if (tiisg == 0) {
            norm_shmem[sgitg + NSG_TOTAL*v] = sumf;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = norm_shmem[tiisg];
    total = simd_sum(total);
    const float scale = ds4_hc_seam_rms_scale(total, args.n, args.eps);

    const short cluster = sgitg / NSG_CLUSTER;
    const short local_sg = sgitg - cluster*NSG_CLUSTER;
    const int nb = args.n/NB;
    const int r0 = (int)tgpig.x*(NCLUSTER*NR0) + cluster*NR0;

    device const W4 *ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax4[row] = (device const W4 *)
            (weight + (uint64_t)(r0 + row)*(uint64_t)n*(sizeof(W4)/4));
    }

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = local_sg*NF + ix;
    const float2 mv2 = ds4_hc_seam_mix_partial<XF4, W4>(x4, ax4[0], ax4[1], scale, ib0, nb, il);
    float sumf_mv[NR0] = { mv2.x, mv2.y };

    threadgroup float *cluster_shmem[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        cluster_shmem[row] = mv_shmem +
            ((uint)cluster*NR0 + row)*NW;
        if (local_sg == 0) {
            cluster_shmem[row][tiisg] = 0.0f;
        }
        sumf_mv[row] = simd_sum(sumf_mv[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            cluster_shmem[row][local_sg] = sumf_mv[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint *mix_store = (device atomic_uint *)dst;
    if (local_sg == 0) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(cluster_shmem[row][tiisg]);
            if (tiisg == 0 && r0 + row < args.out_dim) {
                atomic_store_explicit(&mix_store[r0 + row], as_type<uint>(tot),
                                      memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    }
    const uint tid = (uint)sgitg * (uint)NW + (uint)tiisg;
    threadgroup float *pre_shmem = norm_shmem + 32u + 4u*NW;
    threadgroup float *sum_shmem = pre_shmem + 4;

    if (PREV && tgpig.x == 0) {
        device float *out = (device float *)split;
        if (tid == 0) {
            if (PART != 1) {
                const float4 pre_z =
                    *((device volatile const float4 *)mixes_f32) * hc_scale[0] +
                    *((device const float4 *)hc_base);
                *((device float4 *)out) = ds4_hc_sigmoid(pre_z) + split_args.eps;
            }
            pre_shmem[0] = pre_prev[0];
            pre_shmem[1] = pre_prev[1];
            pre_shmem[2] = pre_prev[2];
            pre_shmem[3] = pre_prev[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (PART != 2) {

        const uint n_embd = uint(split_args.n_embd);
        const uint n4c = n_embd >> 2;
        XS xs = (XS)x;
        device float *cd = (device float *)collapse_dst;
        device float4 *norm4 = (device float4 *)norm_dst;
        device const float4 *w4 = (device const float4 *)norm_weight;
        float vsum[2] = { 0.0f, 0.0f };
        FOR_UNROLL (short v = 0; v < 2; ++v) {
            for (uint e = tid + 512u * (uint)v; e < n4c; e += 1024u) {
                float4 c;
                FOR_UNROLL (short k = 0; k < 4; ++k) {
                    const uint d = 4u * e + (uint)k;
                    float acc = 0.0f;
                    for (int64_t h = 0; h < split_args.n_hc; ++h) {
                        const float xv = xs[d + (uint64_t)h * n_embd];
                        const float wv = pre_shmem[h];
                        acc += xv * wv;
                    }
                    c[k] = ds4_round_bf16(acc);
                }
                *((device float4 *)(cd + 4u * e)) = c;
                vsum[v] += dot(c, c);
            }
        }
        const float sum0 = simd_sum(vsum[0]);
        const float sum1 = simd_sum(vsum[1]);
        if (tiisg == 0) {
            sum_shmem[sgitg] = sum0;
            sum_shmem[sgitg + 16] = sum1;
        }
        threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
        float sumf = sum_shmem[tiisg];
        sumf = simd_sum(sumf);
        const float mean = sumf/(float)n_embd;
        const float scale = 1.0f/sqrt(mean + split_args.norm_eps);
        for (uint e = tid; e < n4c; e += 512u) {
            const float4 c = *((device const float4 *)(cd + 4u * e));
            norm4[e] = ds4_store_value<true>((c*scale)*w4[e]);
        }
        }
        if (PART == 1) return;
    } else if (tgpig.x == 0) {
        device float *out = (device float *)split;
        if (tid == 0) {
            const float4 pre_z =
                *((device volatile const float4 *)mixes_f32) * hc_scale[0] +
                *((device const float4 *)hc_base);
            const float4 pre =
                1.0f / (1.0f + exp(-pre_z)) + split_args.eps;
            *((device float4 *)out) = pre;
            pre_shmem[0] = pre.x;
            pre_shmem[1] = pre.y;
            pre_shmem[2] = pre.z;
            pre_shmem[3] = pre.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n4_collapse = uint(split_args.n_embd) >> 2;
        const uint i0 = tid;
        const uint i1 = tid + 512u;
        XF4 x0 = (XF4)(x + 0 * split_args.nb_x1);
        XF4 x1 = (XF4)(x + 1 * split_args.nb_x1);
        XF4 x2 = (XF4)(x + 2 * split_args.nb_x1);
        XF4 x3 = (XF4)(x + 3 * split_args.nb_x1);

        float4 v0 = 0.0f;
        v0 += x0[i0] * pre_shmem[0];
        v0 += x1[i0] * pre_shmem[1];
        v0 += x2[i0] * pre_shmem[2];
        v0 += x3[i0] * pre_shmem[3];
        float sum0 = simd_sum(dot(v0, v0));

        float4 v1 = 0.0f;
        if (i1 < n4_collapse) {
            v1 += x0[i1] * pre_shmem[0];
            v1 += x1[i1] * pre_shmem[1];
            v1 += x2[i1] * pre_shmem[2];
            v1 += x3[i1] * pre_shmem[3];
        }
        float sum1 = simd_sum(dot(v1, v1));
        if (tiisg == 0) {
            sum_shmem[sgitg] = sum0;
            sum_shmem[sgitg + 16] = sum1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sumf = sum_shmem[tiisg];
        sumf = simd_sum(sumf);
        const float norm_arg =
            sumf / float(split_args.n_embd) + split_args.norm_eps;
        const float norm_scale = rsqrt(norm_arg);
        device float4 *dst4 = (device float4 *)collapse_dst;
        device const float4 *w4 = (device const float4 *)norm_weight;
        device float4 *norm4 = (device float4 *)norm_dst;
        dst4[i0] = v0;
        norm4[i0] = (v0 * norm_scale) * w4[i0];
        if (i1 < n4_collapse) {
            dst4[i1] = v1;
            norm4[i1] = (v1 * norm_scale) * w4[i1];
        }
    } else if (tgpig.x == 1 && tid == 0) {
        device float *out = (device float *)split;
        const float4 post_z =
            *((device volatile const float4 *)(mixes_f32 + 4)) * hc_scale[1] +
            *((device const float4 *)(hc_base + 4));
        *((device float4 *)(out + 4)) = PREV ? ds4_hc_twice_sigmoid(post_z)
                                             : 2.0f / (1.0f + exp(-post_z));
    }

    atomic_thread_fence(mem_flags::mem_device,
                        memory_order_seq_cst,
                        thread_scope_device);
    if (tgpig.x < 2 || tid != 0) {
        return;
    }

    const uint old = atomic_fetch_add_explicit(
        completion, 1u, memory_order_relaxed);
    if (old + 1u != 4u) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device,
                        memory_order_seq_cst,
                        thread_scope_device);
    ds4_hc_comb_weights4_exact(
        split_args, mixes_f32, hc_scale, hc_base,
        (device float *)split);
    atomic_thread_fence(mem_flags::mem_device,
                        memory_order_seq_cst,
                        thread_scope_device);
    atomic_store_explicit(completion, 0u, memory_order_relaxed);
}

kernel void kernel_core_hc_rms_norm_mix_f16_cluster2_pre_norm(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    ds4_hc_rms_norm_mix_cluster2_pre_norm_body<device const char *, device const float4 *>(
        args, split_args, x, weight, dst, hc_scale, hc_base, split, collapse_dst, norm_weight, norm_dst, completion, nullptr, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_core_hc_rms_norm_mix_f16_cluster2_prev_pre_rbf16(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        device const float * pre_prev,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    ds4_hc_rms_norm_mix_cluster2_pre_norm_body<device const char *, device const float4 *, true>(
        args, split_args, x, weight, dst, hc_scale, hc_base, split, collapse_dst, norm_weight, norm_dst,
        completion, pre_prev, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_core_hc_rms_norm_mix_f16_cluster2_prev_pre_rbf16_rows(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        device const float * pre_prev,
        constant uint      & pre_stride,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const ulong row = tgpig.y;
    ds4_hc_rms_norm_mix_cluster2_pre_norm_body<device const char *, device const float4 *, true>(
        args, split_args, x + row * split_args.nb_x2, weight, dst + row * split_args.nb_mix1, hc_scale, hc_base,
        split + row * split_args.nb_split1, collapse_dst + row * split_args.nb1, norm_weight,
        norm_dst + row * split_args.nb_norm1, completion + row, pre_prev + row * pre_stride,
        shmem, uint3(tgpig.x, 0u, 0u), tiisg, sgitg);
}

kernel void kernel_core_hc_rms_norm_mix_f32_cluster2_prev_pre_rbf16(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        device const float * pre_prev,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    ds4_hc_rms_norm_mix_cluster2_pre_norm_body<device const char *, device const float4 *, true, 0,
                                               device const float *, float4>(
        args, split_args, x, weight, dst, hc_scale, hc_base, split, collapse_dst, norm_weight, norm_dst,
        completion, pre_prev, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_core_hc_rms_norm_mix_f32_cluster2_prev_pre_rbf16_rows(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        device const float * pre_prev,
        constant uint      & pre_stride,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const ulong row = tgpig.y;
    ds4_hc_rms_norm_mix_cluster2_pre_norm_body<device const char *, device const float4 *, true, 0,
                                               device const float *, float4>(
        args, split_args, x + row * split_args.nb_x2, weight, dst + row * split_args.nb_mix1, hc_scale, hc_base,
        split + row * split_args.nb_split1, collapse_dst + row * split_args.nb1, norm_weight,
        norm_dst + row * split_args.nb_norm1, completion + row, pre_prev + row * pre_stride,
        shmem, uint3(tgpig.x, 0u, 0u), tiisg, sgitg);
}

kernel void kernel_core_hc_prev_pre_collapse_rbf16(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        device const float * pre_prev,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    ds4_hc_rms_norm_mix_cluster2_pre_norm_body<device const char *, device const float4 *, true, 1>(
        args, split_args, x, weight, dst, hc_scale, hc_base, split, collapse_dst, norm_weight, norm_dst,
        completion, pre_prev, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_core_hc_rms_norm_mix_f16_cluster2_prev_split(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        device const float * pre_prev,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    ds4_hc_rms_norm_mix_cluster2_pre_norm_body<device const char *, device const float4 *, true, 2>(
        args, split_args, x, weight, dst, hc_scale, hc_base, split, collapse_dst, norm_weight, norm_dst,
        completion, pre_prev, shmem, tgpig, tiisg, sgitg);
}

template <typename XF4, typename W4>
static inline void ds4_hc_prev_mix_split_folded(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device atomic_uint * completion,
        threadgroup  char  * shmem,
        uint   tgx,
        ushort tiisg,
        ushort sgitg,
        short  nsg) {
    constexpr short NSG_CLUSTER = 8;
    constexpr short NCLUSTER = 2;
    constexpr short NSG_TOTAL = NSG_CLUSTER * NCLUSTER;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NR0 = 2;
    constexpr short NB = 32;
    constexpr short NF = 16;
    constexpr short VSLICES = 1024/(NSG_TOTAL*NW);

    const uint n = (uint)args.n;
    const uint n4 = n >> 2;
    XF4 x4 = (XF4)x;
    threadgroup float *norm_shmem = (threadgroup float *)shmem;
    threadgroup float *mv_shmem = norm_shmem + NW;
    device volatile float *mixes_f32 = (device volatile float *)dst;

    for (short e = (short)sgitg; e < NSG_TOTAL; e += nsg) {
        for (short v = 0; v < VSLICES; ++v) {
            const uint vt = (uint)(e + NSG_TOTAL*v)*NW + tiisg;
            float sumf = ds4_hc_seam_sq_partial<XF4>(x4, vt, n4);
            sumf = simd_sum(sumf);
            if (tiisg == 0) {
                norm_shmem[e + NSG_TOTAL*v] = sumf;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = norm_shmem[tiisg];
    total = simd_sum(total);
    const float scale = ds4_hc_seam_rms_scale(total, args.n, args.eps);

    const int nb = args.n/NB;
    float part[NSG_TOTAL][NR0];
    for (short e = (short)sgitg; e < NSG_TOTAL; e += nsg) {
        const short cluster = e / NSG_CLUSTER;
        const short local_sg = e - cluster*NSG_CLUSTER;
        const int r0 = (int)tgx*(NCLUSTER*NR0) + cluster*NR0;
        device const W4 *a0 = (device const W4 *)(weight + (uint64_t)(r0 + 0)*(uint64_t)n*(sizeof(W4)/4));
        device const W4 *a1 = (device const W4 *)(weight + (uint64_t)(r0 + 1)*(uint64_t)n*(sizeof(W4)/4));
        const short ix = tiisg/(NW/NF);
        const short il = tiisg%(NW/NF);
        const int ib0 = local_sg*NF + ix;
        const float2 mv2 = ds4_hc_seam_mix_partial<XF4, W4>(x4, a0, a1, scale, ib0, nb, il);
        if (local_sg == 0) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                mv_shmem[((uint)cluster*NR0 + row)*NW + tiisg] = 0.0f;
            }
        }
        part[e][0] = simd_sum(mv2.x);
        part[e][1] = simd_sum(mv2.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short e = (short)sgitg; e < NSG_TOTAL; e += nsg) {
        const short cluster = e / NSG_CLUSTER;
        const short local_sg = e - cluster*NSG_CLUSTER;
        if (tiisg == 0) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                mv_shmem[((uint)cluster*NR0 + row)*NW + local_sg] = part[e][row];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint *mix_store = (device atomic_uint *)dst;
    for (short e = (short)sgitg; e < NSG_TOTAL; e += nsg) {
        const short cluster = e / NSG_CLUSTER;
        if (e - cluster*NSG_CLUSTER != 0) continue;
        const int r0 = (int)tgx*(NCLUSTER*NR0) + cluster*NR0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(mv_shmem[((uint)cluster*NR0 + row)*NW + tiisg]);
            if (tiisg == 0 && r0 + row < args.out_dim) {
                atomic_store_explicit(&mix_store[r0 + row], as_type<uint>(tot),
                                      memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);

    const bool lead = sgitg == 0 && tiisg == 0;
    device float *out = (device float *)split;
    if (tgx == 0) {
        if (lead) {
            const float4 pre_z =
                *((device volatile const float4 *)mixes_f32) * hc_scale[0] +
                *((device const float4 *)hc_base);
            *((device float4 *)out) = ds4_hc_sigmoid(pre_z) + split_args.eps;
        }
    } else if (tgx == 1 && lead) {
        const float4 post_z =
            *((device volatile const float4 *)(mixes_f32 + 4)) * hc_scale[1] +
            *((device const float4 *)(hc_base + 4));
        *((device float4 *)(out + 4)) = ds4_hc_twice_sigmoid(post_z);
    }
    atomic_thread_fence(mem_flags::mem_device,
                        memory_order_seq_cst,
                        thread_scope_device);
    if (tgx < 2 || !lead) {
        return;
    }
    const uint old = atomic_fetch_add_explicit(completion, 1u, memory_order_relaxed);
    if (old + 1u != 4u) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device,
                        memory_order_seq_cst,
                        thread_scope_device);
    ds4_hc_comb_weights4_exact(split_args, mixes_f32, hc_scale, hc_base, (device float *)split);
    atomic_thread_fence(mem_flags::mem_device,
                        memory_order_seq_cst,
                        thread_scope_device);
    atomic_store_explicit(completion, 0u, memory_order_relaxed);
}

[[host_name("kernel_mul_mv_q8_0_f32_rbf16_seam_mix")]]
kernel void kernel_mul_mv_q8_0_f32_rbf16_seam_mix(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_hc_norm_mix & mix_args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * x,
        device const char  * mix_weight,
        device       char  * mix_dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device atomic_uint * completion,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (tgpig.x < 6u) {
        ds4_hc_prev_mix_split_folded<device const float4 *, half4>(mix_args, split_args, x, mix_weight, mix_dst,
            hc_scale, hc_base, split, completion, shmem, tgpig.x, tiisg, sgitg, FC_mul_mv_nsg);
        return;
    }
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true>(
        args, src0, src1, dst, shmem, uint3(tgpig.x - 6u, tgpig.y, tgpig.z), tiisg, sgitg);
}

kernel void kernel_core_hc_expand4_rms_norm_mix_f16_cluster2_pre_norm(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        constant ds4_metal_args_core_hc_expand & ex,
        constant uint & barrier_target,
        coherent(device) device char * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        device atomic_uint * barrier,
        device const char  * block_out,
        device const char  * block_add,
        device const char  * residual_prev,
        device const char  * post,
        device const char  * comb,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tgpg  [[threadgroups_per_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    if (ex.n_hc == 4 && ex.n_tokens == 1) {
        const uint nthreads = tgpg.x * 512u;
        for (uint d = tgpig.x * 512u + (uint)tiitg; d < (uint)ex.n_embd; d += nthreads) {
            float block_v = *((device const float *)(block_out + d*ex.nb_block0));
            if (ex.has_add) {
                block_v += *((device const float *)(block_add + d*ex.nb_add0));
            }
            const float r0 = *((device const float *)(residual_prev + d*ex.nb_res0 + 0*ex.nb_res1));
            const float r1 = *((device const float *)(residual_prev + d*ex.nb_res0 + 1*ex.nb_res1));
            const float r2 = *((device const float *)(residual_prev + d*ex.nb_res0 + 2*ex.nb_res1));
            const float r3 = *((device const float *)(residual_prev + d*ex.nb_res0 + 3*ex.nb_res1));
            for (int64_t dst_hc = 0; dst_hc < 4; ++dst_hc) {
                float acc = block_v * *((device const float *)(post + dst_hc*ex.nb_post0));
                acc += *((device const float *)(comb + dst_hc*ex.nb_comb0 + 0*ex.nb_comb1)) * r0;
                acc += *((device const float *)(comb + dst_hc*ex.nb_comb0 + 1*ex.nb_comb1)) * r1;
                acc += *((device const float *)(comb + dst_hc*ex.nb_comb0 + 2*ex.nb_comb1)) * r2;
                acc += *((device const float *)(comb + dst_hc*ex.nb_comb0 + 3*ex.nb_comb1)) * r3;
                *((coherent(device) device float *)(x + d*ex.nb0 + dst_hc*ex.nb1)) = acc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    if (tiitg == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        atomic_fetch_add_explicit(barrier, 1u, memory_order_relaxed);
        uint spins = 0u;
        while (atomic_load_explicit(barrier, memory_order_relaxed) < barrier_target) {
            if (++spins > 100000000u) break;
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    ds4_hc_rms_norm_mix_cluster2_pre_norm_body<coherent(device) device const char *, coherent(device) device const float4 *>(
        args, split_args, x, weight, dst, hc_scale, hc_base, split, collapse_dst, norm_weight, norm_dst, completion, nullptr, shmem, tgpig, tiisg, sgitg);
}

static __attribute__((noinline)) float ds4_v_expand_sum(float block_v, float p, float c0, float c1, float c2, float c3,
                                                        float r0, float r1, float r2, float r3) {
    float acc = block_v * p;
    acc += c0 * r0;
    acc += c1 * r1;
    acc += c2 * r2;
    acc += c3 * r3;
    return acc;
}

kernel void kernel_core_hc_expand4_rms_norm_mix_f16_cluster2_prev_pre_rbf16(
        constant ds4_metal_args_hc_norm_mix & args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        constant ds4_metal_args_core_hc_expand & ex,
        constant uint & barrier_target,
        coherent(device) device char * x,
        device const char  * weight,
        device       char  * dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device       char  * collapse_dst,
        device const char  * norm_weight,
        device       char  * norm_dst,
        device atomic_uint * completion,
        device atomic_uint * barrier,
        device const char  * block_out,
        device const char  * block_add,
        device const char  * residual_prev,
        device const char  * post,
        device const char  * comb,
        device const float * pre_prev,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tgpg  [[threadgroups_per_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    if (ex.n_hc == 4 && ex.n_tokens == 1) {
        const uint nthreads = tgpg.x * 512u;
        for (uint d = tgpig.x * 512u + (uint)tiitg; d < (uint)ex.n_embd; d += nthreads) {
            float block_v = *((device const float *)(block_out + d*ex.nb_block0));
            if (ex.has_add) {
                block_v += *((device const float *)(block_add + d*ex.nb_add0));
            }
            block_v = ds4_store_value<true>(block_v);
            const float r0 = *((device const float *)(residual_prev + d*ex.nb_res0 + 0*ex.nb_res1));
            const float r1 = *((device const float *)(residual_prev + d*ex.nb_res0 + 1*ex.nb_res1));
            const float r2 = *((device const float *)(residual_prev + d*ex.nb_res0 + 2*ex.nb_res1));
            const float r3 = *((device const float *)(residual_prev + d*ex.nb_res0 + 3*ex.nb_res1));
            for (int64_t dst_hc = 0; dst_hc < 4; ++dst_hc) {
                const float acc = ds4_v_expand_sum(block_v, *((device const float *)(post + dst_hc*ex.nb_post0)), *((device const float *)(comb + dst_hc*ex.nb_comb0 + 0*ex.nb_comb1)), *((device const float *)(comb + dst_hc*ex.nb_comb0 + 1*ex.nb_comb1)), *((device const float *)(comb + dst_hc*ex.nb_comb0 + 2*ex.nb_comb1)), *((device const float *)(comb + dst_hc*ex.nb_comb0 + 3*ex.nb_comb1)), r0, r1, r2, r3);
                *((coherent(device) device float *)(x + d*ex.nb0 + dst_hc*ex.nb1)) = ds4_store_value<true>(acc);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    if (tiitg == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        atomic_fetch_add_explicit(barrier, 1u, memory_order_relaxed);
        uint spins = 0u;
        while (atomic_load_explicit(barrier, memory_order_relaxed) < barrier_target) {
            if (++spins > 100000000u) break;
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    ds4_hc_rms_norm_mix_cluster2_pre_norm_body<coherent(device) device const char *, coherent(device) device const float4 *,
                                               true, 0, coherent(device) device const float *>(
        args, split_args, x, weight, dst, hc_scale, hc_base, split, collapse_dst, norm_weight, norm_dst, completion,
        pre_prev, shmem, tgpig, tiisg, sgitg);
}

template<short T>
void kernel_core_shared_down_hc_expand4_q8_0_tok_impl(
        constant ds4_metal_args_mul_mv        & mv,
        constant ds4_metal_args_core_hc_expand & hc,
        device  const char * weight,
        device  const char * shared_mid,
        device        char * shared_out,
        device  const char * routed_out,
        device  const char * residual,
        device  const char * post,
        device  const char * comb,
        device        char * dst,
        threadgroup   char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    constexpr short NR0 = N_R0_Q8_0;

    const int nb = mv.ne00 / QK8_0;
    const int row0 = tgpig.x * NR0;

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    device const block_q8_0 *ax[NR0];
    FOR_UNROLL(short row = 0; row < NR0; ++row) {
        ax[row] = (device const block_q8_0 *)(weight + (uint64_t)(row0 + row) * mv.nb01);
    }

    float sumf[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t)
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.0f;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        float q[NR0][NQ];
        float d[NR0];
        FOR_UNROLL(short row = 0; row < NR0; ++row) {
            device const int8_t *qs = ax[row][ib].qs + il * NQ;
            FOR_UNROLL(short i = 0; i < NQ; ++i) q[row][i] = qs[i];
            d[row] = ax[row][ib].d;
        }
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device const float *yb = (device const float *)shared_mid +
                (uint64_t)t * mv.ne00 + ib * QK8_0 + il * NQ;
            float yl[NQ];
            FOR_UNROLL(short i = 0; i < NQ; ++i) yl[i] = yb[i];
            FOR_UNROLL(short row = 0; row < NR0; ++row) {
                float sumq = 0.0f;
                FOR_UNROLL(short i = 0; i < NQ; ++i) sumq += q[row][i] * yl[i];
                sumf[t][row] += sumq * d[row];
            }
        }
    }

    threadgroup float *sh = (threadgroup float *)shmem;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) sh[(t * NR0 + row) * NW + tiisg] = 0.0f;
            sumf[t][row] = simd_sum(sumf[t][row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t)
            FOR_UNROLL (short row = 0; row < NR0; ++row)
                sh[(t * NR0 + row) * NW + sgitg] = sumf[t][row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short p = sgitg; p < T * NR0; p += NSG) {
        const short t = p / NR0;
        const short row = p % NR0;
        device char *shared_t = shared_out + (uint64_t)t * hc.nb_add1;
        device const char *routed_t = routed_out + (uint64_t)t * hc.nb_block1;
        device const char *res_t = residual + (uint64_t)t * hc.nb_res2;
        device const char *post_t = post + (uint64_t)t * hc.nb_post1;
        device const char *comb_t = comb + (uint64_t)t * hc.nb_comb2;
        device char *dst_t = dst + (uint64_t)t * hc.nb2;
        {
            const int dd = row0 + row;
            if (dd >= mv.ne01) continue;
            const float shared_v = simd_sum(sh[p * NW + tiisg]);
            if (tiisg == 0) {
                *((device float *)(shared_t + (uint64_t)dd * sizeof(float))) = shared_v;

                float block_v = *((device const float *)(routed_t + (uint64_t)dd * hc.nb_block0));
                block_v += shared_v;

                const float r0 = *((device const float *)(res_t + (uint64_t)dd * hc.nb_res0 + 0 * hc.nb_res1));
                const float r1 = *((device const float *)(res_t + (uint64_t)dd * hc.nb_res0 + 1 * hc.nb_res1));
                const float r2 = *((device const float *)(res_t + (uint64_t)dd * hc.nb_res0 + 2 * hc.nb_res1));
                const float r3 = *((device const float *)(res_t + (uint64_t)dd * hc.nb_res0 + 3 * hc.nb_res1));

                for (int64_t dst_hc = 0; dst_hc < 4; ++dst_hc) {
                    float acc = block_v * *((device const float *)(post_t + dst_hc * hc.nb_post0));

                    acc += *((device const float *)(comb_t + dst_hc * hc.nb_comb0 + 0 * hc.nb_comb1)) * r0;
                    acc += *((device const float *)(comb_t + dst_hc * hc.nb_comb0 + 1 * hc.nb_comb1)) * r1;
                    acc += *((device const float *)(comb_t + dst_hc * hc.nb_comb0 + 2 * hc.nb_comb1)) * r2;
                    acc += *((device const float *)(comb_t + dst_hc * hc.nb_comb0 + 3 * hc.nb_comb1)) * r3;

                    *((device float *)(dst_t + (uint64_t)dd * hc.nb0 + dst_hc * hc.nb1)) = acc;
                }
            }
        }
    }
}

#define DS4_SHARED_DOWN_HC_TOK(T_) \
kernel void kernel_core_shared_down_hc_expand4_q8_0_tok##T_( \
        constant ds4_metal_args_mul_mv        & mv, \
        constant ds4_metal_args_core_hc_expand & hc, \
        device  const char * weight, \
        device  const char * shared_mid, \
        device        char * shared_out, \
        device  const char * routed_out, \
        device  const char * residual, \
        device  const char * post, \
        device  const char * comb, \
        device        char * dst, \
        threadgroup   char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_core_shared_down_hc_expand4_q8_0_tok_impl<T_>(mv, hc, weight, shared_mid, \
        shared_out, routed_out, residual, post, comb, dst, shmem, tgpig, tiisg, sgitg); \
}

DS4_SHARED_DOWN_HC_TOK(2) DS4_SHARED_DOWN_HC_TOK(3) DS4_SHARED_DOWN_HC_TOK(4)
DS4_SHARED_DOWN_HC_TOK(5) DS4_SHARED_DOWN_HC_TOK(6) DS4_SHARED_DOWN_HC_TOK(7)
DS4_SHARED_DOWN_HC_TOK(8)

struct core_hc_norm_mix_bf16_args {
    uint  in_dim;
    uint  out_dim;
    float eps;
};

kernel void kernel_core_hc_norm_mix_bf16(
        constant core_hc_norm_mix_bf16_args &args,
        device const float              *x,
        device const ushort             *weights,
        device float                    *out,
        threadgroup float               *shmem [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint n = args.in_dim;
    const uint n4 = n >> 2;
    device const float4 *x4 = (device const float4 *)x;
    threadgroup float *norm_shmem = shmem;
    threadgroup float *partial = shmem + 32;

    const ushort vslices = (ushort)(32 / nsg);
    for (ushort v = 0; v < vslices; v++) {
        const uint vsg = (uint)sg + (uint)nsg * v;
        const uint vt = vsg * 32u + lane;
        float sumf = 0.0f;
        for (uint i = vt; i < n4; i += 1024u) sumf += dot(x4[i], x4[i]);
        sumf = simd_sum(sumf);
        if (lane == 0u) norm_shmem[vsg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = norm_shmem[lane];
    total = simd_sum(total);
    const float mean = total / (float)n;
    const float scale = 1.0f / sqrt(mean + args.eps);

    if (row >= args.out_dim) return;
    device const ushort *w = weights + (ulong)row * n;
    float acc = 0.0f;
    const uint step = 256u * (uint)nsg;
    for (uint k = ((uint)sg * 32u + (uint)lane) * 8u; k < n; k += step) {
        const uint4 wv = *(device const uint4 *)(w + k);
        const float4 wa = core_bf16x4_lo(wv.xy);
        const float4 wb = core_bf16x4_lo(wv.zw);
        const float4 xa = x4[k / 4u] * scale;
        const float4 xb = x4[k / 4u + 1u] * scale;
        acc += dot(wa, xa) + dot(wb, xb);
    }
    const float s = simd_sum(acc);
    if (lane == 0u) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float t = 0.0f;
        for (ushort i = 0; i < nsg; i++) t += partial[i];
        out[row] = t;
    }
}

struct core_hc_expand_pre_bf16_args {
    uint  n_embd;
    uint  has_expand;
    uint  sinkhorn_iters;
    float eps;
    float hc_eps;
    float norm_eps;
    uint  split_in_stride;
    uint  split_out_stride;
};

#define CORE_HC_PRE_SLICE 1024u

kernel void kernel_core_hc_expand_pre_bf16(
        constant core_hc_expand_pre_bf16_args &args,
        device const ushort *weights,
        device const float  *hc_scale,
        device const float  *hc_base,
        device const float  *norm_weight,
        device       float  *x,
        device const float  *block_out,
        device const float  *residual_prev,
        device const float  *split_in,
        device       float  *split,
        device       float  *mix,
        device       float  *collapsed,
        device       float  *normed,
        device atomic_float *partials,
        device atomic_uint  *completion,
        threadgroup  float  *shmem [[threadgroup(0)]],
        uint2  tgp  [[threadgroup_position_in_grid]],
        uint2  ntgp [[threadgroups_per_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort2 ntgv [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    constexpr uint MIX = 24u;
    constexpr uint SLICE = CORE_HC_PRE_SLICE;
    const uint E = args.n_embd;
    const uint n = 4u * E;
    const ushort ntg = ntgv.x;
    const uint tg = tgp.x;
    const uint ntgs = ntgp.x;
    const uint rw = tgp.y;
    x += (ulong)rw * n;
    if (args.has_expand) {
        block_out += (ulong)rw * E;
        residual_prev += (ulong)rw * n;
    }
    split_in += (ulong)rw * args.split_in_stride;
    split += (ulong)rw * args.split_out_stride;
    mix += (ulong)rw * MIX;
    collapsed += (ulong)rw * E;
    normed += (ulong)rw * E;
    partials += (ulong)rw * 32u * 32u;
    completion += rw;
    threadgroup float  *xs   = shmem;
    threadgroup float  *red  = shmem + SLICE;
    threadgroup float  *ssq  = red + 32;
    threadgroup float  *tm   = ssq + 32;
    threadgroup float  *hc   = tm + 32;
    threadgroup float  *pre4 = hc + 24;
    threadgroup uint   *flag = (threadgroup uint *)(pre4 + 4);
    threadgroup float  *pbuf = (threadgroup float *)(flag + 4);
    threadgroup float4 *row  = (threadgroup float4 *)(pbuf);

    const uint base_i = tg * SLICE;
    const uint h = base_i / E;
    float ss = 0.0f;
    for (uint t = tid; t < SLICE; t += ntg) {
        const uint i = base_i + t;
        float v;
        if (args.has_expand) {
            const uint d = i - h * E;
            const float block_v = block_out[d];
            const float r0 = residual_prev[d];
            const float r1 = residual_prev[E + d];
            const float r2 = residual_prev[2u * E + d];
            const float r3 = residual_prev[3u * E + d];
            float acc = block_v * split_in[4u + h];
            acc += split_in[8u + 0u * 4u + h] * r0;
            acc += split_in[8u + 1u * 4u + h] * r1;
            acc += split_in[8u + 2u * 4u + h] * r2;
            acc += split_in[8u + 3u * 4u + h] * r3;
            x[i] = acc;
            v = acc;
        } else {
            v = x[i];
        }
        xs[t] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) ssq[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < MIX) {
        device const uint4 *w = (device const uint4 *)(weights + (ulong)sg * n + base_i + lane * 32u);
        threadgroup const float4 *xv = (threadgroup const float4 *)xs + lane * 8u;
        float acc = 0.0f;
        for (uint q = 0; q < 4u; q++) {
            const uint4 wv = w[q];
            acc += dot(xv[2u * q], core_bf16x4_lo(wv.xy)) + dot(xv[2u * q + 1u], core_bf16x4_lo(wv.zw));
        }
        acc = simd_sum(acc);
        if (lane == 0) red[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < MIX) {
        atomic_store_explicit(&partials[tg * 32u + tid], red[tid], memory_order_relaxed);
    } else if (tid == MIX) {
        float t = 0.0f;
        for (ushort k = 0; k < nsg; k++) t += ssq[k];
        atomic_store_explicit(&partials[tg * 32u + MIX], t, memory_order_relaxed);
    }

    if (sg == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    if (tid == 0) {
        const uint old = atomic_fetch_add_explicit(completion, 1u, memory_order_relaxed);
        const uint last = old + 1u == ntgs ? 1u : 0u;
        if (last) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        flag[0] = last;
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    if (flag[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    for (uint t = tid; t < ntgs * 32u; t += ntg) {
        pbuf[t] = (t & 31u) <= MIX ? atomic_load_explicit(&partials[t], memory_order_relaxed) : 0.0f;
    }
    if (tid < MIX) hc[tid] = split_in[tid];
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
        float4 s0, s1, s2, s3;
        if (args.has_expand) {
            const float4 bv = ((device const float4 *)block_out)[i];
            const float4 q0 = ((device const float4 *)residual_prev)[i];
            const float4 q1 = ((device const float4 *)residual_prev)[e4 + i];
            const float4 q2 = ((device const float4 *)residual_prev)[2u * e4 + i];
            const float4 q3 = ((device const float4 *)residual_prev)[3u * e4 + i];
            float4 st[4];
            for (uint hh = 0; hh < 4u; hh++) {
                for (uint c = 0; c < 4u; c++) {
                    float acc = bv[c] * hc[4u + hh];
                    acc += hc[8u + 0u * 4u + hh] * q0[c];
                    acc += hc[8u + 1u * 4u + hh] * q1[c];
                    acc += hc[8u + 2u * 4u + hh] * q2[c];
                    acc += hc[8u + 3u * 4u + hh] * q3[c];
                    st[hh][c] = acc;
                }
            }
            s0 = st[0]; s1 = st[1]; s2 = st[2]; s3 = st[3];
        } else {
            s0 = ((device const float4 *)x)[i];
            s1 = ((device const float4 *)x)[e4 + i];
            s2 = ((device const float4 *)x)[2u * e4 + i];
            s3 = ((device const float4 *)x)[3u * e4 + i];
        }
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
        atomic_store_explicit(completion, 0u, memory_order_relaxed);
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

struct core_hc_expand_pre_bf16_rows_args {
    core_hc_expand_pre_bf16_args base;
    uint row0;
    uint ntgs;
};

template <uint R>
kernel void kernel_core_hc_expand_pre_bf16_rows_p1_impl(
        constant core_hc_expand_pre_bf16_rows_args &rargs,
        device const ushort *weights,
        device       float  *x,
        device const float  *block_out,
        device const float  *residual_prev,
        device const float  *split_in,
        device       float  *partials,
        threadgroup  float  *shmem [[threadgroup(0)]],
        uint   tg   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    constexpr uint MIX = 24u;
    constexpr uint SLICE = CORE_HC_PRE_SLICE;
    const core_hc_expand_pre_bf16_args args = rargs.base;
    const uint E = args.n_embd;
    const uint n = 4u * E;
    const uint row0 = rargs.row0;
    const uint base_i = tg * SLICE;
    const uint h = base_i / E;
    const uint i = base_i + (uint)tid;
    const uint d = i - h * E;

    threadgroup float *xs  = shmem;
    threadgroup float *ssq = xs + R * 256u;
    threadgroup float *red = ssq + R * 32u;

    float v[R];
    for (uint r = 0; r < R; r++) {
        const ulong rw = (ulong)(row0 + r);
        device float *xr = x + rw * n;
        float vr;
        if (args.has_expand) {
            device const float *br = block_out + rw * E;
            device const float *pr = residual_prev + rw * n;
            device const float *sr = split_in + rw * args.split_in_stride;
            const float block_v = br[d];
            const float r0 = pr[d];
            const float r1 = pr[E + d];
            const float r2 = pr[2u * E + d];
            const float r3 = pr[3u * E + d];
            float acc = block_v * sr[4u + h];
            acc += sr[8u + 0u * 4u + h] * r0;
            acc += sr[8u + 1u * 4u + h] * r1;
            acc += sr[8u + 2u * 4u + h] * r2;
            acc += sr[8u + 3u * 4u + h] * r3;
            xr[i] = acc;
            vr = acc;
        } else {
            vr = xr[i];
        }
        v[r] = vr;
        const float ss = simd_sum(vr * vr);
        if (lane == 0) ssq[r * 32u + sg] = ss;
    }

    const uint t_lane = (uint)sg;
    const uint t_q    = (uint)lane >> 3;
    const uint t_sub  = (uint)lane & 7u;
    device const uint4 *w = (device const uint4 *)(weights + (ulong)sg * n + base_i + (uint)lane * 32u);
    float acc[R];
    for (uint r = 0; r < R; r++) acc[r] = 0.0f;

    for (uint q = 0; q < 4u; q++) {
        if (t_q == q) {
            for (uint r = 0; r < R; r++) {
                xs[r * 256u + t_lane * 8u + t_sub] = v[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < MIX) {
            const uint4 wv = w[q];
            const float4 w0 = core_bf16x4_lo(wv.xy);
            const float4 w1 = core_bf16x4_lo(wv.zw);
            for (uint r = 0; r < R; r++) {
                threadgroup const float4 *xvr = (threadgroup const float4 *)(xs + r * 256u + (uint)lane * 8u);
                acc[r] += dot(xvr[0], w0) + dot(xvr[1], w1);
            }
        }
        if (q < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < MIX) {
        for (uint r = 0; r < R; r++) {
            const float s = simd_sum(acc[r]);
            if (lane == 0) red[r * 32u + sg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((uint)tid < R * 32u) {
        const uint r = (uint)tid >> 5;
        const uint c = (uint)tid & 31u;
        device float *dst = partials + ((ulong)(row0 + r) * 32u + tg) * 32u;
        if (c < MIX) {
            dst[c] = red[r * 32u + c];
        } else if (c == MIX) {
            float t = 0.0f;
            for (ushort k = 0; k < nsg; k++) t += ssq[r * 32u + k];
            dst[MIX] = t;
        }
    }
}

typedef decltype(kernel_core_hc_expand_pre_bf16_rows_p1_impl<1u>) kernel_core_hc_expand_pre_bf16_rows_p1_t;
template [[host_name("kernel_core_hc_expand_pre_bf16_rows_p1_r1")]] kernel kernel_core_hc_expand_pre_bf16_rows_p1_t kernel_core_hc_expand_pre_bf16_rows_p1_impl<1u>;
template [[host_name("kernel_core_hc_expand_pre_bf16_rows_p1_r2")]] kernel kernel_core_hc_expand_pre_bf16_rows_p1_t kernel_core_hc_expand_pre_bf16_rows_p1_impl<2u>;
template [[host_name("kernel_core_hc_expand_pre_bf16_rows_p1_r3")]] kernel kernel_core_hc_expand_pre_bf16_rows_p1_t kernel_core_hc_expand_pre_bf16_rows_p1_impl<3u>;
template [[host_name("kernel_core_hc_expand_pre_bf16_rows_p1_r4")]] kernel kernel_core_hc_expand_pre_bf16_rows_p1_t kernel_core_hc_expand_pre_bf16_rows_p1_impl<4u>;
template [[host_name("kernel_core_hc_expand_pre_bf16_rows_p1_r5")]] kernel kernel_core_hc_expand_pre_bf16_rows_p1_t kernel_core_hc_expand_pre_bf16_rows_p1_impl<5u>;
template [[host_name("kernel_core_hc_expand_pre_bf16_rows_p1_r6")]] kernel kernel_core_hc_expand_pre_bf16_rows_p1_t kernel_core_hc_expand_pre_bf16_rows_p1_impl<6u>;
template [[host_name("kernel_core_hc_expand_pre_bf16_rows_p1_r7")]] kernel kernel_core_hc_expand_pre_bf16_rows_p1_t kernel_core_hc_expand_pre_bf16_rows_p1_impl<7u>;
template [[host_name("kernel_core_hc_expand_pre_bf16_rows_p1_r8")]] kernel kernel_core_hc_expand_pre_bf16_rows_p1_t kernel_core_hc_expand_pre_bf16_rows_p1_impl<8u>;

kernel void kernel_core_hc_expand_pre_bf16_rows_p2(
        constant core_hc_expand_pre_bf16_rows_args &rargs,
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
    const core_hc_expand_pre_bf16_args args = rargs.base;
    const uint E = args.n_embd;
    const uint n = 4u * E;
    const uint ntgs = rargs.ntgs;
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
