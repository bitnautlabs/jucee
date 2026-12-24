struct ds4_metal_args_norm {
    int32_t  ne00;
    int32_t  ne00_t;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    eps;
    int32_t  nef1[3];
    int32_t  nef2[3];
    int32_t  nef3[3];
    uint64_t nbf1[3];
    uint64_t nbf2[3];
    uint64_t nbf3[3];
};

template <typename T, short F, bool RB = false>
kernel void kernel_rms_norm_fuse_impl(
        constant ds4_metal_args_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = ds4_store_value<RB>(x[i00]*scale);
        }
        if (F == 2) {
            y[i00] = ds4_store_value<RB>((x[i00]*scale)*f0[i00]);
        }
        if (F == 3) {
            y[i00] = ds4_store_value<RB>((x[i00]*scale)*f0[i00] + f1[i00]);
        }
    }
}

template <bool RB>
kernel void kernel_rms_norm_mul_f32_4_h_impl(
        constant ds4_metal_args_norm & args,
        device const char * src0,
        device const char * src1_0,
        device       char * dst,
        device      half4 * dst_h,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const float4 * x = (device const float4 *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const float4 * f0 = (device const float4 *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device float4 * y = (device float4 *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    device half4 * yh = dst_h + (ulong)(i03*args.nb3 + i02*args.nb2 + i01*args.nb1)/(2u*sizeof(half4));
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        const float4 v = ds4_store_value<RB>((x[i00]*scale)*f0[i00]);
        y[i00] = v;
        yh[i00] = half4(v);
    }
}

typedef decltype(kernel_rms_norm_mul_f32_4_h_impl<false>) kernel_rms_norm_mul_h_t;
template [[host_name("kernel_rms_norm_mul_f32_4_h")]]       kernel kernel_rms_norm_mul_h_t kernel_rms_norm_mul_f32_4_h_impl<false>;
template [[host_name("kernel_rms_norm_mul_f32_4_rbf16_h")]] kernel kernel_rms_norm_mul_h_t kernel_rms_norm_mul_f32_4_h_impl<true>;

typedef decltype(kernel_rms_norm_fuse_impl<float4, 1>) kernel_rms_norm_fuse_t;

template [[host_name("kernel_rms_norm_f32_4")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_rms_norm_mul_f32_4_rbf16")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2, true>;

kernel void kernel_add_rms_norm_mul_f32_4(
        constant ds4_metal_args_norm & args,
        device const char * src0,
        device const char * src1,
        device const char * weight,
        device       char * sum_dst,
        device       char * norm_dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) shmem_f32[tiisg] = 0.0f;

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;
    device const float4 *a = (device const float4 *)
        (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);
    device const float4 *b = (device const float4 *)
        (src1 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);
    device const float4 *w = (device const float4 *)
        (weight + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device float4 *sum = (device float4 *)
        (sum_dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    device float4 *norm = (device float4 *)
        (norm_dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        const float4 v = a[i00] + b[i00];
        sum[i00] = v;
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) shmem_f32[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(shmem_f32[tiisg]);

    const float mean = sumf / args.ne00;
    const float scale = 1.0f / sqrt(mean + args.eps);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        norm[i00] = (sum[i00] * scale) * w[i00];
    }
}

kernel void kernel_rms_norm_scale_f32_4(
        constant ds4_metal_args_norm & args,
        device const char * src0,
        device       float * dst_scale,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) shmem_f32[tiisg] = 0.0f;

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;
    device const float4 *x = (device const float4 *)
        (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) shmem_f32[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(shmem_f32[tiisg]);

    const float mean = sumf / args.ne00;
    const float scale = 1.0f / sqrt(mean + args.eps);
    if (tpitg.x == 0) dst_scale[i01] = scale;
}

struct ds4_metal_args_qkv_rms_norm {
    int32_t  q_n;
    int32_t  q_n4;
    int32_t  kv_n;
    int32_t  kv_n4;
    uint64_t q_row_stride;
    uint64_t kv_row_stride;
    float    eps;
    uint32_t tasks;
};

template <bool RB>
kernel void kernel_core_qkv_rms_norm_f32_4_impl(
        constant ds4_metal_args_qkv_rms_norm & args,
        device const float4 * q_src,
        device const float4 * q_weight,
        device       float4 * q_dst,
        device const float4 * kv_src,
        device const float4 * kv_weight,
        device       float4 * kv_dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const uint row = tgpig.x;
    const bool kv_task = tgpig.y != 0;
    const int n = kv_task ? args.kv_n : args.q_n;
    const int n4 = kv_task ? args.kv_n4 : args.q_n4;
    const uint64_t row_stride4 = (kv_task ? args.kv_row_stride : args.q_row_stride) / sizeof(float4);

    device const float4 * x = kv_task ? kv_src + row * row_stride4 : q_src + row * row_stride4;
    device const float4 * w = kv_task ? kv_weight : q_weight;
    device       float4 * y = kv_task ? kv_dst + row * row_stride4 : q_dst + row * row_stride4;

    float sumf = 0.0f;
    for (int i = tpitg.x; i < n4; i += ntg.x) {
        const float4 v = x[i];
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

#ifdef DS4_METAL_NORM_RSQRT_DISABLE
    const float scale = 1.0f / sqrt(sumf / float(n) + args.eps);
#else
    const float scale = RB ? 1.0f / sqrt(sumf / float(n) + args.eps)
                           : rsqrt(sumf / float(n) + args.eps);
#endif

    for (int i = tpitg.x; i < n4; i += ntg.x) {
        y[i] = ds4_store_value<RB>((x[i] * scale) * w[i]);
    }
}

typedef decltype(kernel_core_qkv_rms_norm_f32_4_impl<false>) kernel_core_qkv_rms_norm_f32_4_t;

template [[host_name("kernel_core_qkv_rms_norm_f32_4")]] kernel kernel_core_qkv_rms_norm_f32_4_t kernel_core_qkv_rms_norm_f32_4_impl<false>;
template [[host_name("kernel_core_qkv_rms_norm_f32_4_rbf16")]] kernel kernel_core_qkv_rms_norm_f32_4_t kernel_core_qkv_rms_norm_f32_4_impl<true>;

kernel void kernel_core_qkv_rms_norm_kv_rope_fp8_store_f32(
        constant ds4_metal_args_qkv_rms_norm & args,
        constant ds4_metal_args_core_rope_affine_pair & rope,
        constant ds4_metal_args_core_kv_fp8_store & store,
        device const float4 * q_src,
        device const float4 * q_weight,
        device       float4 * q_dst,
        device const float4 * kv_src,
        device const float4 * kv_weight,
        device       float4 * kv_dst,
        device       float  * raw_cache,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const uint row = tgpig.x;
    const bool kv_task = tgpig.y != 0;
    if (args.tasks != 0u && (args.tasks & (kv_task ? 2u : 1u)) == 0u) {
        return;
    }
    const int n = kv_task ? args.kv_n : args.q_n;
    const int n4 = kv_task ? args.kv_n4 : args.q_n4;
    const uint64_t row_stride4 = (kv_task ? args.kv_row_stride : args.q_row_stride) / sizeof(float4);

    device const float4 * x = kv_task ? kv_src + row * row_stride4 : q_src + row * row_stride4;
    device const float4 * w = kv_task ? kv_weight : q_weight;
    device       float4 * y = kv_task ? kv_dst + row * row_stride4 : q_dst + row * row_stride4;

    float sumf = 0.0f;
    for (int i = tpitg.x; i < n4; i += ntg.x) {
        const float4 v = x[i];
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

#ifdef DS4_METAL_NORM_RSQRT_DISABLE
    const float scale = 1.0f / sqrt(sumf / float(n) + args.eps);
#else
    const float scale = rsqrt(sumf / float(n) + args.eps);
#endif

    for (int i = tpitg.x; i < n4; i += ntg.x) {
        y[i] = (x[i] * scale) * w[i];
    }

    if (!kv_task) {
        return;
    }

    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);

    device char *kv_row = (device char *)(kv_dst + row * row_stride4);
    const int rope_n_nope = rope.head_dim - rope.n_dims;
    if (rope_n_nope < 0) {
        return;
    }
    ds4_rope_tail_pair_affine_row(rope,
                                  (device const char *)kv_row,
                                  kv_row,
                                  rope_n_nope,
                                  rope.pos0,
                                  tpitg.x,
                                  ntg.x);

    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);

    const int head_dim = store.head_dim;
    const int n_rot = store.n_rot;
    const int n_nope = head_dim - n_rot;
    if (head_dim <= 0 || n_rot < 0 || n_nope < 0) {
        return;
    }
    const uint tid = tpitg.x;

    device float *kv = (device float *)kv_row;
    device float *raw = raw_cache + (int64_t)store.raw_row * head_dim;
    threadgroup float *scratch = shmem_f32 + 32;

    for (int off = 0; off < n_nope; off += 64) {
        float v = 0.0f;
        if (tid < 64u && off + (int)tid < n_nope) {
            v = kv[off + tid];
            scratch[tid] = abs(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 32; stride > 0; stride >>= 1) {
            if (tid < stride) {
                scratch[tid] = max(scratch[tid], scratch[tid + stride]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float amax = max(scratch[0], 1.0e-4f);
        const float fp8_scale = exp2(ceil(log2(amax / 448.0f)));
        if (tid < 64u && off + (int)tid < n_nope) {
            const float q = core_e4m3fn_dequant(clamp(v / fp8_scale, -448.0f, 448.0f)) * fp8_scale;
            kv[off + tid] = q;
#ifdef DS4_METAL_KV_RAW_F32
            raw[off + tid] = q;
#else
            raw[off + tid] = (float)((half)q);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 64u) {
        for (int i = n_nope + tid; i < head_dim; i += 64) {
#ifdef DS4_METAL_KV_RAW_F32
            raw[i] = kv[i];
#else
            raw[i] = (float)((half)kv[i]);
#endif
        }
    }
}

struct ds4_metal_args_core_rms_norm_residual {
    uint32_t n;
    uint32_t rows;
    uint32_t has_scale;
    float eps;
};

kernel void kernel_core_rms_norm_residual(
        constant ds4_metal_args_core_rms_norm_residual &args,
        device float *out,
        device const float *stream,
        device const float *branch,
        device const float *scale,
        device const float *alpha,
        device const float *beta,
        threadgroup float *sh [[threadgroup(0)]],
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    const uint row = tg;
    if (row >= args.rows) return;
    const ulong base = (ulong)row * args.n;
    const uint nsg = (uint)ntg >> 5u;
    const bool has_scale = (args.has_scale & 1u) != 0u;
    const bool vec4 = (args.has_scale & 2u) != 0u;
    if (vec4 && (args.n & 3u) == 0u) {
        const uint n4 = args.n >> 2u;
        device float4 *out4 = (device float4 *)(out + base);
        device const float4 *st4 = (device const float4 *)(stream + base);
        device const float4 *br4 = (device const float4 *)(branch + base);
        device const float4 *sc4 = (device const float4 *)scale;
        device const float4 *al4 = (device const float4 *)alpha;
        device const float4 *be4 = (device const float4 *)beta;
        float4 breg[4], sreg[4];
        float ss = 0.0f;
        uint k = 0u;
        for (uint i = tid; i < n4; i += ntg, k++) {
            const float4 b = br4[i];
            const float4 sc = has_scale ? sc4[i] : float4(1.0f);
            if (k < 4u) { breg[k] = b; sreg[k] = sc; }
            const float4 t = b * sc;
            ss += dot(t, t);
        }
        ss = simd_sum(ss);
        if (tiisg == 0) sh[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = simd_sum((uint)tiisg < nsg ? sh[tiisg] : 0.0f);
        const float inv = rsqrt(tot / (float)args.n + args.eps);
        k = 0u;
        for (uint i = tid; i < n4; i += ntg, k++) {
            const float4 b = k < 4u ? breg[k] : br4[i];
            const float4 sc = k < 4u ? sreg[k] : (has_scale ? sc4[i] : float4(1.0f));
            out4[i] = fma(be4[i], (b * inv) * sc, al4[i] * st4[i]);
        }
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < args.n; i += ntg) {
        const float t = branch[base + i] * (has_scale ? scale[i] : 1.0f);
        ss += t * t;
    }
    ss = simd_sum(ss);
    if (tiisg == 0) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum((uint)tiisg < nsg ? sh[tiisg] : 0.0f);
    const float inv = rsqrt(tot / (float)args.n + args.eps);
    for (uint i = tid; i < args.n; i += ntg) {
        const float sc = has_scale ? scale[i] : 1.0f;
        out[base + i] = fma(beta[i], (branch[base + i] * inv) * sc, alpha[i] * stream[base + i]);
    }
}

struct ds4_metal_args_core_rms_norm_residual_norm {
    uint32_t n;
    uint32_t has_scale;
    float eps;
    int32_t ne00;
    int32_t ne00_t;
    float norm_eps;
};

kernel void kernel_core_rms_norm_residual_norm(
        constant ds4_metal_args_core_rms_norm_residual_norm &args,
        device float *out,
        device const float *stream,
        device const float *branch,
        device const float *scale,
        device const float *alpha,
        device const float *beta,
        device const float4 *norm_w,
        device float4 *norm_out,
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float sh_inv[32];
    threadgroup float sh_norm[32];
    const uint nsg = (uint)ntg >> 5u;
    const uint n4 = (uint)args.ne00_t;
    const ulong base = (ulong)tg * args.n;
    device float4 *h = (device float4 *)(out + base);
    device const float4 *st4 = (device const float4 *)(stream + base);
    device const float4 *br4 = (device const float4 *)(branch + base);
    device const float4 *sc4 = (device const float4 *)scale;
    device const float4 *al4 = (device const float4 *)alpha;
    device const float4 *be4 = (device const float4 *)beta;

    float4 breg[4], sreg[4];
    float ss = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n4; i += ntg, k++) {
        const float4 b = br4[i];
        const float4 sc = args.has_scale ? sc4[i] : float4(1.0f);
        if (k < 4u) { breg[k] = b; sreg[k] = sc; }
        const float4 t = b * sc;
        ss += dot(t, t);
    }
    ss = simd_sum(ss);
    if (tiisg == 0) sh_inv[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum((uint)tiisg < nsg ? sh_inv[tiisg] : 0.0f);
    const float inv = rsqrt(tot / (float)args.n + args.eps);

    float sumf = 0.0f;
    k = 0u;
    for (uint i = tid; i < n4; i += ntg, k++) {
        const float4 b = k < 4u ? breg[k] : br4[i];
        const float4 sc = k < 4u ? sreg[k] : (args.has_scale ? sc4[i] : float4(1.0f));
        const float4 v = fma(be4[i], (b * inv) * sc, al4[i] * st4[i]);
        h[i] = v;
        if (k < 4u) breg[k] = v;
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);
    if (tiisg == 0) sh_norm[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum((uint)tiisg < nsg ? sh_norm[tiisg] : 0.0f);
    const float mean = sumf / args.ne00;
    const float s = 1.0f / sqrt(mean + args.norm_eps);
    device float4 *y = norm_out + (ulong)tg * (ulong)n4;
    k = 0u;
    for (uint i = tid; i < n4; i += ntg, k++) {
        const float4 v = k < 4u ? breg[k] : h[i];
        y[i] = (v * s) * norm_w[i];
    }
}

struct ds4_metal_args_core_rms_norm_gate_rows {
    uint32_t rows;
    uint32_t n;
    float eps;
};

kernel void kernel_core_rms_norm_gate_rows(
        constant ds4_metal_args_core_rms_norm_gate_rows &args,
        device float *x,
        device const float *gate,
        uint tg [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + sgitg;
    if (row >= args.rows) return;
    device float *xrow = x + (ulong)row * args.n;
    device const float *grow = gate + (ulong)row * args.n;
    float ss = 0.0f;
    for (uint d = tiisg; d < args.n; d += 32u) ss += xrow[d] * xrow[d];
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / (float)args.n + args.eps);
    for (uint d = tiisg; d < args.n; d += 32u) {
        const float g = 1.0f / (1.0f + exp(-grow[d]));
        xrow[d] = xrow[d] * inv * g;
    }
}
