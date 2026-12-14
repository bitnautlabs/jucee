kernel void kernel_core_f32_to_bf16(
        device const float *src [[buffer(0)]],
        device      bfloat *dst [[buffer(1)]],
        constant uint64_t  &n   [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    const uint64_t i = (uint64_t)gid * 4u;
    if (i + 4u <= n) {
        *(device bfloat4 *)(dst + i) = (bfloat4)(*(device const float4 *)(src + i));
    } else {
        for (uint64_t j = i; j < n; j++) dst[j] = (bfloat)src[j];
    }
}

kernel void kernel_core_f32_to_f16(
        device const float *src [[buffer(0)]],
        device       half  *dst [[buffer(1)]],
        constant uint64_t  &n   [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    const uint64_t i = (uint64_t)gid * 4u;
    if (i + 4u <= n) {
        *(device half4 *)(dst + i) = (half4)(*(device const float4 *)(src + i));
    } else {
        for (uint64_t j = i; j < n; j++) dst[j] = (half)src[j];
    }
}

kernel void kernel_core_rows_pad(
        device const float *src   [[buffer(0)]],
        device       float *dst   [[buffer(1)]],
        constant uint      &n_src [[buffer(2)]],
        constant uint      &n_dst [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < n_dst) dst[gid] = gid < n_src ? src[gid] : 0.0f;
}

template <typename type4x4>
void ds4_core_dequantize_f32(
        device const float4x4 *src,
        short il,
        thread type4x4 &reg) {
    (void)il;
    reg = (type4x4)(*src);
}

struct ds4_core_block_bf16 {
    ushort v[16];
};

template <typename type4x4>
void ds4_core_dequantize_bf16(
        device const ds4_core_block_bf16 *src,
        short il,
        thread type4x4 &reg) {
    (void)il;
    float4x4 values;
    for (short i = 0; i < 16; i++) {
        values[i / 4][i % 4] = as_type<float>((uint)src->v[i] << 16);
    }
    reg = (type4x4)values;
}

#ifdef DS4_METAL_HAS_TENSOR
template<
    short NR1,
    typename SA, typename SA_4x4, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread SA_4x4 &),
    typename T0, typename T0_4x4, typename T1,
    short NSG = 4, bool RB = false>
kernel void kernel_mul_mm_mpp_direct_rhs(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void) sgitg;

    constexpr int NR0 = 64;
    constexpr int NK  = 32;
    constexpr int NL  = NK/16;
    constexpr int NUM_THREADS = NSG*32;

    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;
    const int im = tgpig.z;
    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    threadgroup SA *sa = (threadgroup SA *)shmem;
    auto tA0 = tensor(sa,          dextents<int32_t, 2>(NK, NR0));
    auto tA1 = tensor(sa + NR0*NK, dextents<int32_t, 2>(NK, NR0));

    device T1 *ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11/sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    matmul2d<
        matmul2d_descriptor(NR1, NR0, NK, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA0), float>();

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    auto stage_tile = [&](const int loop_k, threadgroup SA *buf) {
        FOR_UNROLL (int work = tiitg; work < NR0*NL; work += NUM_THREADS) {
            const int row = work / NL;
            const int k_chunk = work % NL;
            const int k_pos = loop_k + k_chunk*16;
            const short k_base = k_chunk*16;
            if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                device const T0 *row_ptr_f =
                    (device const T0 *)(srcA + args.nb01*(r0 + row) + offset0);
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    buf[row*NK + k_base + i] = (SA)row_ptr_f[k_pos + i];
                }
            } else {
                device const block_q *row_ptr =
                    (device const block_q *)(srcA + args.nb01*(r0 + row) + offset0);
                SA_4x4 temp_a;
                dequantize_func(row_ptr + k_pos/(16*nl), (k_pos/16)%nl, temp_a);
                typedef vec<SA, 4> SA4;
                threadgroup SA4 *dst4 = (threadgroup SA4 *)(buf + row*NK + k_base);
                dst4[0] = temp_a[0];
                dst4[1] = temp_a[1];
                dst4[2] = temp_a[2];
                dst4[3] = temp_a[3];
            }
        }
    };

    stage_tile(0, sa);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf_sel = 0;
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        auto mA = (buf_sel ? tA1 : tA0).slice(0, 0);
        auto mB = tB.slice(loop_k, r1);
        mm.run(mB, mA, cT);

        const int next_k = loop_k + NK;
        if (next_k < K) {
            buf_sel ^= 1u;
            stage_tile(next_k, buf_sel ? sa + NR0*NK : sa);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst_batch = args.dst_nb1
        ? (device float *)dst + (uint64_t)im*args.dst_nb2
        : (device float *)dst + im*N*M;
    const int dst_stride = args.dst_nb1 ? (int)args.dst_nb1 : M;
    auto tD = tensor(dst_batch, dextents<int32_t, 2>(M, N), array<int, 2>({1, dst_stride}));
    auto mD = tD.slice(r0, r1);
    if (RB) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = ds4_round_bf16(cT[i]);
            }
        }
    }
    cT.store(mD);
}

typedef decltype(kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, float4x4, 1, dequantize_f32, float, float4x4, float>) mul_mm_mpp_direct_rhs_t;

static inline short2 ds4_core_frag_coord(ushort lane) {
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    return short2(fn, fm);
}

template <bool TB, typename AT = half>
static inline void ds4_core_frag_mma_t(
        thread vec<float, 8> &c0, thread vec<float, 8> &c1,
        thread const vec<AT, 8> &a,
        thread const vec<AT, 8> &b0, thread const vec<AT, 8> &b1) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, TB, true,
            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<AT, AT, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<AT, AT, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    FOR_UNROLL (short i = 0; i < 8; i++) {
        ct_a[i] = a[i];
        ct_b[i] = b0[i];
        ct_b[8 + i] = b1[i];
        ct_c[i] = c0[i];
        ct_c[8 + i] = c1[i];
    }
    op.run(ct_a, ct_b, ct_c);
    FOR_UNROLL (short i = 0; i < 8; i++) {
        c0[i] = ct_c[i];
        c1[i] = ct_c[8 + i];
    }
}

template <typename AT = half>
static inline void ds4_core_frag_mma(
        thread vec<float, 8> &c0, thread vec<float, 8> &c1,
        thread const vec<AT, 8> &a,
        thread const vec<AT, 8> &b0, thread const vec<AT, 8> &b1) {
    ds4_core_frag_mma_t<true, AT>(c0, c1, a, b0, b1);
}

template <typename block_q, short nl,
          void (*dequantize_func)(device const block_q *, short, thread half4x4 &), bool RB = false>
kernel void kernel_core_mm_tile(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BKP = BK + 8;
    constexpr int WN = 2;
    constexpr int SM = 32, SN = 32;
    constexpr int NT = 128;
    threadgroup half Ws[BN * BKP];

    const int K = args.ne00;
    const int im = tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;
    const int r1 = tgpig.x * BM;
    const int r0 = tgpig.y * BN;
    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    device const char *wrow = srcA + offset0 + args.nb01 * (uint64_t)r0;

    const int tm = SM * (sgitg / WN);
    const int tn = SN * (sgitg % WN);
    const short2 fc = ds4_core_frag_coord(lane);
    const int ldx = (int)(args.nb11 / sizeof(half));
    device const half *xrow = (device const half *)(srcB + args.nb12*i12 + args.nb13*i13) +
        (uint64_t)(r1 + tm + fc.y) * ldx + fc.x;

    vec<float, 8> acc[2][2];
    FOR_UNROLL (short i = 0; i < 2; i++) FOR_UNROLL (short j = 0; j < 2; j++) acc[i][j] = 0.0f;

    for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (int work = tiitg; work < BN * (BK/16); work += NT) {
            const int row = work / (BK/16);
            const int c16 = work % (BK/16);
            const int k_pos = k + c16*16;
            device const block_q *row_ptr = (device const block_q *)(wrow + args.nb01 * (uint64_t)row);
            half4x4 temp_a;
            dequantize_func(row_ptr + k_pos/(16*nl), (k_pos/16)%nl, temp_a);
            threadgroup half4 *dst4 = (threadgroup half4 *)(Ws + row*BKP + c16*16);
            dst4[0] = temp_a[0];
            dst4[1] = temp_a[1];
            dst4[2] = temp_a[2];
            dst4[3] = temp_a[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short kk = 0; kk < BK; kk += 16) {
            vec<half, 8> a[2], b[2];
            FOR_UNROLL (short m = 0; m < 2; m++) {
                device const half *xa = xrow + (uint64_t)(m*16) * ldx + k + kk;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    a[m][j]     = xa[j];
                    a[m][4 + j] = xa[8*ldx + j];
                }
            }
            FOR_UNROLL (short n = 0; n < 2; n++) {
                threadgroup const half *wb = Ws + (tn + n*16 + fc.y)*BKP + kk + fc.x;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    b[n][j]     = wb[j];
                    b[n][4 + j] = wb[8*BKP + j];
                }
            }
            FOR_UNROLL (short m = 0; m < 2; m++) {
                ds4_core_frag_mma(acc[m][0], acc[m][1], a[m], b[0], b[1]);
            }
        }
    }

    const int M = args.ne0;
    const int N = args.ne1;
    device float *dst_batch = args.dst_nb1
        ? (device float *)dst + (uint64_t)im*args.dst_nb2
        : (device float *)dst + (uint64_t)im*N*M;
    const uint64_t ldd = args.dst_nb1 ? args.dst_nb1 : (uint64_t)M;
    FOR_UNROLL (short m = 0; m < 2; m++) {
        FOR_UNROLL (short n = 0; n < 2; n++) {
            device float *d = dst_batch + (uint64_t)(r1 + tm + m*16 + fc.y) * ldd + r0 + tn + n*16 + fc.x;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                d[j]         = ds4_store_value<RB>(acc[m][n][j]);
                d[8*ldd + j] = ds4_store_value<RB>(acc[m][n][4 + j]);
            }
        }
    }
}

template <typename block_q,
          void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
struct ds4_core_stage_deq {
    half4x4 v;
    void fetch(device const block_q *xb, short il) thread { dequantize_func(xb, il, v); }
    void store(threadgroup half4 *dst) const thread {
        dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
    }
};

struct ds4_core_stage_q8_0 {
    half   d;
    ushort q[8];
    void fetch(device const block_q8_0 *xb, short il) thread {
        device const ushort *p = (device const ushort *)(xb->qs + 16*il);
        d = xb->d;
        FOR_UNROLL (short i = 0; i < 8; i++) q[i] = p[i];
    }
    void store(threadgroup half4 *dst) const thread {
        const float df = d;
        float4x4 reg_f;
        FOR_UNROLL (short i = 0; i < 8; i++) {
            reg_f[i/2][(i%2)*2 + 0] = ((float)(int8_t)(q[i] & 0xFF)) * df;
            reg_f[i/2][(i%2)*2 + 1] = ((float)(int8_t)(q[i] >> 8)) * df;
        }
        const half4x4 h = (half4x4)reg_f;
        dst[0] = h[0]; dst[1] = h[1]; dst[2] = h[2]; dst[3] = h[3];
    }
};

struct ds4_core_stage_bf16_raw {
    uint4 v0, v1;
    void fetch(device const ds4_core_block_bf16 *xb, short il) thread {
        (void)il;
        device const uint4 *p = (device const uint4 *)xb->v;
        v0 = p[0];
        v1 = p[1];
    }
    void store(threadgroup bfloat4 *dst) const thread {
        threadgroup uint4 *o = (threadgroup uint4 *)dst;
        o[0] = v0;
        o[1] = v1;
    }
};

template <typename block_q, short nl, typename stage_t, bool SPLIT, bool RB = false, typename AT = half, int BM = 64>
kernel void kernel_core_mm_staged(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        constant int      & k_part,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int BN = 64;
    constexpr int BK = BM == 16 ? 32 : 64;
    constexpr int BKP = BK + 8;
    constexpr int SM = 16;
    constexpr int WN = BM == 64 ? 1 : 2;
    constexpr int SN = BN / WN;
    constexpr int NC = BK / 16;
    constexpr int TILE = BN * BKP;
    threadgroup AT Ws[2 * TILE];

    const int im = SPLIT ? 0 : (int)tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;
    const int r1 = tgpig.x * BM;
    const int r0 = tgpig.y * BN;
    const int k0 = SPLIT ? (int)tgpig.z * k_part : 0;
    const int k1 = SPLIT ? k0 + k_part : args.ne00;
    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    device const char *wrow = srcA + offset0 + args.nb01 * (uint64_t)r0;

    const int lrow = tiitg / NC;
    const int lc16 = tiitg % NC;
    device const block_q *wl0 = (device const block_q *)(wrow + args.nb01 * (uint64_t)lrow);
    device const block_q *wl1 = (device const block_q *)(wrow + args.nb01 * (uint64_t)(lrow + 32));
    const int wd0 = lrow * BKP + lc16 * 16;
    const int wd1 = (lrow + 32) * BKP + lc16 * 16;
    stage_t st0, st1;

    const int ntok = args.ne1;
    const int sm = SM * ((int)sgitg / WN);
    const int sn = SN * ((int)sgitg % WN);
    const int rows = min(SM, ntok - r1 - sm);
    const short2 fc = ds4_core_frag_coord(lane);
    const int ldx = (int)(args.nb11 / sizeof(AT));
    device const AT *xb = (device const AT *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int t0 = min(r1 + sm + fc.y, ntok - 1);
    const int t1 = min(r1 + sm + fc.y + 8, ntok - 1);
    device const AT *x0 = xb + (uint64_t)t0 * ldx + fc.x;
    device const AT *x1 = xb + (uint64_t)t1 * ldx + fc.x;

    vec<float, 8> acc[SN / 16];
    FOR_UNROLL (short j = 0; j < SN / 16; j++) acc[j] = 0.0f;
    vec<AT, 4> a_cur[NC][2];
    vec<AT, 4> a_next[NC][2];

    {
        const int kp = k0 + lc16 * 16;
        st0.fetch(wl0 + kp/(16*nl), (kp/16)%nl);
        st1.fetch(wl1 + kp/(16*nl), (kp/16)%nl);
        st0.store((threadgroup vec<AT, 4> *)(Ws + wd0));
        st1.store((threadgroup vec<AT, 4> *)(Ws + wd1));
    }
    if (rows > 0) {
        FOR_UNROLL (short s = 0; s < NC; s++) {
            a_cur[s][0] = *(device const vec<AT, 4> *)(x0 + k0 + s*16);
            a_cur[s][1] = *(device const vec<AT, 4> *)(x1 + k0 + s*16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = k0, it = 0; k < k1; k += BK, it++) {
        const bool more = k + BK < k1;
        if (more) {
            const int kp = k + BK + lc16 * 16;
            st0.fetch(wl0 + kp/(16*nl), (kp/16)%nl);
            st1.fetch(wl1 + kp/(16*nl), (kp/16)%nl);
        }
        if (rows > 0) {
            const int kn = more ? k + BK : k;
            FOR_UNROLL (short s = 0; s < NC; s++) {
                a_next[s][0] = *(device const vec<AT, 4> *)(x0 + kn + s*16);
                a_next[s][1] = *(device const vec<AT, 4> *)(x1 + kn + s*16);
            }
            threadgroup const AT *ws = Ws + (it & 1) * TILE + (sn + fc.y) * BKP + fc.x;
            FOR_UNROLL (short s = 0; s < NC; s++) {
                vec<AT, 8> a;
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    a[c]     = a_cur[s][0][c];
                    a[4 + c] = a_cur[s][1][c];
                }
                FOR_UNROLL (short j = 0; j < SN / 16; j += 2) {
                    threadgroup const AT *p0 = ws + (j * 16) * BKP + s * 16;
                    threadgroup const AT *p1 = p0 + 16 * BKP;
                    vec<AT, 8> b0, b1;
                    FOR_UNROLL (short c = 0; c < 4; c++) {
                        b0[c]     = p0[c];
                        b0[4 + c] = p0[8*BKP + c];
                        b1[c]     = p1[c];
                        b1[4 + c] = p1[8*BKP + c];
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
            threadgroup AT *wn = Ws + ((it + 1) & 1) * TILE;
            st0.store((threadgroup vec<AT, 4> *)(wn + wd0));
            st1.store((threadgroup vec<AT, 4> *)(wn + wd1));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rows <= 0) return;
    const int M = args.ne0;
    device float *dst_batch;
    uint64_t ldd;
    if (SPLIT) {
        dst_batch = (device float *)dst + (uint64_t)tgpig.z * (uint64_t)ntok * M;
        ldd = (uint64_t)M;
    } else {
        dst_batch = args.dst_nb1
            ? (device float *)dst + (uint64_t)im*args.dst_nb2
            : (device float *)dst + (uint64_t)im*ntok*M;
        ldd = args.dst_nb1 ? args.dst_nb1 : (uint64_t)M;
    }
    const bool row0 = fc.y < rows;
    const bool row1 = fc.y + 8 < rows;
    device float *d = dst_batch + (uint64_t)(r1 + sm + fc.y) * ldd + r0 + sn + fc.x;
    FOR_UNROLL (short j = 0; j < SN / 16; j++) {
        FOR_UNROLL (short c = 0; c < 4; c++) {
            if (row0) d[j*16 + c]         = ds4_store_value<RB>(acc[j][c]);
            if (row1) d[8*ldd + j*16 + c] = ds4_store_value<RB>(acc[j][4 + c]);
        }
    }
}

struct ds4_core_stage_q8_0_exact {
    float  d;
    ushort q[8];
    void fetch(device const block_q8_0 *xb, short il) thread {
        device const ushort *p = (device const ushort *)(xb->qs + 16 * il);
        d = (float)xb->d;
        FOR_UNROLL (short i = 0; i < 8; i++) q[i] = p[i];
    }
    void store(threadgroup half4 *dst) const thread {
        half4x4 h;
        FOR_UNROLL (short i = 0; i < 8; i++) {
            h[i / 2][(i % 2) * 2 + 0] = (half)(int8_t)(q[i] & 0xFF);
            h[i / 2][(i % 2) * 2 + 1] = (half)(int8_t)(q[i] >> 8);
        }
        dst[0] = h[0]; dst[1] = h[1]; dst[2] = h[2]; dst[3] = h[3];
    }
};

template <bool SPLIT, bool RB = false>
kernel void kernel_core_mm_staged_exact_q8_0(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        constant int      & k_part,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int BKP = BK + 8;
    constexpr int SM = 16;
    constexpr int NC = BK / 16;
    constexpr int TILE = BN * BKP;
    threadgroup half Ws[2 * TILE];
    threadgroup float Ds[2 * BN];

    const int im = SPLIT ? 0 : (int)tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;
    const int r1 = tgpig.x * BM;
    const int r0 = tgpig.y * BN;
    const int k0 = SPLIT ? (int)tgpig.z * k_part : 0;
    const int k1 = SPLIT ? k0 + k_part : args.ne00;
    const uint64_t offset0 = (i12 / args.r2) * args.nb02 + (i13 / args.r3) * args.nb03;
    device const char *wrow = srcA + offset0 + args.nb01 * (uint64_t)r0;

    const int lrow = tiitg / NC;
    const int lc16 = tiitg % NC;
    device const block_q8_0 *wl = (device const block_q8_0 *)(wrow + args.nb01 * (uint64_t)lrow);
    const int wd = lrow * BKP + lc16 * 16;
    ds4_core_stage_q8_0_exact st;

    const int ntok = args.ne1;
    const int sm = SM * (int)sgitg;
    const int rows = min(SM, ntok - r1 - sm);
    const short2 fc = ds4_core_frag_coord(lane);
    const int ldx = (int)(args.nb11 / sizeof(float));
    device const float *xb = (device const float *)(srcB + args.nb12 * i12 + args.nb13 * i13);
    const int t0 = min(r1 + sm + fc.y, ntok - 1);
    const int t1 = min(r1 + sm + fc.y + 8, ntok - 1);
    device const float *x0 = xb + (uint64_t)t0 * ldx + fc.x;
    device const float *x1 = xb + (uint64_t)t1 * ldx + fc.x;

    vec<float, 8> acc[BN / 16];
    FOR_UNROLL (short j = 0; j < BN / 16; j++) acc[j] = 0.0f;

    st.fetch(wl + k0 / BK, lc16);
    st.store((threadgroup half4 *)(Ws + wd));
    if (lc16 == 0) Ds[lrow] = st.d;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = k0, it = 0; k < k1; k += BK, it++) {
        const bool more = k + BK < k1;
        if (more) st.fetch(wl + (k + BK) / BK, lc16);
        if (rows > 0) {
            vec<float, 8> bhi[BN / 16], blo[BN / 16];
            FOR_UNROLL (short j = 0; j < BN / 16; j++) {
                bhi[j] = 0.0f;
                blo[j] = 0.0f;
            }
            threadgroup const half *ws = Ws + (it & 1) * TILE + fc.y * BKP + fc.x;
            threadgroup const float *ds = Ds + (it & 1) * BN;
            FOR_UNROLL (short s = 0; s < NC; s++) {
                device const float *p0 = x0 + k + s * 16;
                device const float *p1 = x1 + k + s * 16;
                const float4 f0 = float4(p0[0], p0[1], p0[2], p0[3]);
                const float4 f1 = float4(p1[0], p1[1], p1[2], p1[3]);
                const half4 h0 = half4(f0), h1 = half4(f1);
                const half4 l0 = half4((f0 - float4(h0)) * 2048.0f);
                const half4 l1 = half4((f1 - float4(h1)) * 2048.0f);
                vec<half, 8> ahi, alo;
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    ahi[c] = h0[c];
                    ahi[4 + c] = h1[c];
                    alo[c] = l0[c];
                    alo[4 + c] = l1[c];
                }
                FOR_UNROLL (short j = 0; j < BN / 16; j += 2) {
                    threadgroup const half *w0 = ws + (j * 16) * BKP + s * 16;
                    threadgroup const half *w1 = w0 + 16 * BKP;
                    vec<half, 8> b0, b1;
                    FOR_UNROLL (short c = 0; c < 4; c++) {
                        b0[c] = w0[c];
                        b0[4 + c] = w0[8 * BKP + c];
                        b1[c] = w1[c];
                        b1[4 + c] = w1[8 * BKP + c];
                    }
                    ds4_core_frag_mma(bhi[j], bhi[j + 1], ahi, b0, b1);
                    ds4_core_frag_mma(blo[j], blo[j + 1], alo, b0, b1);
                }
            }
            FOR_UNROLL (short j = 0; j < BN / 16; j++) {
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    const float sc = ds[j * 16 + fc.x + c];
                    acc[j][c] = fma(fma(blo[j][c], 1.0f / 2048.0f, bhi[j][c]), sc, acc[j][c]);
                    acc[j][4 + c] = fma(fma(blo[j][4 + c], 1.0f / 2048.0f, bhi[j][4 + c]), sc, acc[j][4 + c]);
                }
            }
        }
        if (more) {
            const int nxt = (it + 1) & 1;
            st.store((threadgroup half4 *)(Ws + nxt * TILE + wd));
            if (lc16 == 0) Ds[nxt * BN + lrow] = st.d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rows <= 0) return;
    const int M = args.ne0;
    device float *dst_batch;
    uint64_t ldd;
    if (SPLIT) {
        dst_batch = (device float *)dst + (uint64_t)tgpig.z * (uint64_t)ntok * M;
        ldd = (uint64_t)M;
    } else {
        dst_batch = args.dst_nb1
            ? (device float *)dst + (uint64_t)im * args.dst_nb2
            : (device float *)dst + (uint64_t)im * ntok * M;
        ldd = args.dst_nb1 ? args.dst_nb1 : (uint64_t)M;
    }
    const bool row0 = fc.y < rows;
    const bool row1 = fc.y + 8 < rows;
    device float *d = dst_batch + (uint64_t)(r1 + sm + fc.y) * ldd + r0 + fc.x;
    FOR_UNROLL (short j = 0; j < BN / 16; j++) {
        FOR_UNROLL (short c = 0; c < 4; c++) {
            if (row0) d[j * 16 + c] = ds4_store_value<RB>(acc[j][c]);
            if (row1) d[8 * ldd + j * 16 + c] = ds4_store_value<RB>(acc[j][4 + c]);
        }
    }
}

typedef decltype(kernel_core_mm_staged_exact_q8_0<false>) core_mm_staged_exact_q8_0_t;
template [[host_name("kernel_core_mm_staged_exact_q8_0")]] kernel core_mm_staged_exact_q8_0_t kernel_core_mm_staged_exact_q8_0<false>;
template [[host_name("kernel_core_mm_staged_split_exact_q8_0")]] kernel core_mm_staged_exact_q8_0_t kernel_core_mm_staged_exact_q8_0<true>;
template [[host_name("kernel_core_mm_staged_exact_q8_0_rbf16")]] kernel core_mm_staged_exact_q8_0_t kernel_core_mm_staged_exact_q8_0<false, true>;

template <bool SPLIT, int BM = 32>
kernel void kernel_core_mm_staged_exact_bf16(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        constant int      & k_part,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int BN = 64;
    constexpr int BK = BM == 16 ? 32 : 64;
    constexpr int BKP = BK + 8;
    constexpr int SM = 16;
    constexpr int WN = BM == 64 ? 1 : 2;
    constexpr int SN = BN / WN;
    constexpr int NC = BK / 16;
    constexpr int TILE = BN * BKP;
    threadgroup bfloat Ws[2 * TILE];

    const int im = SPLIT ? 0 : (int)tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;
    const int r1 = tgpig.x * BM;
    const int r0 = tgpig.y * BN;
    const int k0 = SPLIT ? (int)tgpig.z * k_part : 0;
    const int k1 = SPLIT ? k0 + k_part : args.ne00;
    const uint64_t offset0 = (i12 / args.r2) * args.nb02 + (i13 / args.r3) * args.nb03;
    device const char *wrow = srcA + offset0 + args.nb01 * (uint64_t)r0;

    const int lrow = tiitg / NC;
    const int lc16 = tiitg % NC;
    device const ds4_core_block_bf16 *wl0 = (device const ds4_core_block_bf16 *)(wrow + args.nb01 * (uint64_t)lrow);
    device const ds4_core_block_bf16 *wl1 = (device const ds4_core_block_bf16 *)(wrow + args.nb01 * (uint64_t)(lrow + 32));
    const int wd0 = lrow * BKP + lc16 * 16;
    const int wd1 = (lrow + 32) * BKP + lc16 * 16;
    ds4_core_stage_bf16_raw st0, st1;

    const int ntok = args.ne1;
    const int sm = SM * ((int)sgitg / WN);
    const int sn = SN * ((int)sgitg % WN);
    const int rows = min(SM, ntok - r1 - sm);
    const short2 fc = ds4_core_frag_coord(lane);
    const int ldx = (int)(args.nb11 / sizeof(float));
    device const float *xb = (device const float *)(srcB + args.nb12 * i12 + args.nb13 * i13);
    const int t0 = min(r1 + sm + fc.y, ntok - 1);
    const int t1 = min(r1 + sm + fc.y + 8, ntok - 1);
    device const float *x0 = xb + (uint64_t)t0 * ldx + fc.x;
    device const float *x1 = xb + (uint64_t)t1 * ldx + fc.x;

    vec<float, 8> acc[SN / 16];
    FOR_UNROLL (short j = 0; j < SN / 16; j++) acc[j] = 0.0f;

    {
        const int kp = k0 + lc16 * 16;
        st0.fetch(wl0 + kp / 16, 0);
        st1.fetch(wl1 + kp / 16, 0);
        st0.store((threadgroup bfloat4 *)(Ws + wd0));
        st1.store((threadgroup bfloat4 *)(Ws + wd1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = k0, it = 0; k < k1; k += BK, it++) {
        const bool more = k + BK < k1;
        if (more) {
            const int kp = k + BK + lc16 * 16;
            st0.fetch(wl0 + kp / 16, 0);
            st1.fetch(wl1 + kp / 16, 0);
        }
        if (rows > 0) {
            threadgroup const bfloat *ws = Ws + (it & 1) * TILE + (sn + fc.y) * BKP + fc.x;
            FOR_UNROLL (short s = 0; s < NC; s++) {
                device const float *p0 = x0 + k + s * 16;
                device const float *p1 = x1 + k + s * 16;
                const float4 f0 = float4(p0[0], p0[1], p0[2], p0[3]);
                const float4 f1 = float4(p1[0], p1[1], p1[2], p1[3]);
                const bfloat4 h0 = bfloat4(f0), h1 = bfloat4(f1);
                const bfloat4 l0 = bfloat4(f0 - float4(h0));
                const bfloat4 l1 = bfloat4(f1 - float4(h1));
                vec<bfloat, 8> ahi, alo;
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    ahi[c] = h0[c];
                    ahi[4 + c] = h1[c];
                    alo[c] = l0[c];
                    alo[4 + c] = l1[c];
                }
                FOR_UNROLL (short j = 0; j < SN / 16; j += 2) {
                    threadgroup const bfloat *w0 = ws + (j * 16) * BKP + s * 16;
                    threadgroup const bfloat *w1 = w0 + 16 * BKP;
                    vec<bfloat, 8> b0, b1;
                    FOR_UNROLL (short c = 0; c < 4; c++) {
                        b0[c] = w0[c];
                        b0[4 + c] = w0[8 * BKP + c];
                        b1[c] = w1[c];
                        b1[4 + c] = w1[8 * BKP + c];
                    }
                    ds4_core_frag_mma(acc[j], acc[j + 1], ahi, b0, b1);
                    ds4_core_frag_mma(acc[j], acc[j + 1], alo, b0, b1);
                }
            }
        }
        if (more) {
            threadgroup bfloat *wn = Ws + ((it + 1) & 1) * TILE;
            st0.store((threadgroup bfloat4 *)(wn + wd0));
            st1.store((threadgroup bfloat4 *)(wn + wd1));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rows <= 0) return;
    const int M = args.ne0;
    device float *dst_batch;
    uint64_t ldd;
    if (SPLIT) {
        dst_batch = (device float *)dst + (uint64_t)tgpig.z * (uint64_t)ntok * M;
        ldd = (uint64_t)M;
    } else {
        dst_batch = args.dst_nb1
            ? (device float *)dst + (uint64_t)im * args.dst_nb2
            : (device float *)dst + (uint64_t)im * ntok * M;
        ldd = args.dst_nb1 ? args.dst_nb1 : (uint64_t)M;
    }
    const bool row0 = fc.y < rows;
    const bool row1 = fc.y + 8 < rows;
    device float *d = dst_batch + (uint64_t)(r1 + sm + fc.y) * ldd + r0 + sn + fc.x;
    FOR_UNROLL (short j = 0; j < SN / 16; j++) {
        FOR_UNROLL (short c = 0; c < 4; c++) {
            if (row0) d[j * 16 + c] = acc[j][c];
            if (row1) d[8 * ldd + j * 16 + c] = acc[j][4 + c];
        }
    }
}

typedef decltype(kernel_core_mm_staged_exact_bf16<false, 16>) core_mm_staged_exact_bf16_t;
template [[host_name("kernel_core_mm_staged_bm16_exact_bf16")]] kernel core_mm_staged_exact_bf16_t kernel_core_mm_staged_exact_bf16<false, 16>;
template [[host_name("kernel_core_mm_staged_bm16_split_exact_bf16")]] kernel core_mm_staged_exact_bf16_t kernel_core_mm_staged_exact_bf16<true, 16>;
template [[host_name("kernel_core_mm_staged_bm32_exact_bf16")]] kernel core_mm_staged_exact_bf16_t kernel_core_mm_staged_exact_bf16<false, 32>;
template [[host_name("kernel_core_mm_staged_bm32_split_exact_bf16")]] kernel core_mm_staged_exact_bf16_t kernel_core_mm_staged_exact_bf16<true, 32>;

typedef decltype(kernel_core_mm_tile<block_q8_0, 2, dequantize_q8_0_pairs>) core_mm_tile_t;
typedef decltype(kernel_core_mm_staged<block_q8_0, 2, ds4_core_stage_q8_0, false>) core_mm_staged_t;

typedef ds4_core_stage_deq<ds4_dense_block_q4_0, dequantize_dense_q4_0>    ds4_core_stage_q4_0;
typedef ds4_core_stage_deq<ds4_dense_block_q4_K, dequantize_dense_q4_K>    ds4_core_stage_q4_K;
typedef ds4_core_stage_deq<ds4_dense_block_q5_K, dequantize_dense_q5_K>    ds4_core_stage_q5_K;
typedef ds4_core_stage_deq<ds4_dense_block_q6_K, dequantize_dense_q6_K>    ds4_core_stage_q6_K;
typedef ds4_core_stage_deq<half4x4,              dequantize_f16>           ds4_core_stage_f16;
typedef ds4_core_stage_deq<ds4_core_block_bf16,  ds4_core_dequantize_bf16> ds4_core_stage_bf16;
typedef ds4_core_stage_deq<float4x4,             ds4_core_dequantize_f32>  ds4_core_stage_f32;

#define DS4_CORE_MM(fmt, block, nl, deq, stage) \
template [[host_name("kernel_core_mm_" fmt "_n32")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32,  half, half4x4, block, nl, deq, float, float4x4, half>; \
template [[host_name("kernel_core_mm_" fmt "_n64")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64,  half, half4x4, block, nl, deq, float, float4x4, half>; \
template [[host_name("kernel_core_mm_" fmt "_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, block, nl, deq, float, float4x4, half>; \
template [[host_name("kernel_core_mm_tile_" fmt)]]    kernel core_mm_tile_t kernel_core_mm_tile<block, nl, deq>; \
template [[host_name("kernel_core_mm_staged_" fmt)]]       kernel core_mm_staged_t kernel_core_mm_staged<block, nl, stage, false>; \
template [[host_name("kernel_core_mm_staged_split_" fmt)]] kernel core_mm_staged_t kernel_core_mm_staged<block, nl, stage, true>; \
template [[host_name("kernel_core_mm_staged_bm32_" fmt)]]       kernel core_mm_staged_t kernel_core_mm_staged<block, nl, stage, false, false, half, 32>; \
template [[host_name("kernel_core_mm_staged_bm32_split_" fmt)]] kernel core_mm_staged_t kernel_core_mm_staged<block, nl, stage, true,  false, half, 32>; \
template [[host_name("kernel_core_mm_staged_bm16_" fmt)]]       kernel core_mm_staged_t kernel_core_mm_staged<block, nl, stage, false, false, half, 16>; \
template [[host_name("kernel_core_mm_staged_bm16_split_" fmt)]] kernel core_mm_staged_t kernel_core_mm_staged<block, nl, stage, true,  false, half, 16>;

DS4_CORE_MM("q8_0", block_q8_0,           2,  dequantize_q8_0_pairs,    ds4_core_stage_q8_0)
DS4_CORE_MM("q4_0", ds4_dense_block_q4_0, 2,  dequantize_dense_q4_0,    ds4_core_stage_q4_0)
DS4_CORE_MM("q4_K", ds4_dense_block_q4_K, 16, dequantize_dense_q4_K,    ds4_core_stage_q4_K)
DS4_CORE_MM("q5_K", ds4_dense_block_q5_K, 16, dequantize_dense_q5_K,    ds4_core_stage_q5_K)
DS4_CORE_MM("q6_K", ds4_dense_block_q6_K, 16, dequantize_dense_q6_K,    ds4_core_stage_q6_K)
DS4_CORE_MM("f16",  half4x4,              1,  dequantize_f16,           ds4_core_stage_f16)
DS4_CORE_MM("bf16", ds4_core_block_bf16,  1,  ds4_core_dequantize_bf16, ds4_core_stage_bf16)
DS4_CORE_MM("f32",  float4x4,             1,  ds4_core_dequantize_f32,  ds4_core_stage_f32)

#define DS4_CORE_MM_RBF16(fmt, block, nl, deq, stage) \
template [[host_name("kernel_core_mm_" fmt "_n32_rbf16")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32,  half, half4x4, block, nl, deq, float, float4x4, half, 4, true>; \
template [[host_name("kernel_core_mm_" fmt "_n64_rbf16")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64,  half, half4x4, block, nl, deq, float, float4x4, half, 4, true>; \
template [[host_name("kernel_core_mm_" fmt "_n128_rbf16")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, block, nl, deq, float, float4x4, half, 4, true>; \
template [[host_name("kernel_core_mm_tile_" fmt "_rbf16")]]   kernel core_mm_tile_t kernel_core_mm_tile<block, nl, deq, true>; \
template [[host_name("kernel_core_mm_staged_" fmt "_rbf16")]] kernel core_mm_staged_t kernel_core_mm_staged<block, nl, stage, false, true>; \
template [[host_name("kernel_core_mm_staged_bm32_" fmt "_rbf16")]] kernel core_mm_staged_t kernel_core_mm_staged<block, nl, stage, false, true, half, 32>; \
template [[host_name("kernel_core_mm_staged_bm16_" fmt "_rbf16")]] kernel core_mm_staged_t kernel_core_mm_staged<block, nl, stage, false, true, half, 16>;

DS4_CORE_MM_RBF16("q8_0", block_q8_0, 2, dequantize_q8_0_pairs, ds4_core_stage_q8_0)

template [[host_name("kernel_core_mm_q4_K_n128_w8")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, half, 8>;

template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;

typedef decltype(kernel_core_mm_staged<ds4_core_block_bf16, 1, ds4_core_stage_bf16_raw, false, false, bfloat>) core_mm_staged_bf16_t;
template [[host_name("kernel_core_mm_staged_bf16_bf16")]] kernel core_mm_staged_bf16_t kernel_core_mm_staged<ds4_core_block_bf16, 1, ds4_core_stage_bf16_raw, false, false, bfloat>;
template [[host_name("kernel_core_mm_staged_split_bf16_bf16")]] kernel core_mm_staged_bf16_t kernel_core_mm_staged<ds4_core_block_bf16, 1, ds4_core_stage_bf16_raw, true, false, bfloat>;
template [[host_name("kernel_core_mm_staged_bm32_bf16_bf16")]] kernel core_mm_staged_bf16_t kernel_core_mm_staged<ds4_core_block_bf16, 1, ds4_core_stage_bf16_raw, false, false, bfloat, 32>;
template [[host_name("kernel_core_mm_staged_bm32_split_bf16_bf16")]] kernel core_mm_staged_bf16_t kernel_core_mm_staged<ds4_core_block_bf16, 1, ds4_core_stage_bf16_raw, true, false, bfloat, 32>;
template [[host_name("kernel_core_mm_staged_bm16_bf16_bf16")]] kernel core_mm_staged_bf16_t kernel_core_mm_staged<ds4_core_block_bf16, 1, ds4_core_stage_bf16_raw, false, false, bfloat, 16>;
template [[host_name("kernel_core_mm_staged_bm16_split_bf16_bf16")]] kernel core_mm_staged_bf16_t kernel_core_mm_staged<ds4_core_block_bf16, 1, ds4_core_stage_bf16_raw, true, false, bfloat, 16>;
#endif

template <bool RB>
kernel void kernel_core_mm_splitk_sum_impl(
        device const float * part,
        device       float * out,
        constant uint4     & p,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.x || gid.y >= p.y) return;
    const uint64_t i = (uint64_t)gid.y * p.x + gid.x;
    const uint64_t stride = (uint64_t)p.x * p.y;
    float s = part[i];
    for (uint z = 1; z < p.z; z++) s += part[i + z * stride];
    out[(uint64_t)gid.y * p.w + gid.x] = RB ? ds4_round_bf16(s) : s;
}

typedef decltype(kernel_core_mm_splitk_sum_impl<false>) core_mm_splitk_sum_t;
template [[host_name("kernel_core_mm_splitk_sum")]] kernel core_mm_splitk_sum_t kernel_core_mm_splitk_sum_impl<false>;
template [[host_name("kernel_core_mm_splitk_sum_rbf16")]] kernel core_mm_splitk_sum_t kernel_core_mm_splitk_sum_impl<true>;

template <uint BM, bool SPLIT>
kernel void kernel_core_mm_bf16_bf16_m3(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        constant int      & k_part,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint BKP = 36u;
    constexpr uint SM = 32u;
    constexpr uint SN = BM == 64u ? 32u : 16u;
    constexpr uint MT = SM / 8u;
    constexpr uint NT_SG = SN / 8u;
    alignas(16) threadgroup float Ws[BN * BKP];
    alignas(16) threadgroup float Xs[BM * BKP];

    const int im = SPLIT ? 0 : (int)tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;
    const uint r1 = tgpig.x * BM;
    const uint r0 = tgpig.y * BN;
    const uint ntok = (uint)args.ne1;
    if (r1 >= ntok) return;
    const uint n_tile = min(BM, ntok - r1);
    const uint k0 = SPLIT ? tgpig.z * (uint)k_part : 0u;
    const uint k1 = SPLIT ? k0 + (uint)k_part : (uint)args.ne00;
    const uint64_t offset0 = (uint64_t)(i12 / args.r2) * args.nb02 + (uint64_t)(i13 / args.r3) * args.nb03;
    device const char *wrow = srcA + offset0 + args.nb01 * (uint64_t)r0;
    const uint ldx = (uint)(args.nb11 / sizeof(bfloat));
    device const bfloat *xb = (device const bfloat *)(srcB + args.nb12 * (uint64_t)i12 + args.nb13 * (uint64_t)i13);

    const uint lrow = (uint)tiitg >> 2u;
    const uint c8 = ((uint)tiitg & 3u) * 8u;
    device const bfloat *wr0 = (device const bfloat *)(wrow + args.nb01 * (uint64_t)lrow);
    device const bfloat *wr1 = (device const bfloat *)(wrow + args.nb01 * (uint64_t)(lrow + 32u));
    const bool x0_valid = r1 + lrow < ntok;
    const bool x1_valid = BM == 64u && (r1 + lrow + 32u < ntok);
    device const bfloat *xr0 = xb + (uint64_t)min(r1 + lrow, ntok - 1u) * ldx;
    device const bfloat *xr1 = xb + (uint64_t)min(r1 + lrow + 32u, ntok - 1u) * ldx;

    const uint tm = BM == 64u ? ((uint)sgitg >> 1u) * 32u : 0u;
    const uint tn = BM == 64u ? ((uint)sgitg & 1u) * 32u : (uint)sgitg * 16u;
    const uint sg_rows = n_tile > tm ? min(SM, n_tile - tm) : 0u;
    const uint m_tiles = (sg_rows + 7u) >> 3u;

    simdgroup_float8x8 acc[MT][NT_SG];
    FOR_UNROLL (uint m = 0; m < MT; m++) {
        FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
            acc[m][n] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    bfloat4 w0a = *(device const bfloat4 *)(wr0 + k0 + c8);
    bfloat4 w0b = *(device const bfloat4 *)(wr0 + k0 + c8 + 4u);
    bfloat4 w1a = *(device const bfloat4 *)(wr1 + k0 + c8);
    bfloat4 w1b = *(device const bfloat4 *)(wr1 + k0 + c8 + 4u);
    bfloat4 x0a = x0_valid ? *(device const bfloat4 *)(xr0 + k0 + c8) : bfloat4(0);
    bfloat4 x0b = x0_valid ? *(device const bfloat4 *)(xr0 + k0 + c8 + 4u) : bfloat4(0);
    bfloat4 x1a = bfloat4(0), x1b = bfloat4(0);
    if constexpr (BM == 64u) {
        if (x1_valid) {
            x1a = *(device const bfloat4 *)(xr1 + k0 + c8);
            x1b = *(device const bfloat4 *)(xr1 + k0 + c8 + 4u);
        }
    }
    *(threadgroup float4 *)(Ws + lrow * BKP + c8) = float4(w0a);
    *(threadgroup float4 *)(Ws + lrow * BKP + c8 + 4u) = float4(w0b);
    *(threadgroup float4 *)(Ws + (lrow + 32u) * BKP + c8) = float4(w1a);
    *(threadgroup float4 *)(Ws + (lrow + 32u) * BKP + c8 + 4u) = float4(w1b);
    *(threadgroup float4 *)(Xs + lrow * BKP + c8) = float4(x0a);
    *(threadgroup float4 *)(Xs + lrow * BKP + c8 + 4u) = float4(x0b);
    if constexpr (BM == 64u) {
        *(threadgroup float4 *)(Xs + (lrow + 32u) * BKP + c8) = float4(x1a);
        *(threadgroup float4 *)(Xs + (lrow + 32u) * BKP + c8 + 4u) = float4(x1b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = k0; k < k1; k += BK) {
        const bool more = k + BK < k1;
        if (more) {
            const uint kn = k + BK;
            w0a = *(device const bfloat4 *)(wr0 + kn + c8);
            w0b = *(device const bfloat4 *)(wr0 + kn + c8 + 4u);
            w1a = *(device const bfloat4 *)(wr1 + kn + c8);
            w1b = *(device const bfloat4 *)(wr1 + kn + c8 + 4u);
            x0a = x0_valid ? *(device const bfloat4 *)(xr0 + kn + c8) : bfloat4(0);
            x0b = x0_valid ? *(device const bfloat4 *)(xr0 + kn + c8 + 4u) : bfloat4(0);
            if constexpr (BM == 64u) {
                x1a = x1_valid ? *(device const bfloat4 *)(xr1 + kn + c8) : bfloat4(0);
                x1b = x1_valid ? *(device const bfloat4 *)(xr1 + kn + c8 + 4u) : bfloat4(0);
            }
        }
        if (m_tiles > 0u) {
            FOR_UNROLL (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_float8x8 mb[NT_SG];
                FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
                    simdgroup_load(mb[n], Ws + (tn + n * 8u) * BKP + kk, BKP, ulong2(0, 0), true);
                }
                FOR_UNROLL (uint m = 0; m < MT; m++) {
                    if (m < m_tiles) {
                        simdgroup_float8x8 ma;
                        simdgroup_load(ma, Xs + (tm + m * 8u) * BKP + kk, BKP, ulong2(0, 0), false);
                        FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
                            simdgroup_multiply_accumulate(acc[m][n], ma, mb[n], acc[m][n]);
                        }
                    }
                }
            }
        }
        if (more) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup float4 *)(Ws + lrow * BKP + c8) = float4(w0a);
            *(threadgroup float4 *)(Ws + lrow * BKP + c8 + 4u) = float4(w0b);
            *(threadgroup float4 *)(Ws + (lrow + 32u) * BKP + c8) = float4(w1a);
            *(threadgroup float4 *)(Ws + (lrow + 32u) * BKP + c8 + 4u) = float4(w1b);
            *(threadgroup float4 *)(Xs + lrow * BKP + c8) = float4(x0a);
            *(threadgroup float4 *)(Xs + lrow * BKP + c8 + 4u) = float4(x0b);
            if constexpr (BM == 64u) {
                *(threadgroup float4 *)(Xs + (lrow + 32u) * BKP + c8) = float4(x1a);
                *(threadgroup float4 *)(Xs + (lrow + 32u) * BKP + c8 + 4u) = float4(x1b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint M = (uint)args.ne0;
    device float *dst_batch;
    uint64_t ldd;
    if (SPLIT) {
        dst_batch = (device float *)dst + (uint64_t)tgpig.z * (uint64_t)ntok * M;
        ldd = (uint64_t)M;
    } else {
        dst_batch = args.dst_nb1
            ? (device float *)dst + (uint64_t)im * args.dst_nb2
            : (device float *)dst + (uint64_t)im * ntok * M;
        ldd = args.dst_nb1 ? args.dst_nb1 : (uint64_t)M;
    }

    if (r1 + BM <= ntok) {
        FOR_UNROLL (uint m = 0; m < MT; m++) {
            FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
                simdgroup_store(acc[m][n],
                                dst_batch + (uint64_t)(r1 + tm + m * 8u) * ldd + r0 + tn + n * 8u,
                                ldd, ulong2(0, 0), false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *Cs = Xs + (uint)sgitg * (8u * SN);
        FOR_UNROLL (uint m = 0; m < MT; m++) {
            if (m < m_tiles) {
                const uint row_m = r1 + tm + m * 8u;
                FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
                    simdgroup_store(acc[m][n], Cs + n * 8u, SN, ulong2(0, 0), false);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint live = min(8u, ntok - row_m);
                for (uint idx = lane; idx < live * SN; idx += 32u) {
                    const uint rr = idx / SN, cc = idx % SN;
                    dst_batch[(uint64_t)(row_m + rr) * ldd + r0 + tn + cc] = Cs[rr * SN + cc];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

typedef decltype(kernel_core_mm_bf16_bf16_m3<32u, false>) core_mm_bf16_m3_t;
template [[host_name("kernel_core_mm_bf16_bf16_m3_bm32")]] kernel core_mm_bf16_m3_t kernel_core_mm_bf16_bf16_m3<32u, false>;
template [[host_name("kernel_core_mm_split_bf16_bf16_m3_bm32")]] kernel core_mm_bf16_m3_t kernel_core_mm_bf16_bf16_m3<32u, true>;
template [[host_name("kernel_core_mm_bf16_bf16_m3_bm64")]] kernel core_mm_bf16_m3_t kernel_core_mm_bf16_bf16_m3<64u, false>;
template [[host_name("kernel_core_mm_split_bf16_bf16_m3_bm64")]] kernel core_mm_bf16_m3_t kernel_core_mm_bf16_bf16_m3<64u, true>;
