constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];

constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];

constant bool  FC_mul_mv_q6k_opt [[function_constant(FC_MUL_MV + 3)]];

struct ds4_metal_args_mul_mv {
    int ne00;
    int ne01;
    int ne02;
    ulong nb00;
    ulong nb01;
    ulong nb02;
    ulong nb03;
    int ne10;
    int ne11;
    int ne12;
    ulong nb10;
    ulong nb11;
    ulong nb12;
    ulong nb13;
    int ne0;
    int ne1;
    int nr0;
    short r2;
    short r3;
};

struct ds4_metal_args_compressor_pair_store {
    uint32_t width;
    uint32_t ratio;
    uint32_t pos;
    uint32_t ape_type;
};

struct ds4_metal_args_mul_mm {
    int32_t ne00;
    int32_t ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne0;
    int32_t ne1;
    int16_t r2;
    int16_t r3;
    uint64_t dst_nb1;
    uint64_t dst_nb2;
};

struct ds4_metal_args_mul_mv_ext {
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne10;
    int32_t ne11;
    int32_t ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne0;
    int32_t ne1;
    int16_t r2;
    int16_t r3;
};

struct ds4_metal_args_affine_q4_lane {
    uint32_t k;
    uint32_t n;
    uint32_t m;
    uint32_t groups;
};

struct ds4_metal_args_mv_rows {
    uint rows;
    uint dst_stride;
};

template<short NR0, bool RB = false>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        short nsg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    if (nsg == 1) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row < ne01) {
                const float tot = simd_sum(sumf[row]);
                if (tiisg == 0) {
                    dst_f32[r0 + row] = ds4_store_value<RB>(tot);
                }
            }
        }
        (void)shmem;
        return;
    }

    threadgroup float * shmem_f32[NR0];

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;
        sumf[row] = simd_sum(sumf[row]);
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row < ne01) {
                const float v = tiisg < (ushort)nsg ? shmem_f32[row][tiisg] : 0.0f;
                const float tot = simd_sum(v);

                if (tiisg == 0) {
                    dst_f32[r0 + row] = ds4_store_value<RB>(tot);
                }
            }
        }
    }
}

static inline float core_q8_0_block_dot(device const block_q8_0 *xb, short il, thread const float *yl) {
    device const int8_t *qs = xb->qs + il * 8;
#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
    const char4 q0 = char4(*(device const packed_char4 *)qs);
    const char4 q1 = char4(*(device const packed_char4 *)(qs + 4));
    float sumq = 0.f;
    sumq += (float)q0.x * yl[0];
    sumq += (float)q0.y * yl[1];
    sumq += (float)q0.z * yl[2];
    sumq += (float)q0.w * yl[3];
    sumq += (float)q1.x * yl[4];
    sumq += (float)q1.y * yl[5];
    sumq += (float)q1.z * yl[6];
    sumq += (float)q1.w * yl[7];
    return sumq * xb->d;
#else
    float sumq = 0.f;
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        sumq += qs[i] * yl[i];
    }
    return sumq * xb->d;
#endif
}

template<short NR0, typename args_t, bool RB = false>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int weight_row = row == 0 ? r0 : min(r0 + row, args.ne01 - 1);
        const uint64_t offset0 = weight_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
        const float4 y0 = float4(*(device const packed_float4 *)yb);
        const float4 y1 = float4(*(device const packed_float4 *)(yb + 4));
        yl[0] = y0.x; yl[1] = y0.y; yl[2] = y0.z; yl[3] = y0.w;
        yl[4] = y1.x; yl[5] = y1.y; yl[6] = y1.z; yl[7] = y1.w;
#else
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }
#endif

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += core_q8_0_block_dot(&ax[row][ib], il, yl);
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0, RB>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, NSG, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_rbf16")]]
kernel void kernel_mul_mv_q8_0_f32_rbf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q8_0_f32_grid_rows(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(
        args, src0, src1, dst, shmem, uint3(tgpig.y, tgpig.x, tgpig.z), tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_multi3")]]
kernel void kernel_mul_mv_q8_0_f32_multi3(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        constant ds4_metal_args_mul_mv & args2,
        device const char * src0_0,
        device const char * src0_1,
        device const char * src0_2,
        device const char * src1_0,
        device const char * src1_1,
        device const char * src1_2,
        device       char * dst_0,
        device       char * dst_1,
        device       char * dst_2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint which = tgpig.z;
    tgpig.z = 0;
    ds4_metal_args_mul_mv args = args0;
    device const char * src0 = src0_0;
    device const char * src1 = src1_0;
    device       char * dst  = dst_0;
    if (which == 1u) {
        args = args1; src0 = src0_1; src1 = src1_1; dst = dst_1;
    } else if (which == 2u) {
        args = args2; src0 = src0_2; src1 = src1_2; dst = dst_2;
    }
    if ((int)(tgpig.x * N_R0_Q8_0) >= args.ne01) return;
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, ds4_metal_args_mul_mv>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_multi3_rows")]]
kernel void kernel_mul_mv_q8_0_f32_multi3_rows(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        constant ds4_metal_args_mul_mv & args2,
        device const char * src0_0,
        device const char * src0_1,
        device const char * src0_2,
        device const char * src1_0,
        device const char * src1_1,
        device const char * src1_2,
        device       char * dst_0,
        device       char * dst_1,
        device       char * dst_2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint which = tgpig.z;
    const uint3 pos = uint3(tgpig.y, tgpig.x, 0u);
    ds4_metal_args_mul_mv args = args0;
    device const char * src0 = src0_0;
    device const char * src1 = src1_0;
    device       char * dst  = dst_0;
    if (which == 1u) {
        args = args1; src0 = src0_1; src1 = src1_1; dst = dst_1;
    } else if (which == 2u) {
        args = args2; src0 = src0_2; src1 = src1_2; dst = dst_2;
    }
    if ((int)(pos.x * N_R0_Q8_0) >= args.ne01) return;
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, ds4_metal_args_mul_mv>(args, src0, src1, dst, shmem, pos, tiisg, sgitg);
}

#define DS4_Q8_0_MULTI3_TOK(T_) \
[[host_name("kernel_mul_mv_q8_0_f32_multi3_tok" #T_)]] \
kernel void kernel_mul_mv_q8_0_f32_multi3_tok##T_( \
        constant ds4_metal_args_mul_mv & args0, \
        constant ds4_metal_args_mul_mv & args1, \
        constant ds4_metal_args_mul_mv & args2, \
        device const char * src0_0, \
        device const char * src0_1, \
        device const char * src0_2, \
        device const char * src1_0, \
        device const char * src1_1, \
        device const char * src1_2, \
        device       char * dst_0, \
        device       char * dst_1, \
        device       char * dst_2, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    const uint which = tgpig.z; \
    const uint3 pos = uint3(tgpig.x, 0u, 0u); \
    ds4_metal_args_mul_mv args = args0; \
    device const char * src0 = src0_0; \
    device const char * src1 = src1_0; \
    device       char * dst  = dst_0; \
    if (which == 1u) { \
        args = args1; src0 = src0_1; src1 = src1_1; dst = dst_1; \
    } else if (which == 2u) { \
        args = args2; src0 = src0_2; src1 = src1_2; dst = dst_2; \
    } \
    if ((int)(pos.x * N_R0_Q8_0) >= args.ne01) return; \
    kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T_, false, ds4_metal_args_mul_mv>( \
        args, (uint)args.ne0, src0, src1, dst, shmem, pos, tiisg, sgitg); \
}

static inline void core_q8_0_load8(device const int8_t * qs, thread float * q) {
#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
    const float4 q0 = float4(char4(*(device const packed_char4 *)qs));
    const float4 q1 = float4(char4(*(device const packed_char4 *)(qs + 4)));
    q[0] = q0.x; q[1] = q0.y; q[2] = q0.z; q[3] = q0.w;
    q[4] = q1.x; q[5] = q1.y; q[6] = q1.z; q[7] = q1.w;
#else
    FOR_UNROLL (short i = 0; i < 8; ++i) q[i] = qs[i];
#endif
}

static inline void core_f32_load8(device const float * yb, thread float * yl) {
#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
    const float4 y0 = float4(*(device const packed_float4 *)yb);
    const float4 y1 = float4(*(device const packed_float4 *)(yb + 4));
    yl[0] = y0.x; yl[1] = y0.y; yl[2] = y0.z; yl[3] = y0.w;
    yl[4] = y1.x; yl[5] = y1.y; yl[6] = y1.z; yl[7] = y1.w;
#else
    FOR_UNROLL (short i = 0; i < 8; ++i) yl[i] = yb[i];
#endif
}

template<short NR0, short T, bool RB = false, typename ArgsT = constant ds4_metal_args_mul_mv &>
void kernel_mul_mv_q8_0_f32_tok_impl(
        ArgsT args,
        uint dst_stride,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int)row, args.ne01 - 1);
        ax[row] = (device const block_q8_0 *) ((device char *) src0 + (uint64_t)rr*args.nb01);
    }

    float sumf[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t)
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f;

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        if constexpr (T <= 4) {
            float yl[T][NQ];
            FOR_UNROLL (short t = 0; t < T; ++t) {
                device const float * yb = (device const float *) (src1 + (uint64_t)t*args.nb11) +
                                          ib*QK8_0 + il*NQ;
                core_f32_load8(yb, yl[t]);
            }
            FOR_UNROLL (short row = 0; row < NR0; row++) {
                float q[NQ];
                core_q8_0_load8(ax[row][ib].qs + il*NQ, q);
                const float d = ax[row][ib].d;
                FOR_UNROLL (short t = 0; t < T; ++t) {
                    float sumq = 0.f;
                    FOR_UNROLL (short i = 0; i < NQ; ++i) sumq += q[i] * yl[t][i];
                    sumf[t][row] += sumq*d;
                }
            }
        } else {
#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
            if constexpr (NR0 <= 4) {
                float q[NR0][NQ];
                float d[NR0];
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    core_q8_0_load8(ax[row][ib].qs + il*NQ, q[row]);
                    d[row] = ax[row][ib].d;
                }
                FOR_UNROLL (short t = 0; t < T; ++t) {
                    device const float * yb = (device const float *) (src1 + (uint64_t)t*args.nb11) +
                                              ib*QK8_0 + il*NQ;
                    float yl[NQ];
                    core_f32_load8(yb, yl);
                    FOR_UNROLL (short row = 0; row < NR0; ++row) {
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NQ; ++i) sumq += q[row][i] * yl[i];
                        sumf[t][row] += sumq*d[row];
                    }
                }
            } else {
                FOR_UNROLL (short row = 0; row < NR0; row++) {
                    float q[NQ];
                    core_q8_0_load8(ax[row][ib].qs + il*NQ, q);
                    const float d = ax[row][ib].d;
                    FOR_UNROLL (short t = 0; t < T; ++t) {
                        device const float * yb = (device const float *) (src1 + (uint64_t)t*args.nb11) +
                                                  ib*QK8_0 + il*NQ;
                        float yl[NQ];
                        core_f32_load8(yb, yl);
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NQ; ++i) sumq += q[i] * yl[i];
                        sumf[t][row] += sumq*d;
                    }
                }
            }
#else
            FOR_UNROLL (short row = 0; row < NR0; row++) {
                device const int8_t * qs = ax[row][ib].qs + il*NQ;
                float q[NQ];
                FOR_UNROLL (short i = 0; i < NQ; ++i) q[i] = qs[i];
                const float d = ax[row][ib].d;
                FOR_UNROLL (short t = 0; t < T; ++t) {
                    device const float * yb = (device const float *) (src1 + (uint64_t)t*args.nb11) +
                                              ib*QK8_0 + il*NQ;
                    float sumq = 0.f;
                    FOR_UNROLL (short i = 0; i < NQ; ++i) sumq += q[i] * yb[i];
                    sumf[t][row] += sumq*d;
                }
            }
#endif
        }
    }

    if (NSG == 1) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device float * dst_f32 = (device float *) dst + (uint64_t)t*dst_stride;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + row < args.ne01) {
                    const float tot = simd_sum(sumf[t][row]);
                    if (tiisg == 0) dst_f32[r0 + row] = ds4_store_value<RB>(tot);
                }
            }
        }
        (void)shmem;
        return;
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] = simd_sum(sumf[t][row]);
            if (tiisg == 0) sh[(t*NR0 + row)*NW + sgitg] = sumf[t][row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device float * dst_f32 = (device float *) dst + (uint64_t)t*dst_stride;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + row < args.ne01) {
                    const float v = tiisg < (ushort)NSG ? sh[(t*NR0 + row)*NW + tiisg] : 0.0f;
                    const float tot = simd_sum(v);
                    if (tiisg == 0) dst_f32[r0 + row] = ds4_store_value<RB>(tot);
                }
            }
        }
    }
}

#define DS4_Q8_0_TOK(T_) \
[[host_name("kernel_mul_mv_q8_0_f32_tok" #T_)]] \
kernel void kernel_mul_mv_q8_0_f32_tok##T_( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T_>(args, (uint)args.ne0, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}

DS4_Q8_0_TOK(2) DS4_Q8_0_TOK(3) DS4_Q8_0_TOK(4) DS4_Q8_0_TOK(5)
DS4_Q8_0_TOK(6) DS4_Q8_0_TOK(7) DS4_Q8_0_TOK(8)

#define DS4_Q8_0_TOK_R8(T_) \
[[host_name("kernel_mul_mv_q8_0_f32_tok" #T_ "_r8")]] \
kernel void kernel_mul_mv_q8_0_f32_tok##T_##_r8( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_tok_impl<8, T_>(args, (uint)args.ne0, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}

DS4_Q8_0_TOK_R8(2) DS4_Q8_0_TOK_R8(3) DS4_Q8_0_TOK_R8(4) DS4_Q8_0_TOK_R8(5)
DS4_Q8_0_TOK_R8(6) DS4_Q8_0_TOK_R8(7) DS4_Q8_0_TOK_R8(8)

#define DS4_Q8_0_TOK_RBF16(T_, NAME_, NR0_) \
[[host_name("kernel_mul_mv_q8_0_f32_tok" #T_ NAME_ "_rbf16")]] \
kernel void kernel_mul_mv_q8_0_f32_tok##T_##_##NR0_##_rbf16( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_tok_impl<NR0_, T_, true>(args, (uint)args.ne0, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}

DS4_Q8_0_TOK_RBF16(2, "", N_R0_Q8_0) DS4_Q8_0_TOK_RBF16(3, "", N_R0_Q8_0) DS4_Q8_0_TOK_RBF16(4, "", N_R0_Q8_0)
DS4_Q8_0_TOK_RBF16(5, "", N_R0_Q8_0) DS4_Q8_0_TOK_RBF16(6, "", N_R0_Q8_0) DS4_Q8_0_TOK_RBF16(7, "", N_R0_Q8_0)
DS4_Q8_0_TOK_RBF16(8, "", N_R0_Q8_0)
DS4_Q8_0_TOK_RBF16(2, "_r8", 8) DS4_Q8_0_TOK_RBF16(3, "_r8", 8) DS4_Q8_0_TOK_RBF16(4, "_r8", 8)
DS4_Q8_0_TOK_RBF16(5, "_r8", 8) DS4_Q8_0_TOK_RBF16(6, "_r8", 8) DS4_Q8_0_TOK_RBF16(7, "_r8", 8)
DS4_Q8_0_TOK_RBF16(8, "_r8", 8)

#define DS4_Q8_0_TOK_S(T_) \
[[host_name("kernel_mul_mv_q8_0_f32_tok" #T_ "_s")]] \
kernel void kernel_mul_mv_q8_0_f32_tok##T_##_s( \
        constant ds4_metal_args_mul_mv & args, \
        constant uint & dst_stride, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T_>(args, dst_stride, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}

DS4_Q8_0_TOK_S(2) DS4_Q8_0_TOK_S(3) DS4_Q8_0_TOK_S(4) DS4_Q8_0_TOK_S(5)
DS4_Q8_0_TOK_S(6) DS4_Q8_0_TOK_S(7) DS4_Q8_0_TOK_S(8)

DS4_Q8_0_MULTI3_TOK(2) DS4_Q8_0_MULTI3_TOK(3) DS4_Q8_0_MULTI3_TOK(4) DS4_Q8_0_MULTI3_TOK(5)
DS4_Q8_0_MULTI3_TOK(6) DS4_Q8_0_MULTI3_TOK(7) DS4_Q8_0_MULTI3_TOK(8)

template<short RMAX, short NR0, bool RB, bool PACKED = false>
void kernel_mul_mv_q8_0_f32_rows_impl(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mv_rows & ra,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const short sg = sgitg;

    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;
    const short row_base = (short)(tgpig.y * RMAX);
    const short rows = min(RMAX, (short)((int)ra.rows - (int)row_base));
    if (rows <= 0) return;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax[row] = (device const block_q8_0 *) (src0 + (uint64_t)min(r0 + row, args.ne01 - 1)*args.nb01);
    }

    float sumf[RMAX][NR0];
    FOR_UNROLL (short t = 0; t < RMAX; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] = 0.f;
        }
    }

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sg*NQ + ix;

#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
    if constexpr (PACKED) {
        if (rows == RMAX) {
            for (int ib = ib0; ib < nb; ib += NSG*NQ) {
                char4 qa[NR0], qb[NR0];
                float d[NR0];
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    device const int8_t * qs = ax[row][ib].qs + il*NQ;
                    qa[row] = char4(*(device const packed_char4 *)qs);
                    qb[row] = char4(*(device const packed_char4 *)(qs + 4));
                    d[row] = ax[row][ib].d;
                }
                FOR_UNROLL (short t = 0; t < RMAX; ++t) {
                    device const float * yb = (device const float *) (src1 + (uint64_t)(row_base + t)*args.nb11) + ib*QK8_0 + il*NQ;
                    float yl[NQ];
                    core_f32_load8(yb, yl);
                    FOR_UNROLL (short row = 0; row < NR0; ++row) {
                        const float4 q0 = float4(qa[row]);
                        const float4 q1 = float4(qb[row]);
                        float sumq = 0.f;
                        sumq += q0.x * yl[0];
                        sumq += q0.y * yl[1];
                        sumq += q0.z * yl[2];
                        sumq += q0.w * yl[3];
                        sumq += q1.x * yl[4];
                        sumq += q1.y * yl[5];
                        sumq += q1.z * yl[6];
                        sumq += q1.w * yl[7];
                        sumf[t][row] += sumq*d[row];
                    }
                }
            }
        } else {
            for (int ib = ib0; ib < nb; ib += NSG*NQ) {
                char4 qa[NR0], qb[NR0];
                float d[NR0];
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    device const int8_t * qs = ax[row][ib].qs + il*NQ;
                    qa[row] = char4(*(device const packed_char4 *)qs);
                    qb[row] = char4(*(device const packed_char4 *)(qs + 4));
                    d[row] = ax[row][ib].d;
                }
                FOR_UNROLL (short t = 0; t < RMAX; ++t) {
                    if (t < rows) {
                        device const float * yb = (device const float *) (src1 + (uint64_t)(row_base + t)*args.nb11) + ib*QK8_0 + il*NQ;
                        float yl[NQ];
                        core_f32_load8(yb, yl);
                        FOR_UNROLL (short row = 0; row < NR0; ++row) {
                            const float4 q0 = float4(qa[row]);
                            const float4 q1 = float4(qb[row]);
                            float sumq = 0.f;
                            sumq += q0.x * yl[0];
                            sumq += q0.y * yl[1];
                            sumq += q0.z * yl[2];
                            sumq += q0.w * yl[3];
                            sumq += q1.x * yl[4];
                            sumq += q1.y * yl[5];
                            sumq += q1.z * yl[6];
                            sumq += q1.w * yl[7];
                            sumf[t][row] += sumq*d[row];
                        }
                    }
                }
            }
        }
    } else if (rows == RMAX) {
        for (int ib = ib0; ib < nb; ib += NSG*NQ) {
            float q[NR0][NQ];
            float d[NR0];
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                core_q8_0_load8(ax[row][ib].qs + il*NQ, q[row]);
                d[row] = ax[row][ib].d;
            }

            FOR_UNROLL (short t = 0; t < RMAX; ++t) {
                device const float * yb = (device const float *) (src1 + (uint64_t)(row_base + t)*args.nb11) + ib*QK8_0 + il*NQ;
                float yl[NQ];
                core_f32_load8(yb, yl);

                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    float sumq = 0.f;
                    FOR_UNROLL (short i = 0; i < NQ; ++i) sumq += q[row][i] * yl[i];
                    sumf[t][row] += sumq*d[row];
                }
            }
        }
    } else
#endif
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        float q[NR0][NQ];
        float d[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            core_q8_0_load8(ax[row][ib].qs + il*NQ, q[row]);
            d[row] = ax[row][ib].d;
        }

        FOR_UNROLL (short t = 0; t < RMAX; ++t) {
            if (t < rows) {
                device const float * yb = (device const float *) (src1 + (uint64_t)(row_base + t)*args.nb11) + ib*QK8_0 + il*NQ;
                float yl[NQ];
                core_f32_load8(yb, yl);

                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    float sumq = 0.f;
                    FOR_UNROLL (short i = 0; i < NQ; ++i) sumq += q[row][i] * yl[i];
                    sumf[t][row] += sumq*d[row];
                }
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < RMAX; ++t) {
        if (t < rows) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (sg == 0) sh[(t*NR0 + row)*NW + tiisg] = 0.0f;
                sumf[t][row] = simd_sum(sumf[t][row]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < RMAX; ++t) {
            if (t < rows) {
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    sh[(t*NR0 + row)*NW + sg] = sumf[t][row];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        FOR_UNROLL (short t = 0; t < RMAX; ++t) {
            if (t < rows) {
                device float * dst_f32 = (device float *) dst + (uint64_t)(row_base + t)*ra.dst_stride;
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    if (r0 + row < args.ne01) {
                        const float tot = simd_sum(sh[(t*NR0 + row)*NW + tiisg]);
                        if (tiisg == 0) dst_f32[r0 + row] = ds4_store_value<RB>(tot);
                    }
                }
            }
        }
    }
}

#define DS4_Q8_0_ROWS_EX(RMAX_, NR0_, PACKED_, TAG_, SUFFIX_, RB_) \
[[host_name("kernel_mul_mv_q8_0_f32_rows" TAG_ #SUFFIX_)]] \
kernel void kernel_mul_mv_q8_0_f32_rows_##RMAX_##_##NR0_##_##PACKED_##SUFFIX_( \
        constant ds4_metal_args_mul_mv & args, \
        constant ds4_metal_args_mv_rows & ra, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_rows_impl<RMAX_, NR0_, RB_, PACKED_>(args, ra, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}

DS4_Q8_0_ROWS_EX(8, 4, false, "", , false)
DS4_Q8_0_ROWS_EX(8, 4, false, "", _rbf16, true)
DS4_Q8_0_ROWS_EX(8, 4, true, "_p4", , false)
DS4_Q8_0_ROWS_EX(8, 4, true, "_p4", _rbf16, true)

template<short C, short RMAX, short NR0, bool RB>
void kernel_mul_mv_q8_0_f32_rows_cohort_impl(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mv_rows & ra,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    constexpr short WAVE = 8;
    constexpr short NWAVES = RMAX / WAVE;

    const short c = sgitg / NSG;
    const short vsg = sgitg % NSG;

    const int nb = args.ne00 / QK8_0;
    const int r0 = ((int)tgpig.x * C + (int)c) * NR0;
    const short row_base = (short)(tgpig.y * RMAX);
    const short rows = min(RMAX, (short)((int)ra.rows - (int)row_base));
    if (rows <= 0) return;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax[row] = (device const block_q8_0 *) (src0 + (uint64_t)min(r0 + row, args.ne01 - 1)*args.nb01);
    }

    float sumf[RMAX][NR0];
    FOR_UNROLL (short t = 0; t < RMAX; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[t][row] = 0.f;
        }
    }

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    threadgroup float4 * ysh4 = (threadgroup float4 *) shmem;

    if (rows == RMAX) {
        for (int ib_base = 0; ib_base < nb; ib_base += NSG * NQ) {
            const int ib = ib_base + vsg * NQ + ix;
            float q[NR0][NQ];
            float d[NR0];
            if (ib < nb) {
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    core_q8_0_load8(ax[row][ib].qs + il * NQ, q[row]);
                    d[row] = ax[row][ib].d;
                }
            }
            FOR_UNROLL (short hw = 0; hw < NWAVES; ++hw) {
                if (ib < nb) {
                    FOR_UNROLL (short w = 0; w < WAVE / C; ++w) {
                        const short lt = w * C + c;
                        const short t = hw * WAVE + lt;
                        device const float * yb =
                            (device const float *) (src1 + (uint64_t)(row_base + t) * args.nb11) +
                            ib * QK8_0 + il * NQ;
                        threadgroup float4 * yd = ysh4 + ((lt * NSG + vsg) * NW + tiisg) * 2;
#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
                        yd[0] = float4(*(device const packed_float4 *)yb);
                        yd[1] = float4(*(device const packed_float4 *)(yb + 4));
#else
                        yd[0] = float4(yb[0], yb[1], yb[2], yb[3]);
                        yd[1] = float4(yb[4], yb[5], yb[6], yb[7]);
#endif
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ib < nb) {
                    FOR_UNROLL (short lt = 0; lt < WAVE; ++lt) {
                        const short t = hw * WAVE + lt;
                        threadgroup const float4 * ys = ysh4 + ((lt * NSG + vsg) * NW + tiisg) * 2;
                        const float4 y0 = ys[0];
                        const float4 y1 = ys[1];
                        FOR_UNROLL (short row = 0; row < NR0; ++row) {
                            float sumq = 0.f;
                            sumq += q[row][0] * y0.x;
                            sumq += q[row][1] * y0.y;
                            sumq += q[row][2] * y0.z;
                            sumq += q[row][3] * y0.w;
                            sumq += q[row][4] * y1.x;
                            sumq += q[row][5] * y1.y;
                            sumq += q[row][6] * y1.z;
                            sumq += q[row][7] * y1.w;
                            sumf[t][row] += sumq * d[row];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (int ib_base = 0; ib_base < nb; ib_base += NSG * NQ) {
            const int ib = ib_base + vsg * NQ + ix;
            float q[NR0][NQ];
            float d[NR0];
            if (ib < nb) {
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    core_q8_0_load8(ax[row][ib].qs + il * NQ, q[row]);
                    d[row] = ax[row][ib].d;
                }
            }
            FOR_UNROLL (short hw = 0; hw < NWAVES; ++hw) {
                if (ib < nb) {
                    FOR_UNROLL (short w = 0; w < WAVE / C; ++w) {
                        const short lt = w * C + c;
                        const short t = hw * WAVE + lt;
                        if (t < rows) {
                            device const float * yb =
                                (device const float *) (src1 + (uint64_t)(row_base + t) * args.nb11) +
                                ib * QK8_0 + il * NQ;
                            threadgroup float4 * yd = ysh4 + ((lt * NSG + vsg) * NW + tiisg) * 2;
#ifndef DS4_METAL_DISABLE_Q8_TOK_VEC
                            yd[0] = float4(*(device const packed_float4 *)yb);
                            yd[1] = float4(*(device const packed_float4 *)(yb + 4));
#else
                            yd[0] = float4(yb[0], yb[1], yb[2], yb[3]);
                            yd[1] = float4(yb[4], yb[5], yb[6], yb[7]);
#endif
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ib < nb) {
                    FOR_UNROLL (short lt = 0; lt < WAVE; ++lt) {
                        const short t = hw * WAVE + lt;
                        if (t < rows) {
                            threadgroup const float4 * ys = ysh4 + ((lt * NSG + vsg) * NW + tiisg) * 2;
                            const float4 y0 = ys[0];
                            const float4 y1 = ys[1];
                            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                                float sumq = 0.f;
                                sumq += q[row][0] * y0.x;
                                sumq += q[row][1] * y0.y;
                                sumq += q[row][2] * y0.z;
                                sumq += q[row][3] * y0.w;
                                sumq += q[row][4] * y1.x;
                                sumq += q[row][5] * y1.y;
                                sumq += q[row][6] * y1.z;
                                sumq += q[row][7] * y1.w;
                                sumf[t][row] += sumq * d[row];
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem + (int)c * (RMAX * NR0 * NW);
    FOR_UNROLL (short t = 0; t < RMAX; ++t) {
        if (t < rows) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (vsg == 0) sh[(t * NR0 + row) * NW + tiisg] = 0.0f;
                sumf[t][row] = simd_sum(sumf[t][row]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < RMAX; ++t) {
            if (t < rows) {
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    sh[(t * NR0 + row) * NW + vsg] = sumf[t][row];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (vsg == 0) {
        FOR_UNROLL (short t = 0; t < RMAX; ++t) {
            if (t < rows) {
                device float * dst_f32 = (device float *) dst + (uint64_t)(row_base + t) * ra.dst_stride;
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    if (r0 + row < args.ne01) {
                        const float tot = simd_sum(sh[(t * NR0 + row) * NW + tiisg]);
                        if (tiisg == 0) dst_f32[r0 + row] = ds4_store_value<RB>(tot);
                    }
                }
            }
        }
    }
}

#define DS4_Q8_0_ROWS_COHORT(C_, RMAX_, NR0_, SUFFIX_, RB_) \
[[host_name("kernel_mul_mv_q8_0_f32_rows_c" #C_ #SUFFIX_)]] \
kernel void kernel_mul_mv_q8_0_f32_rows_c##C_##SUFFIX_( \
        constant ds4_metal_args_mul_mv & args, \
        constant ds4_metal_args_mv_rows & ra, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_rows_cohort_impl<C_, RMAX_, NR0_, RB_>(args, ra, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}

DS4_Q8_0_ROWS_COHORT(4, 8, 4, , false)
DS4_Q8_0_ROWS_COHORT(4, 8, 4, _rbf16, true)

template <bool RB>
kernel void kernel_mul_mv_q8_0_f32_pair_impl(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    constexpr short NR0 = N_R0_Q8_0;

    const int nb = args0.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const bool active_a = r0 < args0.ne01;
    const bool active_b = r0 < args1.ne01;

    device const float *y = (device const float *)src1;
    device const block_q8_0 *ax_a[NR0];
    device const block_q8_0 *ax_b[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int out_row = r0 + row;
        ax_a[row] = active_a && out_row < args0.ne01
            ? (device const block_q8_0 *)(src0_a + (uint64_t)out_row * args0.nb01)
            : (device const block_q8_0 *)src0_a;
        ax_b[row] = active_b && out_row < args1.ne01
            ? (device const block_q8_0 *)(src0_b + (uint64_t)out_row * args1.nb01)
            : (device const block_q8_0 *)src0_b;
    }

    float suma[NR0] = { 0.f };
    float sumb[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const int out_row = r0 + row;
            if (active_a && out_row < args0.ne01) {
                device const int8_t *qs = ax_a[row][ib].qs + il * NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                suma[row] += sumq * ax_a[row][ib].d;
            }
            if (active_b && out_row < args1.ne01) {
                device const int8_t *qs = ax_b[row][ib].qs + il * NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                sumb[row] += sumq * ax_b[row][ib].d;
            }
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shared = (threadgroup float *)shmem;
    threadgroup float *sha[NR0];
    threadgroup float *shb[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sha[row] = shared + NW * row;
        shb[row] = shared + NW * (NR0 + row);
        if (sgitg == 0) {
            sha[row][tiisg] = 0.0f;
            if (active_b) shb[row][tiisg] = 0.0f;
        }
        suma[row] = simd_sum(suma[row]);
        if (active_b) sumb[row] = simd_sum(sumb[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sha[row][sgitg] = suma[row];
            if (active_b) shb[row][sgitg] = sumb[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out_a = (device float *)dst_a;
    device float *out_b = (device float *)dst_b;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float total_a = simd_sum(sha[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const int out_row = r0 + row;
            if (active_a && out_row < args0.ne01) out_a[out_row] = ds4_store_value<RB>(total_a);
        }
        if (active_b) {
            const float total_b = simd_sum(shb[row][tiisg]);
            if (tiisg == 0 && sgitg == 0) {
                const int out_row = r0 + row;
                if (out_row < args1.ne01) out_b[out_row] = ds4_store_value<RB>(total_b);
            }
        }
    }
}

typedef decltype(kernel_mul_mv_q8_0_f32_pair_impl<false>) kernel_mul_mv_q8_0_f32_pair_t;

template [[host_name("kernel_mul_mv_q8_0_f32_pair")]] kernel kernel_mul_mv_q8_0_f32_pair_t kernel_mul_mv_q8_0_f32_pair_impl<false>;
template [[host_name("kernel_mul_mv_q8_0_f32_pair_rbf16")]] kernel kernel_mul_mv_q8_0_f32_pair_t kernel_mul_mv_q8_0_f32_pair_impl<true>;

template<short NR0, bool STORE_GATE_UP, bool RB = false>
void kernel_core_shared_gate_up_swiglu_q8_0_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % args.ne12;
    const uint i13 = im / args.ne12;
    const uint64_t offset1 = r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;
    device const float *y = (device const float *)(src1 + offset1);

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row) * args.nb01 +
                                 (i12 / args.r2) * args.nb02 +
                                 (i13 / args.r3) * args.nb03;
        ag[row] = (device const block_q8_0 *)((device const char *)src0_gate + offset0);
        au[row] = (device const block_q8_0 *)((device const char *)src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumg[row] += core_q8_0_block_dot(&ag[row][ib], il, yl);
            sumu[row] += core_q8_0_block_dot(&au[row][ib], il, yl);
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32 = (threadgroup float *)shmem;
    threadgroup float *sh_gate[NR0];
    threadgroup float *sh_up[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sh_gate[row] = shmem_f32 + NW * row;
        sh_up[row]   = shmem_f32 + NW * (NR0 + row);
        if (sgitg == 0) {
            sh_gate[row][tiisg] = 0.0f;
            sh_up[row][tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sh_gate[row][sgitg] = sumg[row];
            sh_up[row][sgitg] = sumu[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *gate_f32 = (device float *)dst_gate +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *up_f32 = (device float *)dst_up +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *mid_f32 = (device float *)dst_mid +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < args.ne01; ++row) {
        const float gate = ds4_store_value<RB>(simd_sum(sh_gate[row][tiisg]));
        const float up = ds4_store_value<RB>(simd_sum(sh_up[row][tiisg]));
        if (tiisg == 0 && sgitg == 0) {
            const uint out_row = r0 + row;
            if (STORE_GATE_UP) {
                gate_f32[out_row] = gate;
                up_f32[out_row] = up;
            }
            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = ds4_store_value<RB>(silu * u);
        }
    }
}

[[host_name("kernel_core_shared_gate_up_swiglu_q8_0")]]
kernel void kernel_core_shared_gate_up_swiglu_q8_0(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_core_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_core_shared_gate_up_swiglu_q8_0_rows(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_core_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, uint3(tgpig.y, tgpig.x, tgpig.z), tiisg, sgitg);
}

template<short NR0, short T>
void kernel_core_shared_gate_up_swiglu_q8_0_tok_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;

    device const float *y = (device const float *)src1;

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)(r0 + row) * args.nb01;
        ag[row] = (device const block_q8_0 *)((device const char *)src0_gate + offset0);
        au[row] = (device const block_q8_0 *)((device const char *)src0_up   + offset0);
    }

    float sumg[T][NR0];
    float sumu[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumg[t][row] = 0.f;
            sumu[t][row] = 0.f;
        }
    }

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        if constexpr (T <= 4) {
            float yl[T][NQ];
            FOR_UNROLL (short t = 0; t < T; ++t) {
                device const float *yb = y + (uint64_t)t * args.ne00 + ib * QK8_0 + il * NQ;
                core_f32_load8(yb, yl[t]);
            }
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                float g8[NQ];
                float u8[NQ];
                core_q8_0_load8(ag[row][ib].qs + il * NQ, g8);
                core_q8_0_load8(au[row][ib].qs + il * NQ, u8);
                const float dg = ag[row][ib].d;
                const float du = au[row][ib].d;

                FOR_UNROLL (short t = 0; t < T; ++t) {
                    float sg = 0.f;
                    float su = 0.f;
                    FOR_UNROLL (short i = 0; i < NQ; ++i) {
                        sg += g8[i] * yl[t][i];
                        su += u8[i] * yl[t][i];
                    }
                    sumg[t][row] += sg * dg;
                    sumu[t][row] += su * du;
                }
            }
        } else {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                float g8[NQ];
                float u8[NQ];
                core_q8_0_load8(ag[row][ib].qs + il * NQ, g8);
                core_q8_0_load8(au[row][ib].qs + il * NQ, u8);
                const float dg = ag[row][ib].d;
                const float du = au[row][ib].d;

                FOR_UNROLL (short t = 0; t < T; ++t) {
                    device const float *yb = y + (uint64_t)t * args.ne00 + ib * QK8_0 + il * NQ;
                    float yl[NQ];
                    core_f32_load8(yb, yl);
                    float sg = 0.f;
                    float su = 0.f;
                    FOR_UNROLL (short i = 0; i < NQ; ++i) {
                        const float yi = yl[i];
                        sg += g8[i] * yi;
                        su += u8[i] * yi;
                    }
                    sumg[t][row] += sg * dg;
                    sumu[t][row] += su * du;
                }
            }
        }
    }

    threadgroup float *sh = (threadgroup float *)shmem;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) {
                sh[(t * 2 * NR0 + row) * NW + tiisg] = 0.0f;
                sh[(t * 2 * NR0 + NR0 + row) * NW + tiisg] = 0.0f;
            }
            sumg[t][row] = simd_sum(sumg[t][row]);
            sumu[t][row] = simd_sum(sumu[t][row]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                sh[(t * 2 * NR0 + row) * NW + sgitg] = sumg[t][row];
                sh[(t * 2 * NR0 + NR0 + row) * NW + sgitg] = sumu[t][row];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg != 0) return;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        device float *gate_f32 = (device float *)dst_gate + (uint64_t)t * args.ne0;
        device float *up_f32 = (device float *)dst_up + (uint64_t)t * args.ne0;
        device float *mid_f32 = (device float *)dst_mid + (uint64_t)t * args.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row >= args.ne01) continue;
            const float gate = simd_sum(sh[(t * 2 * NR0 + row) * NW + tiisg]);
            const float up = simd_sum(sh[(t * 2 * NR0 + NR0 + row) * NW + tiisg]);
            if (tiisg == 0) {
                const uint out_row = r0 + row;
                gate_f32[out_row] = gate;
                up_f32[out_row] = up;
                float g = gate;
                float u = up;
                if (clamp_value > 1.0e-6f) {
                    g = min(g, clamp_value);
                    u = clamp(u, -clamp_value, clamp_value);
                }
                const float silu = g / (1.0f + exp(-g));
                mid_f32[out_row] = silu * u;
            }
        }
    }
}

#define DS4_SHARED_Q8_0_TOK(T_) \
[[host_name("kernel_core_shared_gate_up_swiglu_q8_0_tok" #T_)]] \
kernel void kernel_core_shared_gate_up_swiglu_q8_0_tok##T_( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0_gate, \
        device const char * src0_up, \
        device const char * src1, \
        device       char * dst_gate, \
        device       char * dst_up, \
        device       char * dst_mid, \
        constant     float &clamp_value, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_core_shared_gate_up_swiglu_q8_0_tok_impl<N_R0_Q8_0, T_>( \
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid, \
            clamp_value, shmem, tgpig, tiisg, sgitg); \
}

DS4_SHARED_Q8_0_TOK(2) DS4_SHARED_Q8_0_TOK(3) DS4_SHARED_Q8_0_TOK(4) DS4_SHARED_Q8_0_TOK(5)
DS4_SHARED_Q8_0_TOK(6) DS4_SHARED_Q8_0_TOK(7) DS4_SHARED_Q8_0_TOK(8)

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    device const T0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, NSG, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]] kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;

template [[host_name("kernel_mul_mv_f16_f32")]] kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;

template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, NSG, shmem);
}

template<typename T0, typename T04, typename T1, typename T14, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half4, half, half4>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float4, float, float4>;

template [[host_name("kernel_mul_mv_f16_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half4,  float, float4>;

struct ds4_bf16w  {
    ushort  v;
    operator float()  const        { return as_type<float>(uint(v) << 16); }
    operator float()  const device { return as_type<float>(uint(v) << 16); }
};
struct ds4_bf16w4 {
    ushort4 v;
    operator float4() const        { return as_type<float4>(uint4(v) << 16); }
    operator float4() const device { return as_type<float4>(uint4(v) << 16); }
};
template [[host_name("kernel_mul_mv_bf16w_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<ds4_bf16w, ds4_bf16w4, float, float4>;

template<typename T0, typename T04, typename T1, typename T14, short NR0, short R>
void kernel_mul_mv_t_t_4_rows_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y*R;

    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)min(r0 + row, args.ne01 - 1)*args.nb01;

        ax [row] = (device const T0  *) (src0 + offset0);
        ax4[row] = (device const T04 *) (src0 + offset0);
    }

    device const T1  * y [R];
    device const T14 * y4[R];
    FOR_UNROLL (short r = 0; r < R; ++r) {
        const uint64_t offset1 = (uint64_t)(r1 + r)*args.nb11;

        y [r] = (device const T1  *) (src1 + offset1);
        y4[r] = (device const T14 *) (src1 + offset1);
    }

    float sumf[R][NR0];
    FOR_UNROLL (short r = 0; r < R; ++r) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[r][row] = 0.f;
        }
    }

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        const int i4 = (ib*NB + il*NF)/4;

        T04 xl4[NR0][NF4];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                xl4[row][i] = ax4[row][i4 + i];
            }
        }

        FOR_UNROLL (short r = 0; r < R; ++r) {
            T14 yl4[NF4];
            for (short i = 0; i < NF4; ++i) {
                yl4[i] = y4[r][i4 + i];
            }

            for (short row = 0; row < NR0; row++) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(float4(xl4[row][i]), float4(yl4[i]));
                }

                sumf[r][row] += sumq;
            }
        }
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        FOR_UNROLL (short r = 0; r < R; ++r) {
            for (short row = 0; row < NR0; row++) {
                sumf[r][row] += ax[row][i] * y[r][i];
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short r = 0; r < R; ++r) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) sh[(r*NR0 + row)*NW + tiisg] = 0.0f;
            sumf[r][row] = simd_sum(sumf[r][row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short r = 0; r < R; ++r) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                sh[(r*NR0 + row)*NW + sgitg] = sumf[r][row];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        FOR_UNROLL (short r = 0; r < R; ++r) {
            device float * dst_f32 = (device float *) dst + (uint64_t)(r1 + r)*args.ne0;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + row < args.ne01) {
                    const float tot = simd_sum(sh[(r*NR0 + row)*NW + tiisg]);
                    if (tiisg == 0) dst_f32[r0 + row] = tot;
                }
            }
        }
    }
}

template<short R>
kernel void kernel_mul_mv_f16_f32_4_rows(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_rows_impl<half, half4, float, float4, 2, R>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_f16_f32_4_rows<2>) mul_mv_f16_f32_4_rows;

template [[host_name("kernel_mul_mv_f16_f32_4_rows2")]] kernel mul_mv_f16_f32_4_rows kernel_mul_mv_f16_f32_4_rows<2>;
template [[host_name("kernel_mul_mv_f16_f32_4_rows3")]] kernel mul_mv_f16_f32_4_rows kernel_mul_mv_f16_f32_4_rows<3>;
template [[host_name("kernel_mul_mv_f16_f32_4_rows4")]] kernel mul_mv_f16_f32_4_rows kernel_mul_mv_f16_f32_4_rows<4>;
template [[host_name("kernel_mul_mv_f16_f32_4_rows5")]] kernel mul_mv_f16_f32_4_rows kernel_mul_mv_f16_f32_4_rows<5>;
template [[host_name("kernel_mul_mv_f16_f32_4_rows6")]] kernel mul_mv_f16_f32_4_rows kernel_mul_mv_f16_f32_4_rows<6>;
template [[host_name("kernel_mul_mv_f16_f32_4_rows7")]] kernel mul_mv_f16_f32_4_rows kernel_mul_mv_f16_f32_4_rows<7>;
template [[host_name("kernel_mul_mv_f16_f32_4_rows8")]] kernel mul_mv_f16_f32_4_rows kernel_mul_mv_f16_f32_4_rows<8>;


static inline half4 ds4_e4m3_half4(uchar4 c) {
    const ushort4 u = ushort4(c);
    return as_type<half4>(((u & ushort4(0x80)) << 8) | ((u & ushort4(0x7f)) << 7));
}

template<short NR0>
void kernel_mul_mv_e4m3b_f32_4_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;

    const uint64_t offset1 = r1*args.nb11;

    device const float4 * y4 = (device const float4 *) (src1 + offset1);

    device const uchar4 * ax4[NR0];
    device const float  * sx [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        ax4[row] = (device const uchar4 *) (src0 + (uint64_t)r*args.nb01);
        sx [row] = scales + (uint64_t)(r/32)*(uint64_t)nb;
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];

    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const uchar4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            const float s = sx[row][ib] * 256.0f;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(ds4_e4m3_half4(xb4[i])) * s, yl4[i]);
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, NSG, shmem);
}

kernel void kernel_mul_mv_e4m3b_f32_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_e4m3b_f32_4_impl<1>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_e4m3b_f32_4_impl<2>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_e4m3b_f32_4_impl<4>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<short NR0, short T>
void kernel_mul_mv_e4m3b_f32_4_tok_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;

    device const uchar4 * ax4[NR0];
    device const float  * sx [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        ax4[row] = (device const uchar4 *) (src0 + (uint64_t)r*args.nb01);
        sx [row] = scales + (uint64_t)(r/32)*(uint64_t)nb;
    }

    float sumf[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t)
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f;

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        float4 yl4[T][NF4];
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device const float4 * yb4 =
                (device const float4 *) ((device const float *) src1 + (uint64_t)t*args.ne00) +
                (ib*NB + il*NF)/4;
            for (short i = 0; i < NF4; ++i) yl4[t][i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const uchar4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            const float s = sx[row][ib] * 256.0f;
            float4 w4[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) w4[i] = float4(ds4_e4m3_half4(xb4[i])) * s;

            FOR_UNROLL (short t = 0; t < T; ++t) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(w4[i], yl4[t][i]);
                }
                sumf[t][row] += sumq;
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) sh[(t*NR0 + row)*NW + tiisg] = 0.0f;
            sumf[t][row] = simd_sum(sumf[t][row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t)
            FOR_UNROLL (short row = 0; row < NR0; ++row)
                sh[(t*NR0 + row)*NW + sgitg] = sumf[t][row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device float * dst_f32 = (device float *) dst + (uint64_t)t*args.ne0;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + row < args.ne01) {
                    const float tot = simd_sum(sh[(t*NR0 + row)*NW + tiisg]);
                    if (tiisg == 0) dst_f32[r0 + row] = tot;
                }
            }
        }
    }
}

#define DS4_E4M3B_4_TOK(T_) \
[[host_name("kernel_mul_mv_e4m3b_f32_4_tok" #T_)]] \
kernel void kernel_mul_mv_e4m3b_f32_4_tok##T_( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        device const float * scales, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    switch (args.nr0) { \
        case 1: kernel_mul_mv_e4m3b_f32_4_tok_impl<1, T_>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break; \
        case 2: kernel_mul_mv_e4m3b_f32_4_tok_impl<2, T_>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break; \
        case 4: kernel_mul_mv_e4m3b_f32_4_tok_impl<4, T_>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break; \
    } \
}

DS4_E4M3B_4_TOK(2) DS4_E4M3B_4_TOK(3) DS4_E4M3B_4_TOK(4) DS4_E4M3B_4_TOK(5)
DS4_E4M3B_4_TOK(6) DS4_E4M3B_4_TOK(7) DS4_E4M3B_4_TOK(8)

template<short NR0, short R>
void kernel_mul_mv_e4m3b_f32_4_held_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;

    device const uchar4 * ax4[NR0];
    device const float  * sx [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        ax4[row] = (device const uchar4 *) (src0 + (uint64_t)r*args.nb01);
        sx [row] = scales + (uint64_t)(r/32)*(uint64_t)nb;
    }

    device const float4 * y4[R];
    FOR_UNROLL (short r = 0; r < R; ++r) {
        y4[r] = (device const float4 *) (src1 + (uint64_t)r*args.nb11);
    }

    float sumf[R][NR0];
    FOR_UNROLL (short r = 0; r < R; ++r) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[r][row] = 0.f;
        }
    }

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        const int i4 = (ib*NB + il*NF)/4;

        half4 hw4[NR0][NF4];
        float sl[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                hw4[row][i] = ds4_e4m3_half4(ax4[row][i4 + i]);
            }
            sl[row] = sx[row][ib] * 256.0f;
        }

        FOR_UNROLL (short r = 0; r < R; ++r) {
            float4 yl4[NF4];
            for (short i = 0; i < NF4; ++i) {
                yl4[i] = y4[r][i4 + i];
            }

            for (short row = 0; row < NR0; row++) {
                const float s = sl[row];

                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(float4(hw4[row][i]) * s, yl4[i]);
                }

                sumf[r][row] += sumq;
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short r = 0; r < R; ++r) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) sh[(r*NR0 + row)*NW + tiisg] = 0.0f;
            sumf[r][row] = simd_sum(sumf[r][row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short r = 0; r < R; ++r)
            FOR_UNROLL (short row = 0; row < NR0; ++row)
                sh[(r*NR0 + row)*NW + sgitg] = sumf[r][row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        FOR_UNROLL (short r = 0; r < R; ++r) {
            device float * dst_f32 = (device float *) dst + (uint64_t)r*args.ne0;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + row < args.ne01) {
                    const float tot = simd_sum(sh[(r*NR0 + row)*NW + tiisg]);
                    if (tiisg == 0) dst_f32[r0 + row] = tot;
                }
            }
        }
    }
}

#define DS4_E4M3B_4_HELD(R_) \
[[host_name("kernel_mul_mv_e4m3b_f32_4_held" #R_)]] \
kernel void kernel_mul_mv_e4m3b_f32_4_held##R_( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        device const float * scales, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_e4m3b_f32_4_held_impl<2, R_>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); \
}

DS4_E4M3B_4_HELD(2) DS4_E4M3B_4_HELD(3) DS4_E4M3B_4_HELD(4) DS4_E4M3B_4_HELD(5)
DS4_E4M3B_4_HELD(6) DS4_E4M3B_4_HELD(7) DS4_E4M3B_4_HELD(8)

template<short NR0, short T, typename T0 = float, typename T04 = float4>
void kernel_mul_mv_f32_f32_4_tok_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;

    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)(r0 + row)*args.nb01;
        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t)
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f;

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        float4 yl4[T][NF4];
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device const float4 * yb4 =
                (device const float4 *) ((device const float *) src1 + (uint64_t)t*args.ne00) +
                (ib*NB + il*NF)/4;
            for (short i = 0; i < NF4; ++i) yl4[t][i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            float4 x4[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) x4[i] = float4(xb4[i]);

            FOR_UNROLL (short t = 0; t < T; ++t) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(x4[i], yl4[t][i]);
                }
                sumf[t][row] += sumq;
            }
        }
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            FOR_UNROLL (short t = 0; t < T; ++t) {
                device const float * y = (device const float *) src1 + (uint64_t)t*args.ne00;
                sumf[t][row] += float(ax[row][i]) * y[i];
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) sh[(t*NR0 + row)*NW + tiisg] = 0.0f;
            sumf[t][row] = simd_sum(sumf[t][row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t)
            FOR_UNROLL (short row = 0; row < NR0; ++row)
                sh[(t*NR0 + row)*NW + sgitg] = sumf[t][row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device float * dst_f32 = (device float *) dst + (uint64_t)t*args.ne0;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + row < args.ne01) {
                    const float tot = simd_sum(sh[(t*NR0 + row)*NW + tiisg]);
                    if (tiisg == 0) dst_f32[r0 + row] = tot;
                }
            }
        }
    }
}

#define DS4_F32_4_TOK(T_) \
[[host_name("kernel_mul_mv_f32_f32_4_tok" #T_)]] \
kernel void kernel_mul_mv_f32_f32_4_tok##T_( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    switch (args.nr0) { \
        case 1: kernel_mul_mv_f32_f32_4_tok_impl<1, T_>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break; \
        case 2: kernel_mul_mv_f32_f32_4_tok_impl<2, T_>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break; \
        case 4: kernel_mul_mv_f32_f32_4_tok_impl<4, T_>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break; \
    } \
}

DS4_F32_4_TOK(2) DS4_F32_4_TOK(3) DS4_F32_4_TOK(4) DS4_F32_4_TOK(5)
DS4_F32_4_TOK(6) DS4_F32_4_TOK(7) DS4_F32_4_TOK(8)

kernel void kernel_mul_mv_bf16w_f32_4_rows(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<ds4_bf16w, ds4_bf16w4, float, float4, constant ds4_metal_args_mul_mv &>(
        args, src0, src1, dst, shmem, uint3(tgpig.y, tgpig.x, tgpig.z), tiisg, sgitg);
}

#define DS4_BF16W_4_TOK(R_) \
[[host_name("kernel_mul_mv_bf16w_f32_4_tok" #R_)]] \
kernel void kernel_mul_mv_bf16w_f32_4_tok##R_( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    switch (args.nr0) { \
        case 1: kernel_mul_mv_t_t_4_rows_impl<ds4_bf16w, ds4_bf16w4, float, float4, 1, R_>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break; \
        case 2: kernel_mul_mv_t_t_4_rows_impl<ds4_bf16w, ds4_bf16w4, float, float4, 2, R_>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break; \
        case 4: kernel_mul_mv_t_t_4_rows_impl<ds4_bf16w, ds4_bf16w4, float, float4, 4, R_>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break; \
    } \
}

DS4_BF16W_4_TOK(2) DS4_BF16W_4_TOK(3) DS4_BF16W_4_TOK(4) DS4_BF16W_4_TOK(5)
DS4_BF16W_4_TOK(6) DS4_BF16W_4_TOK(7) DS4_BF16W_4_TOK(8)

template<short NR0, typename args_t>
void kernel_mul_mv_f16_f32_pair_4_impl(
        args_t args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float  * y  = (device const float  *) (src1 + offset1);
    device const float4 * y4 = (device const float4 *) (src1 + offset1);

    device const half  * ax_a [NR0];
    device const half4 * ax4_a[NR0];
    device const half  * ax_b [NR0];
    device const half4 * ax4_b[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax_a [row] = (device const half  *) ((device char *) src0_a + offset0);
        ax4_a[row] = (device const half4 *) ((device char *) src0_a + offset0);
        ax_b [row] = (device const half  *) ((device char *) src0_b + offset0);
        ax4_b[row] = (device const half4 *) ((device char *) src0_b + offset0);
    }

    float sum_a[NR0] = { 0.f };
    float sum_b[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];

    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const half4 * xb4_a = ax4_a[row] + (ib*NB + il*NF)/4;
            device const half4 * xb4_b = ax4_b[row] + (ib*NB + il*NF)/4;

            float suma = 0.f;
            float sumb = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                const float4 yv = float4(yl4[i]);
                suma += dot(float4(xb4_a[i]), yv);
                sumb += dot(float4(xb4_b[i]), yv);
            }

            sum_a[row] += suma;
            sum_b[row] += sumb;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            const float yi = y[i];
            sum_a[row] += ax_a[row][i] * yi;
            sum_b[row] += ax_b[row][i] * yi;
        }
    }

    device float * dst_a_f32 = (device float *) dst_a + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
    device float * dst_b_f32 = (device float *) dst_b + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_a_f32, sum_a, r0, args.ne01, tiisg, sgitg, NSG, shmem);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    helper_mv_reduce_and_write<NR0>(dst_b_f32, sum_b, r0, args.ne01, tiisg, sgitg, NSG, shmem);
}

template<typename args_t>
void kernel_mul_mv_f16_f32_pair_4_disp(
        args_t args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_f16_f32_pair_4_impl<2>(args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_f16_f32_pair_4_impl<4>(args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg); break;
    }
}

kernel void kernel_mul_mv_f16_f32_pair_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f16_f32_pair_4_disp<constant ds4_metal_args_mul_mv &>(
            args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, short T>
void kernel_mul_mv_f16_f32_pair_4_tok_impl(
        constant ds4_metal_args_mul_mv & args,
        constant uint & dst_stride,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;

    device const half4 * ax4_a[NR0];
    device const half4 * ax4_b[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)min(r0 + (int)row, args.ne01 - 1)*args.nb01;
        ax4_a[row] = (device const half4 *) ((device char *) src0_a + offset0);
        ax4_b[row] = (device const half4 *) ((device char *) src0_b + offset0);
    }

    float sum_a[T][NR0];
    float sum_b[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t)
        FOR_UNROLL (short row = 0; row < NR0; ++row) { sum_a[t][row] = 0.f; sum_b[t][row] = 0.f; }

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        half4 wa[NR0][NF4];
        half4 wb[NR0][NF4];
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const half4 * xb4_a = ax4_a[row] + (ib*NB + il*NF)/4;
            device const half4 * xb4_b = ax4_b[row] + (ib*NB + il*NF)/4;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                wa[row][i] = xb4_a[i];
                wb[row][i] = xb4_b[i];
            }
        }
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device const float4 * yb4 = (device const float4 *)(src1 + (uint64_t)t*args.ne00*sizeof(float)) +
                (ib*NB + il*NF)/4;
            float4 yl4[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) yl4[i] = yb4[i];
            FOR_UNROLL (short row = 0; row < NR0; row++) {
                float suma = 0.f;
                float sumb = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    const float4 yv = yl4[i];
                    suma += dot(float4(wa[row][i]), yv);
                    sumb += dot(float4(wb[row][i]), yv);
                }
                sum_a[t][row] += suma;
                sum_b[t][row] += sumb;
            }
        }
    }

    threadgroup float * sh_a = (threadgroup float *) shmem;
    threadgroup float * sh_b = sh_a + T * NR0 * NW;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) {
                sh_a[(t*NR0 + row)*NW + tiisg] = 0.0f;
                sh_b[(t*NR0 + row)*NW + tiisg] = 0.0f;
            }
            sum_a[t][row] = simd_sum(sum_a[t][row]);
            sum_b[t][row] = simd_sum(sum_b[t][row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                sh_a[(t*NR0 + row)*NW + sgitg] = sum_a[t][row];
                sh_b[(t*NR0 + row)*NW + sgitg] = sum_b[t][row];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device float * dst_a_f32 = (device float *) dst_a + (uint64_t)t*dst_stride;
            device float * dst_b_f32 = (device float *) dst_b + (uint64_t)t*dst_stride;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + row < args.ne01) {
                    const float tota = simd_sum(sh_a[(t*NR0 + row)*NW + tiisg]);
                    const float totb = simd_sum(sh_b[(t*NR0 + row)*NW + tiisg]);
                    if (tiisg == 0) {
                        dst_a_f32[r0 + row] = tota;
                        dst_b_f32[r0 + row] = totb;
                    }
                }
            }
        }
    }
}

#define DS4_F16_PAIR_TOK(T_) \
kernel void kernel_mul_mv_f16_f32_pair_4_tok##T_( \
        constant ds4_metal_args_mul_mv & args, \
        constant uint & dst_stride, \
        device const char * src0_a, \
        device const char * src0_b, \
        device const char * src1, \
        device       char * dst_a, \
        device       char * dst_b, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_f16_f32_pair_4_tok_impl<2, T_>(args, dst_stride, src0_a, src0_b, src1, \
        dst_a, dst_b, shmem, tgpig, tiisg, sgitg); \
}

DS4_F16_PAIR_TOK(1) DS4_F16_PAIR_TOK(2) DS4_F16_PAIR_TOK(3) DS4_F16_PAIR_TOK(4)
DS4_F16_PAIR_TOK(5) DS4_F16_PAIR_TOK(6) DS4_F16_PAIR_TOK(7) DS4_F16_PAIR_TOK(8)

template<short NR0, short T>
void kernel_mul_mv_f16_f32_4_tok_impl(
        constant ds4_metal_args_mul_mv & args,
        constant uint & dst_stride,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;

    device const half4 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax4[row] = (device const half4 *) ((device char *) src0 + (uint64_t)min(r0 + (int)row, args.ne01 - 1)*args.nb01);
    }

    float sum[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t)
        FOR_UNROLL (short row = 0; row < NR0; ++row) sum[t][row] = 0.f;

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        half4 w[NR0][NF4];
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const half4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            FOR_UNROLL (short i = 0; i < NF4; ++i) w[row][i] = xb4[i];
        }
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device const float4 * yb4 = (device const float4 *)(src1 + (uint64_t)t*args.ne00*sizeof(float)) +
                (ib*NB + il*NF)/4;
            float4 yl4[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) yl4[i] = yb4[i];
            FOR_UNROLL (short row = 0; row < NR0; row++) {
                float sumr = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) sumr += dot(float4(w[row][i]), yl4[i]);
                sum[t][row] += sumr;
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (sgitg == 0) sh[(t*NR0 + row)*NW + tiisg] = 0.0f;
            sum[t][row] = simd_sum(sum[t][row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                sh[(t*NR0 + row)*NW + sgitg] = sum[t][row];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            device float * dst_f32 = (device float *) dst + (uint64_t)t*dst_stride;
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                if (r0 + row < args.ne01) {
                    const float tot = simd_sum(sh[(t*NR0 + row)*NW + tiisg]);
                    if (tiisg == 0) dst_f32[r0 + row] = tot;
                }
            }
        }
    }
}

#define DS4_F16_TOK_NR(NR_, NAME_, T_) \
kernel void NAME_( \
        constant ds4_metal_args_mul_mv & args, \
        constant uint & dst_stride, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_f16_f32_4_tok_impl<NR_, T_>(args, dst_stride, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}
#define DS4_F16_TOK(T_) \
    DS4_F16_TOK_NR(2, kernel_mul_mv_f16_f32_4_tok##T_, T_) \
    DS4_F16_TOK_NR(1, kernel_mul_mv_f16_f32_4_nr1_tok##T_, T_) \
    DS4_F16_TOK_NR(4, kernel_mul_mv_f16_f32_4_nr4_tok##T_, T_)

DS4_F16_TOK(2) DS4_F16_TOK(3) DS4_F16_TOK(4) DS4_F16_TOK(5)
DS4_F16_TOK(6) DS4_F16_TOK(7) DS4_F16_TOK(8)

kernel void kernel_mul_mv_f16_f32_pair_compressor_store_4(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_compressor_pair_store & store,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        device const char * ape,
        device       float * state_kv,
        device       float * state_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f16_f32_pair_4_disp<constant ds4_metal_args_mul_mv &>(
            args, src0_a, src0_b, src1, dst_a, dst_b,
            shmem, tgpig, tiisg, sgitg);

    threadgroup_barrier(mem_flags::mem_device);

    if (tiitg >= args.nr0 || store.width == 0u || store.ratio == 0u) {
        return;
    }
    const uint col = tgpig.x * (uint)args.nr0 + tiitg;
    if (col >= store.width) return;

    const uint pos_mod = store.pos % store.ratio;
    const uint dst_row = store.ratio == 4u ? store.ratio + pos_mod : pos_mod;
    const uint dst = dst_row * store.width + col;
    const uint ape_i = pos_mod * store.width + col;

    device volatile const float * projected_kv =
            (device volatile const float *)dst_a;
    device volatile const float * projected_score =
            (device volatile const float *)dst_b;
    float ape_v;
    if (store.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = projected_kv[col];
    state_score[dst] = projected_score[col] + ape_v;
}

kernel void kernel_mul_mv_f16_f32_quad_compressor_store_4(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_compressor_pair_store & store0,
        constant ds4_metal_args_compressor_pair_store & store1,
        device const char * src0_a0,
        device const char * src0_b0,
        device const char * src0_a1,
        device const char * src0_b1,
        device const char * src1,
        device       char * dst_a0,
        device       char * dst_b0,
        device       char * dst_a1,
        device       char * dst_b1,
        device const char * ape0,
        device const char * ape1,
        device       float * state0_kv,
        device       float * state0_score,
        device       float * state1_kv,
        device       float * state1_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig  [[threadgroup_position_in_grid]],
        ushort tiitg  [[thread_index_in_threadgroup]],
        ushort tiisg  [[thread_index_in_simdgroup]],
        ushort sgitg  [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    const uint tgs0 = ((uint)store0.width + NR0 - 1u) / NR0;
    const bool second = tgpig.x >= tgs0;

    uint3 local_tgpig = tgpig;
    if (second) local_tgpig.x = tgpig.x - tgs0;

    ds4_metal_args_mul_mv largs = args;
    largs.nr0 = NR0;
    largs.ne01 = second ? (int32_t)store1.width : (int32_t)store0.width;

    if (!second) {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, src0_a0, src0_b0, src1, dst_a0, dst_b0,
                shmem, local_tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, src0_a1, src0_b1, src1, dst_a1, dst_b1,
                shmem, local_tgpig, tiisg, sgitg);
    }

    threadgroup_barrier(mem_flags::mem_device);

    constant ds4_metal_args_compressor_pair_store & store = second ? store1 : store0;
    if (tiitg >= NR0 || store.width == 0u || store.ratio == 0u) {
        return;
    }
    const uint col = local_tgpig.x * (uint)NR0 + tiitg;
    if (col >= store.width) return;

    const uint pos_mod = store.pos % store.ratio;
    const uint dst_row = store.ratio == 4u ? store.ratio + pos_mod : pos_mod;
    const uint dst = dst_row * store.width + col;
    const uint ape_i = pos_mod * store.width + col;

    device volatile const float * projected_kv = second
        ? (device volatile const float *)dst_a1
        : (device volatile const float *)dst_a0;
    device volatile const float * projected_score = second
        ? (device volatile const float *)dst_b1
        : (device volatile const float *)dst_b0;
    device const char * ape = second ? ape1 : ape0;
    device float * state_kv = second ? state1_kv : state0_kv;
    device float * state_score = second ? state1_score : state0_score;

    float ape_v;
    if (store.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = projected_kv[col];
    state_score[dst] = projected_score[col] + ape_v;
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int r0 = tgpig.x*32 + tiisg;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    if (r0 >= args.ne01) {
        return;
    }

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ds4_metal_args_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;

template [[host_name("kernel_mul_mv_f16_f32_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;

template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 16; i++) {
        reg_f[i/4][i%4] = (qs[i + 16*il] * d);
    }

    reg = (type4x4) reg_f;
}

struct ds4_dense_block_q4_0 {
    half d;
    uchar qs[16];
};

struct ds4_dense_block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct ds4_dense_block_q5_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qh[32];
    uchar qs[128];
};

struct ds4_dense_block_q6_K {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    half d;
};

static inline uchar2 ds4_dense_q4_K_scale_min(int j, int k, device const uchar *q) {
    return j < 4 ? uchar2{uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63)}
                 : uchar2{uchar((q[j + 4 + k] & 0x0f) | ((q[j - 4 + k] & 0xc0) >> 2)),
                          uchar((q[j + 4 + k] >> 4) | ((q[j - 0 + k] & 0xc0) >> 2))};
}

template <typename type4x4>
void dequantize_dense_q4_0(device const ds4_dense_block_q4_0 *xb, short il, thread type4x4 &reg) {
    float4x4 reg_f;
    const float d = (float)xb->d;
    const int base = 16 * (int)il;
    for (int i = 0; i < 16; i++) {
        const int k = base + i;
        const uchar packed = xb->qs[(uint)(k & 15)];
        const uchar q = (k < 16) ? (packed & 0x0f) : (packed >> 4);
        reg_f[i / 4][i % 4] = d * ((float)q - 8.0f);
    }
    reg = (type4x4)reg_f;
}

template <typename type4x4>
void dequantize_dense_q4_K(device const ds4_dense_block_q4_K *xb, short il, thread type4x4 &reg) {
    device const uchar *q = xb->qs;
    short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = ds4_dense_q4_K_scale_min(is, il / 2, xb->scales);
    const float d = il < 2 ? (float)xb->d : (float)xb->d * (1.0f / 16.0f);
    const float min = (float)xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;

    float4x4 reg_f;
    for (int i = 0; i < 16; ++i) {
        reg_f[i / 4][i % 4] = dl * (q[i] & mask) - ml;
    }
    reg = (type4x4)reg_f;
}

template <typename type4x4>
void dequantize_dense_q5_K(device const ds4_dense_block_q5_K *xb, short il, thread type4x4 &reg) {
    const short g = il / 4, part = il & 3, hi = part / 2;
    device const uchar *q = xb->qs + 32 * g + 16 * (part & 1);
    device const uchar *qh = xb->qh + 16 * (part & 1);
    const uchar2 sc = ds4_dense_q4_K_scale_min(2 * g, hi, xb->scales);
    const float dl = (float)xb->d * sc[0];
    const float ml = (float)xb->dmin * sc[1];
    const uchar hm = (uchar)(1u << (2 * g + hi));
    float4x4 reg_f;
    for (int i = 0; i < 16; ++i) {
        const float v = (float)((hi ? (q[i] >> 4) : (q[i] & 0x0F)) + ((qh[i] & hm) ? 16 : 0));
        reg_f[i / 4][i % 4] = dl * v - ml;
    }
    reg = (type4x4)reg_f;
}

template <typename type4x4>
void dequantize_dense_q6_K(device const ds4_dense_block_q6_K *xb, short il, thread type4x4 &reg) {
    const short n = il / 8, quarter = (il % 8) / 2, l0 = (il % 2) * 16;
    device const uchar *ql = xb->ql + 64 * n + 32 * (quarter & 1) + l0;
    device const uchar *qh = xb->qh + 32 * n + l0;
    const float dl = (float)xb->d * (float)xb->scales[8 * n + 2 * quarter + (il % 2)];
    const short shift_l = quarter < 2 ? 0 : 4, shift_h = 2 * quarter;
    float4x4 reg_f;
    for (int i = 0; i < 16; ++i) {
        const int q = ((ql[i] >> shift_l) & 0x0F) | (((qh[i] >> shift_h) & 3) << 4);
        reg_f[i / 4][i % 4] = dl * (float)(q - 32);
    }
    reg = (type4x4)reg_f;
}

void dequantize_q8_0_pairs(device const block_q8_0 *xb, short il, thread half4x4 & reg) {
    device const ushort *qs16 = (device const ushort *)(xb->qs + 16*il);
    const float d = xb->d;

    float4x4 reg_f;

    FOR_UNROLL (short i = 0; i < 8; i++) {
        const ushort u = qs16[i];
        reg_f[i/2][(i%2)*2 + 0] = ((float)(int8_t)(u & 0xFF)) * d;
        reg_f[i/2][(i%2)*2 + 1] = ((float)(int8_t)(u >> 8)) * d;
    }

    reg = (half4x4) reg_f;
}

kernel void kernel_q8_prefill_unpack(
        constant uint &n_blocks,
        device const block_q8_0 *src,
        device half4 *dst,
        uint gid [[thread_position_in_grid]]) {
    const uint block = gid / 8u;
    if (block >= n_blocks) return;
    const uint i = (gid % 8u) * 4u;
    const float d = (float)src[block].d;
    float4 values;
    for (uint j = 0; j < 4; j++) values[j] = (float)src[block].qs[i+j] * d;
    dst[gid] = half4(values);
}

template <typename type4>
void dequantize_q8_0_t4(device const block_q8_0 *xb, short il, thread type4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    for (int i = 0; i < 4; i++) {
        reg[i] = (qs[4*(il%4) + i + 16*(il/4)] * d);
    }
}

template <typename type4>
void dequantize_dense_q4_0_t4(device const ds4_dense_block_q4_0 *xb, short il, thread type4 &reg) {
    const float d = (float)xb->d;
    const int base = 4 * (int)il;
    for (int i = 0; i < 4; i++) {
        const int k = base + i;
        const uchar packed = xb->qs[(uint)(k & 15)];
        const uchar q = (k < 16) ? (packed & 0x0f) : (packed >> 4);
        reg[i] = d * ((float)q - 8.0f);
    }
}

template <typename type4>
void dequantize_dense_q4_K_t4(device const ds4_dense_block_q4_K *xb, short il, thread type4 &reg) {
    float4x4 tmp;
    dequantize_dense_q4_K(xb, il / 4, tmp);
    const short row = il & 3;
    for (int i = 0; i < 4; i++) {
        reg[i] = tmp[row][i];
    }
}

template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4;

    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0, 32, dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,     4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,     4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,     4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,     4,  dequantize_f32_t4>;

template<short r1ptg>
void kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4;
    const short chpb = 8;
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q8_0 * xq_gate =
        (i01 < args.ne01) ? (device const block_q8_0 *)(src0_gate + offset0) + tx/chpb
                          : (device const block_q8_0 *)src0_gate;
    device const block_q8_0 * xq_up =
        (i01 < args.ne01) ? (device const block_q8_0 *)(src0_up + offset0) + tx/chpb
                          : (device const block_q8_0 *)src0_up;

    device const float4 * y4[r1ptg];
    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11)
            ? (device const float4 *)(src1 + offset1 + ir1*args.nb11) + tx
            : (device const float4 *)src1;
    }

    float sum_gate[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };
    float sum_up[r1ptg]   = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;
    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lg[chpt];
        float4 lu[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            dequantize_q8_0_t4(xq_gate, cch, lg[ch]);
            dequantize_q8_0_t4(xq_up,   cch, lu[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq_gate += cch/chpb;
                xq_up   += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                const float4 y = y4[ir1][ch*nxpsg];
                sum_gate[ir1] += dot(lg[ch], y);
                sum_up[ir1] += dot(lu[ch], y);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1], 16);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],   16);
        }
        if (nxpsg >= 16) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  8);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    8);
        }
        if (nxpsg >= 8) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  4);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    4);
        }
        if (nxpsg >= 4) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  2);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    2);
        }
        if (nxpsg >= 2) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  1);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    1);
        }
    }

    if (tx == 0 && i01 < args.ne01) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            const uint64_t dst_base =
                (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
            device float * gate_f32 = (device float *)dst_gate + dst_base;
            device float * up_f32   = (device float *)dst_up   + dst_base;
            device float * mid_f32  = (device float *)dst_mid  + dst_base;

            const float gate = sum_gate[ir1];
            const float up = sum_up[ir1];
            gate_f32[i01] = gate;
            up_f32[i01] = up;

            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[i01] = silu * u;
        }
    }
}

template<short r1ptg>
kernel void kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl<r1ptg>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid, clamp_value,
            tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<2>) mul_mv_ext_q8_0_pair_swiglu_f32_t;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,      4,  dequantize_f16_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,      4,  dequantize_f16_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,      4,  dequantize_f16_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,      4,  dequantize_f16_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0, 32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0, 32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0, 32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0, 32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_1")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_1")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_2")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<2>;

template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_3")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<3>;

template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_4")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<4>;

template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_5")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<5>;

constant bool FC_mul_mm_bc_inp [[function_constant(FC_MUL_MM + 0)]];

constant bool FC_mul_mm_bc_out [[function_constant(FC_MUL_MM + 1)]];

#ifdef DS4_METAL_HAS_TENSOR
kernel void kernel_affine_q4_lane_xsum_f32(
        constant ds4_metal_args_affine_q4_lane &args,
        device const float *x,
        device bfloat *x_bf,
        device float *xsum,
        uint2 gid [[thread_position_in_grid]]) {
    const uint g = gid.x;
    const uint row = gid.y;
    if (g >= args.groups || row >= args.m) return;
    const device float *src = x + (uint64_t)row * args.k + g * 64u;
    device bfloat *packed = x_bf + (uint64_t)row * args.k + g * 64u;
    float sum = 0.0f;
    FOR_UNROLL (uint i = 0; i < 64u; i++) {
        const float value = src[i];
        packed[i] = (bfloat)value;
        sum += value;
    }
    xsum[(uint64_t)g * args.m + row] = sum;
}

kernel void kernel_affine_q4_lane_f32(
        constant ds4_metal_args_affine_q4_lane &args,
        device bfloat *x,
        device const float *xsum,
        device uchar *weights,
        device const bfloat2 *scale_bias,
        device float *out,
        threadgroup float *partial [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TM = 16u;
    constexpr uint TN = 64u;
    constexpr uint TK = 64u;
    constexpr uint SK = 4u;
    constexpr uint CAP = TM * TN / 64u;
    const uint n0 = tgpig.x * TN;
    if (n0 >= args.n) return;

    const ushort slice_id = sg >> 1u;
    const ushort tile_thread = tid - slice_id * 64u;
    const uint g_begin = (slice_id * args.groups) / SK;
    const uint g_end = ((slice_id + 1u) * args.groups) / SK;
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, TK, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
        x, dextents<int32_t, 2>((int32_t)args.k, (int32_t)args.m));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> wb0(
        weights, dextents<int32_t, 2>((int32_t)TK, (int32_t)TN));
    auto x0 = tx.slice(0, 0);
    auto product = op.template get_destination_cooperative_tensor<
        decltype(x0), decltype(wb0), float>();

    short output_col[CAP];
    short output_row[CAP];
    float accum[CAP];
    FOR_UNROLL (uint i = 0; i < CAP; i++) {
        const auto index = product.get_multidimensional_index(i);
        output_col[i] = (short)index[0];
        output_row[i] = (short)index[1];
        accum[i] = 0.0f;
    }

    for (uint g = g_begin; g < g_end; g++) {
        auto xa = tx.slice((int32_t)(g * TK), 0);
        const uint64_t tile = (uint64_t)(tgpig.x * args.groups + g);
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> wb(
            weights + tile * (TN * TK / 2u),
            dextents<int32_t, 2>((int32_t)TK, (int32_t)TN));
        op.run(xa, wb, product);
        FOR_UNROLL (uint i = 0; i < CAP; i++) {
            const uint row = (uint)output_row[i];
            const uint col = n0 + (uint)output_col[i];
            if (col < args.n) {
                const bfloat2 sb = scale_bias[(uint64_t)g * args.n + col];
                const float xs = row < args.m ? xsum[(uint64_t)g * args.m + row] : 0.0f;
                accum[i] = fma((float)sb[0], product[i],
                               fma((float)sb[1], xs, accum[i]));
            }
        }
    }

    if (slice_id > 0u) {
        FOR_UNROLL (uint i = 0; i < CAP; i++) {
            partial[((slice_id - 1u) * CAP + i) * 64u + tile_thread] = accum[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice_id == 0u) {
        FOR_UNROLL (uint slice = 1u; slice < SK; slice++) {
            FOR_UNROLL (uint i = 0; i < CAP; i++) {
                accum[i] += partial[((slice - 1u) * CAP + i) * 64u + tile_thread];
            }
        }
        FOR_UNROLL (uint i = 0; i < CAP; i++) {
            const uint row = (uint)output_row[i];
            const uint col = n0 + (uint)output_col[i];
            if (row < args.m && col < args.n) {
                out[(uint64_t)row * args.n + col] = accum[i];
            }
        }
    }
}
#endif

template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 64u*32u*sizeof(S0));

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

kernel void kernel_mul_mm_f16_f32_scaled(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup half * sa = (threadgroup half *)(shmem);
    threadgroup half * sb = (threadgroup half *)(shmem + 4096);

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short    offset1 = il0;

    device const half4x4 * x = (device const half4x4 *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const float * y = (device const float *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);
    const float row_scale = scales[r1 + lr1];

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        if (FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device half *) x + i) : 0;
            }
        } else {
            half4x4 temp_a;
            dequantize_f16(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;

                const short ib = 4*sx + sy;
                const float scaled = loop_k + iy + i < args.ne00 ? y[i] * row_scale : 0.0f;

                *(sb + 64*ib + 8*ly + lx) = (half)scaled;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            const float2x4 raw = *((device const float2x4 *) y);
            float2x4 scaled;
            scaled[0] = raw[0] * row_scale;
            scaled[1] = raw[1] * row_scale;
            *(threadgroup half2x4 *)(sb + 64*ib + 8*ly) = (half2x4)scaled;
        }

        il = (il + 2 < 1) ? il + 2 : il % 2;
        x  = (il < 2) ? x + 2 : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const half * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_t;

template [[host_name("kernel_mul_mm_f32_f32_full")]] kernel mul_mm_t kernel_mul_mm<float, float4x4, simdgroup_float8x8, float, float2x4, simdgroup_float8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>;

template [[host_name("kernel_mul_mm_f16_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, half4x4, 1, dequantize_f16,  half,  half4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_q8_0_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q8_0, 2, dequantize_q8_0, float, float4x4, float, float2x4>;

template [[host_name("kernel_mul_mm_q4_0_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float, float2x4>;

template [[host_name("kernel_mul_mm_q4_K_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float, float2x4>;

template [[host_name("kernel_mul_mm_q5_K_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q5_K, 16, dequantize_dense_q5_K, float, float4x4, float, float2x4>;

template [[host_name("kernel_mul_mm_q6_K_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q6_K, 16, dequantize_dense_q6_K, float, float4x4, float, float2x4>;

kernel void kernel_mul_mv_f16_f32_narrow_rows(
        constant uint & in_dim,
        constant uint & n_rows,
        constant uint & out_dim,
        device const half  * w,
        device const float * x,
        device       float * dst,
        threadgroup  float * red [[threadgroup(0)]],
        uint o    [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint ntg  [[threads_per_threadgroup]]) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    device const half4 *w4 = (device const half4 *)(w + (ulong)o * in_dim);
    const uint n4 = in_dim / 4u;
    for (uint i = tid; i < n4; i += ntg) {
        const float4 wv = float4(w4[i]);
        for (uint r = 0; r < 8u; r++) {
            if (r < n_rows) acc[r] += dot(wv, ((device const float4 *)(x + (ulong)r * in_dim))[i]);
        }
    }
    for (uint r = 0; r < 8u; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) red[sg * 8u + r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n_rows) {
        float s = 0.f;
        for (uint k = 0; k < ntg / 32u; k++) s += red[k * 8u + tid];
        dst[(ulong)tid * out_dim + o] = s;
    }
}

template<short NR0>
void kernel_core_mul_mv_q8_0_f32_tp_flag_impl(
        constant ds4_metal_args_mul_mv & args,
        device atomic_uint & flag,
        device atomic_uint & check,
        constant uint & value,
        device atomic_uint * ctl,
        constant uint & ntg,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        threadgroup uint * ctl_shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    {
        constexpr short NWR = N_SIMDWIDTH;
        threadgroup float * shmem_f32[NR0];
        for (short row = 0; row < NR0; ++row) {
            shmem_f32[row] = (threadgroup float *) shmem + NWR*row;
            if (sgitg == 0) {
                shmem_f32[row][tiisg] = 0.0f;
            }
            sumf[row] = simd_sum(sumf[row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short row = 0; row < NR0; ++row) {
            if (tiisg == 0) {
                shmem_f32[row][sgitg] = sumf[row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint words = 0u;
        for (short row = 0; row < NR0 && r0 + row < args.ne01; ++row) {
            float tot = simd_sum(shmem_f32[row][tiisg]);
            if (tiisg == 0 && sgitg == 0) {
                dst_f32[r0 + row] = tot;
                words += as_type<uint>(tot);
            }
        }
        if (tiisg == 0 && sgitg == 0) ctl_shmem[0] = words;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tiisg == 0 && sgitg == 0) {
            atomic_fetch_add_explicit(&ctl[1], ctl_shmem[0], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tiisg == 0 && sgitg == 0) {
            const uint old = atomic_fetch_add_explicit(&ctl[0], 1u, memory_order_relaxed);
            if (old + 1u == ntg) {
                const uint total = atomic_exchange_explicit(&ctl[1], 0u, memory_order_relaxed);
                atomic_store_explicit(&ctl[0], 0u, memory_order_relaxed);
                atomic_store_explicit(&check, total ^ (value * 0x9E3779B9u), memory_order_relaxed);
                atomic_store_explicit(&flag, value, memory_order_relaxed);
            }
        }
    }
}

[[host_name("kernel_core_mul_mv_q8_0_f32_tp_flag_checked")]]
kernel void kernel_core_mul_mv_q8_0_f32_tp_flag_checked(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device atomic_uint & flag,
        device atomic_uint & check,
        constant uint & value,
        device atomic_uint * ctl,
        constant uint & ntg,
        threadgroup  char * shmem [[threadgroup(0)]],
        threadgroup  uint * ctl_shmem [[threadgroup(1)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_core_mul_mv_q8_0_f32_tp_flag_impl<N_R0_Q8_0>(
            args, flag, check, value, ctl, ntg, src0, src1, dst, shmem,
            ctl_shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_core_shared_mid_swiglu_q8_0")]]
kernel void kernel_core_shared_mid_swiglu_q8_0(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_core_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, false>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_core_shared_mid_swiglu_q8_0_rbf16")]]
kernel void kernel_core_shared_mid_swiglu_q8_0_rbf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_core_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, false, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg);
}

template<short NR0>
static inline void core_mv_q4_0_f32_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
#pragma clang fp reassociate(off)
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK8_0;
    const int r0 = ((int)tgpig.x * NSG + (int)sgitg) * NR0;
    if (r0 >= args.ne01) return;
    const int r1 = tgpig.y;
    device const float * y = (device const float *)(src1 + (uint64_t)r1 * args.nb11);
    device const ds4_dense_block_q4_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int)row, args.ne01 - 1);
        ax[row] = (device const ds4_dense_block_q4_0 *)(src0 + (uint64_t)rr * args.nb01);
    }
    const short ix = tiisg >> 1;
    const short il = tiisg & 1;
    const short qoff = il * 4;
    float sumf[NR0] = { 0.f };
    device const float * yb = y + ix * QK8_0 + il * 8;
    for (int ib = ix; ib < nb; ib += 16) {
        const float4 yl0 = *(device const float4 *)(yb + 0);
        const float4 yl1 = *(device const float4 *)(yb + 4);
        const float4 yh0 = *(device const float4 *)(yb + 16);
        const float4 yh1 = *(device const float4 *)(yb + 20);
        const float4 ys = yl0 + yl1 + yh0 + yh1;
        const float sumy = ((ys.x + ys.y) + (ys.z + ys.w)) * -8.0f;
        const float4 yl_e = float4(yl0.x, yl0.z, yl1.x, yl1.z);
        const float4 yl_o = float4(yl0.y, yl0.w, yl1.y, yl1.w);
        const float4 yh_e = float4(yh0.x, yh0.z, yh1.x, yh1.z);
        const float4 yh_o = float4(yh0.y, yh0.w, yh1.y, yh1.w);
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const ds4_dense_block_q4_0 * xb = ax[row] + ib;
            const ushort4 qv = ushort4(*(device const packed_ushort4 *)((device const ushort *)xb->qs + qoff));
            const float a0 = dot(yl_e, float4(qv & 0x000Fu));
            const float a1 = dot(yl_o, float4((qv >> 8u) & 0x000Fu));
            const float a2 = dot(yh_e, float4((qv >> 4u) & 0x000Fu));
            const float a3 = dot(yh_o, float4(qv >> 12u));
            sumf[row] = fma((a0 + a1) + (a2 + a3) + sumy, (float)xb->d, sumf[row]);
        }
        yb += 16 * QK8_0;
    }
    device float * dst_f32 = (device float *)dst + (uint64_t)r1 * args.ne0;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && r0 + (int)row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

kernel void kernel_core_mv_q4_0_f32(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    core_mv_q4_0_f32_impl<2>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

kernel void kernel_core_mv_q4_0_f32_nr4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    core_mv_q4_0_f32_impl<4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short NT>
static inline void core_mv_q4_0_tok_f32_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK8_0;
    const int r0 = (int)tgpig.x * NSG + (int)sgitg;
    if (r0 >= args.ne01) return;
    device const ds4_dense_block_q4_0 * ax = (device const ds4_dense_block_q4_0 *)(src0 + (uint64_t)r0 * args.nb01);
    const short ix = tiisg >> 1;
    const short il = tiisg & 1;
    const short qoff = il * 4;
    float sumf[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) sumf[t] = 0.0f;
    device const float * ys[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        ys[t] = (device const float *)(src1 + (uint64_t)t * args.nb11) + ix * QK8_0 + il * 8;
    }
    for (int ib = ix; ib < nb; ib += 16) {
        device const ds4_dense_block_q4_0 * xb = ax + ib;
        const float d = (float)xb->d;
        const ushort4 qv = ushort4(*(device const packed_ushort4 *)((device const ushort *)xb->qs + qoff));
        const half4 wl0 = half4(qv.x & 0xFu, (qv.x >> 8u) & 0xFu, qv.y & 0xFu, (qv.y >> 8u) & 0xFu) - half4(8.0h);
        const half4 wl1 = half4(qv.z & 0xFu, (qv.z >> 8u) & 0xFu, qv.w & 0xFu, (qv.w >> 8u) & 0xFu) - half4(8.0h);
        const half4 wh0 = half4((qv.x >> 4u) & 0xFu, qv.x >> 12u, (qv.y >> 4u) & 0xFu, qv.y >> 12u) - half4(8.0h);
        const half4 wh1 = half4((qv.z >> 4u) & 0xFu, qv.z >> 12u, (qv.w >> 4u) & 0xFu, qv.w >> 12u) - half4(8.0h);
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const float * yt = ys[t];
            const float4 yl0 = *(device const float4 *)(yt + 0);
            const float4 yl1 = *(device const float4 *)(yt + 4);
            const float4 yh0 = *(device const float4 *)(yt + 16);
            const float4 yh1 = *(device const float4 *)(yt + 20);
            sumf[t] = fma(d, dot(float4(wl0), yl0) + dot(float4(wl1), yl1) +
                             dot(float4(wh0), yh0) + dot(float4(wh1), yh1), sumf[t]);
            ys[t] = yt + 16 * QK8_0;
        }
    }
    device float * dst_f32 = (device float *)dst;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const float tot = simd_sum(sumf[t]);
        if (tiisg == 0) dst_f32[(uint64_t)t * args.ne0 + (uint64_t)r0] = tot;
    }
}

#define CORE_MV_Q4_0_TOK(NT_) \
[[host_name("kernel_core_mv_q4_0_tok" #NT_ "_f32")]] \
kernel void kernel_core_mv_q4_0_tok##NT_##_f32( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    core_mv_q4_0_tok_f32_impl<NT_>(args, src0, src1, dst, tgpig, tiisg, sgitg); \
}
CORE_MV_Q4_0_TOK(2)
CORE_MV_Q4_0_TOK(3)
CORE_MV_Q4_0_TOK(4)
CORE_MV_Q4_0_TOK(5)
CORE_MV_Q4_0_TOK(6)
CORE_MV_Q4_0_TOK(7)
CORE_MV_Q4_0_TOK(8)
#undef CORE_MV_Q4_0_TOK

kernel void kernel_core_mv_q4_0_f32_gated(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const uint * stop_flag,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (stop_flag[0] != 0u) return;
    core_mv_q4_0_f32_impl<2>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

kernel void kernel_core_mv_q4_0_f32_gated_nr4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const uint * stop_flag,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (stop_flag[0] != 0u) return;
    core_mv_q4_0_f32_impl<4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

static inline void core_mv_q4_0_swiglu_f32_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr short NR0 = 2;
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK8_0;
    const int r0 = ((int)tgpig.x * NSG + (int)sgitg) * NR0;
    if (r0 >= args.ne01) return;
    device const float * y = (device const float *)src1;
    device const ds4_dense_block_q4_0 * ag[NR0];
    device const ds4_dense_block_q4_0 * au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int)row, args.ne01 - 1);
        ag[row] = (device const ds4_dense_block_q4_0 *)(src0_gate + (uint64_t)rr * args.nb01);
        au[row] = (device const ds4_dense_block_q4_0 *)(src0_up + (uint64_t)rr * args.nb01);
    }
    const short ix = tiisg >> 1;
    const short il = tiisg & 1;
    const short qoff = il * 4;
    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };
    float yl[8];
    float yh[8];
    device const float * yb = y + ix * QK8_0 + il * 8;
    for (int ib = ix; ib < nb; ib += 16) {
        float sumy = 0.f;
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            yl[i] = yb[i];
            yh[i] = yb[i + 16];
            sumy += yl[i] + yh[i];
        }
        sumy *= -8.0f;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const ds4_dense_block_q4_0 * xbg = ag[row] + ib;
            device const ds4_dense_block_q4_0 * xbu = au[row] + ib;
            device const ushort * qsg = (device const ushort *)xbg->qs + qoff;
            device const ushort * qsu = (device const ushort *)xbu->qs + qoff;
            float4 accg = { 0.f, 0.f, 0.f, 0.f };
            float4 accu = { 0.f, 0.f, 0.f, 0.f };
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                const ushort vg = qsg[i];
                const ushort vu = qsu[i];
                accg[0] += yl[2 * i + 0] * (float)(vg & 0x000Fu);
                accg[1] += yl[2 * i + 1] * (float)(vg & 0x0F00u);
                accg[2] += yh[2 * i + 0] * (float)(vg & 0x00F0u);
                accg[3] += yh[2 * i + 1] * (float)(vg & 0xF000u);
                accu[0] += yl[2 * i + 0] * (float)(vu & 0x000Fu);
                accu[1] += yl[2 * i + 1] * (float)(vu & 0x0F00u);
                accu[2] += yh[2 * i + 0] * (float)(vu & 0x00F0u);
                accu[3] += yh[2 * i + 1] * (float)(vu & 0xF000u);
            }
            const float sg = (accg[0] + (1.f / 256.f) * accg[1])
                           + (1.f / 16.f) * (accg[2] + (1.f / 256.f) * accg[3])
                           + sumy;
            const float su = (accu[0] + (1.f / 256.f) * accu[1])
                           + (1.f / 16.f) * (accu[2] + (1.f / 256.f) * accu[3])
                           + sumy;
            sumg[row] += sg * (float)xbg->d;
            sumu[row] += su * (float)xbu->d;
        }
        yb += 16 * QK8_0;
    }
    device float * dst_f32 = (device float *)dst;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0 && r0 + (int)row < args.ne01) {
            dst_f32[r0 + row] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

kernel void kernel_core_mv_q4_0_swiglu_f32(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    core_mv_q4_0_swiglu_f32_impl(args, src0_gate, src0_up, src1, dst, tgpig, tiisg, sgitg);
}

kernel void kernel_core_mv_q4_0_swiglu_f32_gated(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        device const uint * stop_flag,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (stop_flag[0] != 0u) return;
    core_mv_q4_0_swiglu_f32_impl(args, src0_gate, src0_up, src1, dst, tgpig, tiisg, sgitg);
}

kernel void kernel_core_mv_q4_0_pair_f32(
        constant ds4_metal_args_mul_mv & a,
        constant ds4_metal_args_mul_mv & b,
        device const char * wa,
        device const char * wb,
        device const char * x,
        device       char * oa,
        device       char * ob,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint rows_per_tg = (uint)FC_mul_mv_nsg * 2u;
    const uint first = ((uint)a.ne01 + rows_per_tg - 1u) / rows_per_tg;
    if (tgpig.x < first) core_mv_q4_0_f32_impl<2>(a, wa, x, oa, tgpig, tiisg, sgitg);
    else { tgpig.x -= first; core_mv_q4_0_f32_impl<2>(b, wb, x, ob, tgpig, tiisg, sgitg); }
}

kernel void kernel_core_mv_q4_0_pair_f32_gated(
        constant ds4_metal_args_mul_mv & a,
        constant ds4_metal_args_mul_mv & b,
        device const char * wa,
        device const char * wb,
        device const char * x,
        device       char * oa,
        device       char * ob,
        device const uint * stop_flag,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (stop_flag[0] != 0u) return;
    const uint rows_per_tg = (uint)FC_mul_mv_nsg * 2u;
    const uint first = ((uint)a.ne01 + rows_per_tg - 1u) / rows_per_tg;
    if (tgpig.x < first) core_mv_q4_0_f32_impl<2>(a, wa, x, oa, tgpig, tiisg, sgitg);
    else { tgpig.x -= first; core_mv_q4_0_f32_impl<2>(b, wb, x, ob, tgpig, tiisg, sgitg); }
}

kernel void kernel_core_mv_q4_0_grouped_f32(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint64_t g = tgpig.z;
    core_mv_q4_0_f32_impl<2>(args,
                             src0 + g * (uint64_t)args.ne01 * args.nb01,
                             src1 + g * (uint64_t)args.ne00 * sizeof(float),
                             dst + g * (uint64_t)args.ne01 * sizeof(float),
                             uint3(tgpig.x, 0u, 0u), tiisg, sgitg);
}

kernel void kernel_core_mv_q4_0_grouped_f32_gated(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const uint * stop_flag,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (stop_flag[0] != 0u) return;
    const uint64_t g = tgpig.z;
    core_mv_q4_0_f32_impl<2>(args,
                             src0 + g * (uint64_t)args.ne01 * args.nb01,
                             src1 + g * (uint64_t)args.ne00 * sizeof(float),
                             dst + g * (uint64_t)args.ne01 * sizeof(float),
                             uint3(tgpig.x, 0u, 0u), tiisg, sgitg);
}

template<short NR0, bool STORE_GATE_UP>
void kernel_core_shared_gate_up_swiglu_q8_0_rows_impl(
        const int row_count,
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % args.ne12;
    const uint i13 = im / args.ne12;
    const uint64_t offset1 = r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;
    device const float *y = (device const float *)(src1 + offset1);

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row) * args.nb01 +
                                 (i12 / args.r2) * args.nb02 +
                                 (i13 / args.r3) * args.nb03;
        ag[row] = (device const block_q8_0 *)((device const char *)src0_gate + offset0);
        au[row] = (device const block_q8_0 *)((device const char *)src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t *qg = ag[row][ib].qs + il * NQ;
            device const int8_t *qu = au[row][ib].qs + il * NQ;

            float sg = 0.f;
            float su = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sg += qg[i] * yl[i];
                su += qu[i] * yl[i];
            }

            sumg[row] += sg * ag[row][ib].d;
            sumu[row] += su * au[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32 = (threadgroup float *)shmem;
    threadgroup float *sh_gate[NR0];
    threadgroup float *sh_up[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sh_gate[row] = shmem_f32 + NW * row;
        sh_up[row]   = shmem_f32 + NW * (NR0 + row);
        if (sgitg == 0) {
            sh_gate[row][tiisg] = 0.0f;
            sh_up[row][tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sh_gate[row][sgitg] = sumg[row];
            sh_up[row][sgitg] = sumu[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *gate_f32 = (device float *)dst_gate +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *up_f32 = (device float *)dst_up +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *mid_f32 = (device float *)dst_mid +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < row_count; ++row) {
        const float gate = simd_sum(sh_gate[row][tiisg]);
        const float up = simd_sum(sh_up[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const uint out_row = r0 + row;
            if (STORE_GATE_UP) {
                gate_f32[out_row] = gate;
                up_f32[out_row] = up;
            }
            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = silu * u;
        }
    }
}

template<short NR0>
void kernel_core_shared_down_q8_0_k_impl(
        const int k_count,
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = k_count/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, NSG, shmem);
}

typedef struct {
    int32_t tp_rank;
    int32_t tp_world;
    int32_t n_expert;
    int32_t n_expert_used;
    int32_t shared_dim;
    int32_t lane_granule;
    int32_t shift_q16;
    int32_t rank1_first;
} ds4_metal_shared_split_args;

static inline void ds4_shared_split_range(
        constant ds4_metal_shared_split_args &sp,
        device const int32_t *ids,
        thread int &base,
        thread int &count) {
    const int per_rank = sp.rank1_first > 0 ? sp.rank1_first : sp.n_expert / sp.tp_world;
    int n0 = 0;
    for (int i = 0; i < sp.n_expert_used; ++i) {
        n0 += ids[i] < per_rank ? 1 : 0;
    }
    const int n1 = sp.n_expert_used - n0;
    const int64_t delta_q16 =
        (int64_t)(n1 - n0) * (int64_t)sp.shift_q16 * (int64_t)sp.shared_dim;
    const int delta = (int)(delta_q16 >= 0 ? (delta_q16 >> 16)
                                          : -((-delta_q16) >> 16));
    int lanes0 = sp.shared_dim / 2 + delta;
    lanes0 = clamp(lanes0, 0, sp.shared_dim);
    const int granule = sp.lane_granule;
    lanes0 = ((lanes0 + granule / 2) / granule) * granule;
    lanes0 = min(lanes0, sp.shared_dim);
    if (sp.tp_rank == 0) {
        base = 0;
        count = (int)lanes0;
    } else {
        base = (int)lanes0;
        count = sp.shared_dim - (int)lanes0;
    }
}

[[host_name("kernel_core_shared_gate_up_swiglu_q8_0_split")]]
kernel void kernel_core_shared_gate_up_swiglu_q8_0_split(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_shared_split_args & sp,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    int base = 0;
    int count = 0;
    ds4_shared_split_range(sp, (device const int32_t *)ids, base, count);
    if ((int)tgpig.x * N_R0_Q8_0 >= count) return;
    const uint64_t lane_bytes = (uint64_t)base * (uint64_t)args.nb01;
    kernel_core_shared_gate_up_swiglu_q8_0_rows_impl<N_R0_Q8_0, true>(
            count, args, src0_gate + lane_bytes, src0_up + lane_bytes, src1,
            dst_gate, dst_up, dst_mid, clamp_value, shmem,
            tgpig, tiisg, sgitg);
}

[[host_name("kernel_core_shared_down_q8_0_split")]]
kernel void kernel_core_shared_down_q8_0_split(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_shared_split_args & sp,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    int base = 0;
    int count = 0;
    ds4_shared_split_range(sp, (device const int32_t *)ids, base, count);
    const uint64_t k_bytes = ((uint64_t)base / QK8_0) * (uint64_t)args.nb00;
    kernel_core_shared_down_q8_0_k_impl<N_R0_Q8_0>(
            count, args, src0 + k_bytes, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template <bool RB, bool STORE_GATE_UP>
static inline void ds4_core_shared_mid_cohorts(
        constant ds4_metal_args_mul_mv & sargs,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        const float clamp_value,
        threadgroup  char * shmem,
        const uint shared_tg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NSG = 4;
    constexpr short NR0 = 2;
    constexpr short NQ  = 8;

    const uint   cohort = sgitg >> 2;
    const ushort vsg    = sgitg & 3u;
    const uint   vt     = shared_tg * 2u + cohort;

    const int nb = sargs.ne00 / QK8_0;
    const int r0 = vt * NR0;

    device const float *y = (device const float *) src1;

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)(r0 + row) * sargs.nb01;
        ag[row] = (device const block_q8_0 *)(src0_gate + offset0);
        au[row] = (device const block_q8_0 *)(src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = vsg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t *qg = ag[row][ib].qs + il * NQ;
            device const int8_t *qu = au[row][ib].qs + il * NQ;

            float sg = 0.f;
            float su = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sg += qg[i] * yl[i];
                su += qu[i] * yl[i];
            }

            sumg[row] += sg * ag[row][ib].d;
            sumu[row] += su * au[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32 = (threadgroup float *)shmem + cohort * (2*NR0*NW);
    threadgroup float *sh_gate[NR0];
    threadgroup float *sh_up[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sh_gate[row] = shmem_f32 + NW * row;
        sh_up[row]   = shmem_f32 + NW * (NR0 + row);
        if (vsg == 0) {
            sh_gate[row][tiisg] = 0.0f;
            sh_up[row][tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sh_gate[row][vsg] = sumg[row];
            sh_up[row][vsg] = sumu[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *gate_f32 = (device float *)dst_gate;
    device float *up_f32   = (device float *)dst_up;
    device float *mid_f32  = (device float *)dst_mid;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < sargs.ne01; ++row) {
        const float gate = ds4_store_value<RB>(simd_sum(sh_gate[row][tiisg]));
        const float up = ds4_store_value<RB>(simd_sum(sh_up[row][tiisg]));
        if (tiisg == 0 && vsg == 0) {
            const uint out_row = r0 + row;
            if (STORE_GATE_UP) {
                gate_f32[out_row] = gate;
                up_f32[out_row] = up;
            }
            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = ds4_store_value<RB>(silu * u);
        }
    }
}

template <bool RB, short T>
static inline void ds4_core_shared_mid_cohorts_tok(
        constant ds4_metal_args_mul_mv & sargs,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_mid,
        const float clamp_value,
        threadgroup  char * shmem,
        const uint shared_tg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NSG = 4;
    constexpr short NR0 = 2;
    constexpr short NQ  = 8;

    const uint   cohort = sgitg >> 2;
    const ushort vsg    = sgitg & 3u;
    const uint   vt     = shared_tg * 2u + cohort;

    const int nb = sargs.ne00 / QK8_0;
    const int r0 = vt * NR0;

    device const float *y = (device const float *) src1;

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)(r0 + row) * sargs.nb01;
        ag[row] = (device const block_q8_0 *)(src0_gate + offset0);
        au[row] = (device const block_q8_0 *)(src0_up   + offset0);
    }

    float sumg[T][NR0];
    float sumu[T][NR0];
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumg[t][row] = 0.f;
            sumu[t][row] = 0.f;
        }
    }

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = vsg * NQ + ix;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        if constexpr (T <= 4) {
            float yl[T][NQ];
            FOR_UNROLL (short t = 0; t < T; ++t) {
                device const float *yb = y + (uint64_t)t * sargs.ne00 + ib * QK8_0 + il * NQ;
                core_f32_load8(yb, yl[t]);
            }
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                float g8[NQ], u8[NQ];
                core_q8_0_load8(ag[row][ib].qs + il * NQ, g8);
                core_q8_0_load8(au[row][ib].qs + il * NQ, u8);
                const float dg = ag[row][ib].d;
                const float du = au[row][ib].d;
                FOR_UNROLL (short t = 0; t < T; ++t) {
                    float sg = 0.f, su = 0.f;
                    FOR_UNROLL (short i = 0; i < NQ; ++i) {
                        sg += g8[i] * yl[t][i];
                        su += u8[i] * yl[t][i];
                    }
                    sumg[t][row] += sg * dg;
                    sumu[t][row] += su * du;
                }
            }
        } else {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                float g8[NQ], u8[NQ];
                core_q8_0_load8(ag[row][ib].qs + il * NQ, g8);
                core_q8_0_load8(au[row][ib].qs + il * NQ, u8);
                const float dg = ag[row][ib].d;
                const float du = au[row][ib].d;
                FOR_UNROLL (short t = 0; t < T; ++t) {
                    device const float *yb = y + (uint64_t)t * sargs.ne00 + ib * QK8_0 + il * NQ;
                    float yl[NQ];
                    core_f32_load8(yb, yl);
                    float sg = 0.f, su = 0.f;
                    FOR_UNROLL (short i = 0; i < NQ; ++i) {
                        sg += g8[i] * yl[i];
                        su += u8[i] * yl[i];
                    }
                    sumg[t][row] += sg * dg;
                    sumu[t][row] += su * du;
                }
            }
        }
    }

    threadgroup float *sh = (threadgroup float *)shmem + cohort * (T * 2 * NR0 * NW);
    FOR_UNROLL (short t = 0; t < T; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (vsg == 0) {
                sh[(t * 2 * NR0 + row) * NW + tiisg] = 0.0f;
                sh[(t * 2 * NR0 + NR0 + row) * NW + tiisg] = 0.0f;
            }
            sumg[t][row] = simd_sum(sumg[t][row]);
            sumu[t][row] = simd_sum(sumu[t][row]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        FOR_UNROLL (short t = 0; t < T; ++t) {
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                sh[(t * 2 * NR0 + row) * NW + vsg] = sumg[t][row];
                sh[(t * 2 * NR0 + NR0 + row) * NW + vsg] = sumu[t][row];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (vsg != 0) return;
    FOR_UNROLL (short t = 0; t < T; ++t) {
        device float *mid_f32 = (device float *)dst_mid + (uint64_t)t * sargs.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row >= sargs.ne01) continue;
            const float gate = ds4_store_value<RB>(simd_sum(sh[(t * 2 * NR0 + row) * NW + tiisg]));
            const float up = ds4_store_value<RB>(simd_sum(sh[(t * 2 * NR0 + NR0 + row) * NW + tiisg]));
            if (tiisg == 0) {
                const uint out_row = r0 + row;
                float g = gate;
                float u = up;
                if (clamp_value > 1.0e-6f) {
                    g = min(g, clamp_value);
                    u = clamp(u, -clamp_value, clamp_value);
                }
                const float silu = g / (1.0f + exp(-g));
                mid_f32[out_row] = ds4_store_value<RB>(silu * u);
            }
        }
    }
}

#define DS4_CORE_SHARED_MID_Q8_0_TOK_RBF16(T_) \
[[host_name("kernel_core_shared_mid_swiglu_q8_0_tok" #T_ "_rbf16")]] \
kernel void kernel_core_shared_mid_swiglu_q8_0_tok##T_##_rbf16( \
        constant ds4_metal_args_mul_mv & sargs, \
        device const char * src0_gate, \
        device const char * src0_up, \
        device const char * src1, \
        device       char * dst_mid, \
        constant     float &clamp_value, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    ds4_core_shared_mid_cohorts_tok<true, T_>(sargs, src0_gate, src0_up, src1, dst_mid, clamp_value, shmem, \
                                              tgpig.x, tiisg, sgitg); \
}

DS4_CORE_SHARED_MID_Q8_0_TOK_RBF16(2) DS4_CORE_SHARED_MID_Q8_0_TOK_RBF16(3) DS4_CORE_SHARED_MID_Q8_0_TOK_RBF16(4)
DS4_CORE_SHARED_MID_Q8_0_TOK_RBF16(5) DS4_CORE_SHARED_MID_Q8_0_TOK_RBF16(6) DS4_CORE_SHARED_MID_Q8_0_TOK_RBF16(7)
DS4_CORE_SHARED_MID_Q8_0_TOK_RBF16(8)

kernel void kernel_core_router_shared_gate_up_q8_0(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mul_mv & sargs,
        device const char * src0_router,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_router,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    const uint router_tgs = ((uint)args.ne01 + 1u) / 2u;

    if (tgpig.x < router_tgs) {
        constexpr short NSG = 8;
        constexpr short NR0 = 2;
        constexpr short NB  = 32;
        constexpr short NF  = 16;
        constexpr short NF4 = NF/4;

        const int nb = args.ne00/NB;
        const int r0 = tgpig.x*NR0;

        device const float4 * y4 = (device const float4 *) src1;

        device const half4 * ax4[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            ax4[row] = (device const half4 *)
                (src0_router + (uint64_t)(r0 + row)*args.nb01);
        }

        float sumf[NR0] = { 0.f };

        const short ix = tiisg/(NW/NF);
        const short il = tiisg%(NW/NF);
        const int ib0 = sgitg*NF + ix;

        device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

        for (int ib = ib0; ib < nb; ib += NSG*NF) {
            float4 yl4[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                yl4[i] = yb4[i];
            }

            FOR_UNROLL (short row = 0; row < NR0; row++) {
                device const half4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(float4(xb4[i]), yl4[i]);
                }

                sumf[row] += sumq;
            }

            yb4 += NSG*NF*NW/4;
        }

        device float * dst_f32 = (device float *) dst_router;
        helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01,
                                        tiisg, sgitg, NSG, shmem);
        return;
    }

    ds4_core_shared_mid_cohorts<false, true>(sargs, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
                                             clamp_value, shmem, tgpig.x - router_tgs, tiisg, sgitg);
}

kernel void kernel_core_qkv_pair_quad_compressor_store_q8_0(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        constant ds4_metal_args_mul_mv & cargs,
        constant ds4_metal_args_compressor_pair_store & store0,
        constant ds4_metal_args_compressor_pair_store & store1,
        constant uint & pair_vtgs,
        device const char * qw0,
        device const char * qw1,
        device const char * cw0a,
        device const char * cw0b,
        device const char * cw1a,
        device const char * cw1b,
        device const char * src1,
        device       char * dst0,
        device       char * dst1,
        device       char * cdst_a0,
        device       char * cdst_b0,
        device       char * cdst_a1,
        device       char * cdst_b1,
        device const char * ape0,
        device const char * ape1,
        device       float * state0_kv,
        device       float * state0_score,
        device       float * state1_kv,
        device       float * state1_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig  [[threadgroup_position_in_grid]],
        ushort tiitg  [[thread_index_in_threadgroup]],
        ushort tiisg  [[thread_index_in_simdgroup]],
        ushort sgitg  [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    const uint pair_ctgs = (pair_vtgs + 1u) / 2u;

    if (tgpig.x < pair_ctgs) {
        constexpr short NSG = 4;
        constexpr short NQ  = 8;
        constexpr short NR0 = 2;
        const uint   cohort = sgitg >> 2;
        const ushort vsg    = sgitg & 3u;
        const uint   vt     = tgpig.x * 2u + cohort;
        const bool   valid  = vt < pair_vtgs;

        const int r0 = vt * NR0;
        const bool active_a = valid && r0 < args0.ne01;
        const bool active_b = valid && r0 < args1.ne01;
        const int nb = args0.ne00 / QK8_0;

        device const float *y = (device const float *)src1;
        device const block_q8_0 *ax_a[NR0];
        device const block_q8_0 *ax_b[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const int out_row = r0 + row;
            ax_a[row] = active_a && out_row < args0.ne01
                ? (device const block_q8_0 *)(qw0 + (uint64_t)out_row * args0.nb01)
                : (device const block_q8_0 *)qw0;
            ax_b[row] = active_b && out_row < args1.ne01
                ? (device const block_q8_0 *)(qw1 + (uint64_t)out_row * args1.nb01)
                : (device const block_q8_0 *)qw1;
        }

        float suma[NR0] = { 0.f };
        float sumb[NR0] = { 0.f };
        const short ix = tiisg / (NW / NQ);
        const short il = tiisg % (NW / NQ);
        const int ib0 = vsg * NQ + ix;
        float yl[NQ];
        device const float *yb = y + ib0 * QK8_0 + il * NQ;

        if (valid) {
            for (int ib = ib0; ib < nb; ib += NSG * NQ) {
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    yl[i] = yb[i];
                }
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    const int out_row = r0 + row;
                    if (active_a && out_row < args0.ne01) {
                        device const int8_t *qs = ax_a[row][ib].qs + il * NQ;
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NQ; ++i) {
                            sumq += qs[i] * yl[i];
                        }
                        suma[row] += sumq * ax_a[row][ib].d;
                    }
                    if (active_b && out_row < args1.ne01) {
                        device const int8_t *qs = ax_b[row][ib].qs + il * NQ;
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NQ; ++i) {
                            sumq += qs[i] * yl[i];
                        }
                        sumb[row] += sumq * ax_b[row][ib].d;
                    }
                }
                yb += NSG * NQ * QK8_0;
            }
        }

        threadgroup float *shared =
            (threadgroup float *)shmem + cohort * (2 * NR0 * NW);
        threadgroup float *sha[NR0];
        threadgroup float *shb[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sha[row] = shared + NW * row;
            shb[row] = shared + NW * (NR0 + row);
            if (vsg == 0) {
                sha[row][tiisg] = 0.0f;
                if (active_b) shb[row][tiisg] = 0.0f;
            }
            suma[row] = simd_sum(suma[row]);
            if (active_b) sumb[row] = simd_sum(sumb[row]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (tiisg == 0) {
                sha[row][vsg] = suma[row];
                if (active_b) shb[row][vsg] = sumb[row];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float *out_a = (device float *)dst0;
        device float *out_b = (device float *)dst1;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float total_a = simd_sum(sha[row][tiisg]);
            if (tiisg == 0 && vsg == 0) {
                const int out_row = r0 + row;
                if (active_a && out_row < args0.ne01) out_a[out_row] = total_a;
            }
            if (active_b) {
                const float total_b = simd_sum(shb[row][tiisg]);
                if (tiisg == 0 && vsg == 0) {
                    const int out_row = r0 + row;
                    if (out_row < args1.ne01) out_b[out_row] = total_b;
                }
            }
        }
        return;
    }

    constexpr short NR0 = 2;
    const uint lx = tgpig.x - pair_ctgs;
    const uint tgs0 = ((uint)store0.width + NR0 - 1u) / NR0;
    const bool second = lx >= tgs0;

    uint3 local_tgpig = tgpig;
    local_tgpig.x = second ? lx - tgs0 : lx;

    ds4_metal_args_mul_mv largs = cargs;
    largs.nr0 = NR0;
    largs.ne01 = second ? (int32_t)store1.width : (int32_t)store0.width;

    if (!second) {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, cw0a, cw0b, src1, cdst_a0, cdst_b0,
                shmem, local_tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, cw1a, cw1b, src1, cdst_a1, cdst_b1,
                shmem, local_tgpig, tiisg, sgitg);
    }

    threadgroup_barrier(mem_flags::mem_device);

    constant ds4_metal_args_compressor_pair_store & store = second ? store1 : store0;
    if (tiitg >= NR0 || store.width == 0u || store.ratio == 0u) {
        return;
    }
    const uint col = local_tgpig.x * (uint)NR0 + tiitg;
    if (col >= store.width) return;

    const uint pos_mod = store.pos % store.ratio;
    const uint dst_row = store.ratio == 4u ? store.ratio + pos_mod : pos_mod;
    const uint dst = dst_row * store.width + col;
    const uint ape_i = pos_mod * store.width + col;

    device volatile const float * projected_kv = second
        ? (device volatile const float *)cdst_a1
        : (device volatile const float *)cdst_a0;
    device volatile const float * projected_score = second
        ? (device volatile const float *)cdst_b1
        : (device volatile const float *)cdst_b0;
    device const char * ape = second ? ape1 : ape0;
    device float * state_kv = second ? state1_kv : state0_kv;
    device float * state_score = second ? state1_score : state0_score;

    float ape_v;
    if (store.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = projected_kv[col];
    state_score[dst] = projected_score[col] + ape_v;
}
