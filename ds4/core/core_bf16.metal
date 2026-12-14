static inline float core_bf16_to_f32(ushort value) {
    return as_type<float>((uint)value << 16);
}

struct core_bf16_matmul_args {
    uint in_dim;
    uint out_dim;
    uint n_rows;
};

static inline void core_mul_mv_bf16_f32_row(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint2                            tgpig,
        ushort                           lane,
        ushort                           sg,
        ushort                           nsg) {
    const uint out_row = tgpig.x * (uint)nsg + sg;
    const uint token = tgpig.y;
    if (out_row >= args.out_dim || token >= args.n_rows) return;

    device const ushort *w = weights + (ulong)out_row * args.in_dim;
    device const float *xr = x + (ulong)token * args.in_dim;
    float sum = 0.0f;
    uint k = lane;
    for (; k + 224u < args.in_dim; k += 256u) {
        const ushort w0 = w[k];
        const ushort w1 = w[k + 32u];
        const ushort w2 = w[k + 64u];
        const ushort w3 = w[k + 96u];
        const ushort w4 = w[k + 128u];
        const ushort w5 = w[k + 160u];
        const ushort w6 = w[k + 192u];
        const ushort w7 = w[k + 224u];
        const float x0 = xr[k];
        const float x1 = xr[k + 32u];
        const float x2 = xr[k + 64u];
        const float x3 = xr[k + 96u];
        const float x4 = xr[k + 128u];
        const float x5 = xr[k + 160u];
        const float x6 = xr[k + 192u];
        const float x7 = xr[k + 224u];
        sum = fma(core_bf16_to_f32(w0), x0, sum);
        sum = fma(core_bf16_to_f32(w1), x1, sum);
        sum = fma(core_bf16_to_f32(w2), x2, sum);
        sum = fma(core_bf16_to_f32(w3), x3, sum);
        sum = fma(core_bf16_to_f32(w4), x4, sum);
        sum = fma(core_bf16_to_f32(w5), x5, sum);
        sum = fma(core_bf16_to_f32(w6), x6, sum);
        sum = fma(core_bf16_to_f32(w7), x7, sum);
    }
    for (; k < args.in_dim; k += 32u) {
        sum = fma(core_bf16_to_f32(w[k]), xr[k], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) out[(ulong)token * args.out_dim + out_row] = sum;
}

kernel void kernel_core_mul_mv_bf16_f32(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    core_mul_mv_bf16_f32_row(args, weights, x, out,
                              tgpig, lane, sg, nsg);
}

static inline float4 core_bf16x4_lo(uint2 w) {
    return float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u),
                  as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u));
}

template <short R, short T>
static inline void core_mul_mv_bf16_f32_wide_body(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint                             tgx,
        ushort                           lane,
        ushort                           sg,
        ushort                           nsg) {
    const uint row0 = (tgx * (uint)nsg + sg) * (uint)R;
    if (row0 >= args.out_dim) return;
    const uint in_dim = args.in_dim;

    float acc[T][R];
    for (short t = 0; t < T; t++)
        for (short r = 0; r < R; r++) acc[t][r] = 0.0f;

    if constexpr (R == 1) {
        device const ushort *w = weights + (ulong)row0 * in_dim;
        for (uint k = (uint)lane * 8u; k < in_dim; k += 256u) {
            const uint4 wv = *(device const uint4 *)(w + k);
            const float4 wa = core_bf16x4_lo(wv.xy);
            const float4 wb = core_bf16x4_lo(wv.zw);
            for (short t = 0; t < T; t++) {
                device const float4 *xp =
                    (device const float4 *)(x + (ulong)t * in_dim + k);
                acc[t][0] += dot(wa, xp[0]) + dot(wb, xp[1]);
            }
        }
    } else {
        for (uint k = (uint)lane * 8u; k < in_dim; k += 256u) {
            float4 xa[T], xb[T];
            for (short t = 0; t < T; t++) {
                device const float4 *xp =
                    (device const float4 *)(x + (ulong)t * in_dim + k);
                xa[t] = xp[0];
                xb[t] = xp[1];
            }
            for (short r = 0; r < R; r++) {
                const uint row = row0 + (uint)r;
                if (row >= args.out_dim) break;
                const uint4 wv = *(device const uint4 *)(weights + (ulong)row * in_dim + k);
                const float4 wa = core_bf16x4_lo(wv.xy);
                const float4 wb = core_bf16x4_lo(wv.zw);
                for (short t = 0; t < T; t++)
                    acc[t][r] += dot(wa, xa[t]) + dot(wb, xb[t]);
            }
        }
    }

    for (short r = 0; r < R; r++) {
        const uint row = row0 + (uint)r;
        if (row >= args.out_dim) break;
        for (short t = 0; t < T; t++) {
            const float s = simd_sum(acc[t][r]);
            if (lane == 0u) out[(ulong)t * args.out_dim + row] = s;
        }
    }
}

template <short R, short T>
kernel void kernel_core_mul_mv_bf16_f32_wide(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint tgx [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    core_mul_mv_bf16_f32_wide_body<R, T>(args, weights, x, out, tgx, lane, sg, nsg);
}

typedef decltype(kernel_core_mul_mv_bf16_f32_wide<1, 1>) core_mul_mv_bf16_wide_t;

#define CORE_BF16_WIDE(T_) \
    template [[host_name("kernel_core_mul_mv_bf16_f32_wide_t" #T_)]] \
    kernel core_mul_mv_bf16_wide_t kernel_core_mul_mv_bf16_f32_wide<1, T_>;
CORE_BF16_WIDE(1) CORE_BF16_WIDE(2) CORE_BF16_WIDE(3) CORE_BF16_WIDE(4)
CORE_BF16_WIDE(5) CORE_BF16_WIDE(6) CORE_BF16_WIDE(7) CORE_BF16_WIDE(8)

static inline void core_mul_mv_bf16_f32_wide_sh16_body(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint                             tgx,
        ushort                           lane,
        ushort                           sg,
        ushort                           nsg,
        threadgroup float4              (*xsh0)[32],
        threadgroup float4              (*xsh1)[32]) {
    const uint in_dim = args.in_dim;
    const uint n_rows = args.n_rows;
    const uint row = tgx * (uint)nsg + (uint)sg;
    const bool active = row < args.out_dim;
    device const ushort *w = active ? (weights + (ulong)row * in_dim) : weights;
    float acc[16];
    for (uint t = 0u; t < 16u; t++) acc[t] = 0.0f;
    for (uint k0 = 0u; k0 < in_dim; k0 += 256u) {
        const uint k = k0 + (uint)lane * 8u;
        if (k < in_dim) {
            if ((uint)sg < n_rows) {
                device const float4 *xp0 =
                    (device const float4 *)(x + (ulong)sg * in_dim + k);
                xsh0[sg][lane] = xp0[0];
                xsh1[sg][lane] = xp0[1];
            }
            if ((uint)sg + 8u < n_rows) {
                device const float4 *xp1 =
                    (device const float4 *)(x + (ulong)((uint)sg + 8u) * in_dim + k);
                xsh0[sg + 8u][lane] = xp1[0];
                xsh1[sg + 8u][lane] = xp1[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && k < in_dim) {
            const uint4 wv = *(device const uint4 *)(w + k);
            const float4 wa = core_bf16x4_lo(wv.xy);
            const float4 wb = core_bf16x4_lo(wv.zw);
            #pragma unroll
            for (uint t = 0u; t < 16u; t++) {
                if (t < n_rows) {
                    acc[t] += dot(wa, xsh0[t][lane]) + dot(wb, xsh1[t][lane]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        #pragma unroll
        for (uint t = 0u; t < 16u; t++) {
            if (t < n_rows) {
                const float s = simd_sum(acc[t]);
                if (lane == 0u) out[(ulong)t * args.out_dim + row] = s;
            }
        }
    }
}

kernel void kernel_core_mul_mv_bf16_f32_wide_sh16(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint tgx [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float4 xsh0[16][32];
    threadgroup float4 xsh1[16][32];
    core_mul_mv_bf16_f32_wide_sh16_body(args, weights, x, out, tgx, lane, sg, nsg, xsh0, xsh1);
}

kernel void kernel_core_mul_mv_bf16_f32_wide_rows(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    core_mul_mv_bf16_f32_wide_body<1, 1>(args, weights, x + (ulong)tgpig.x * args.in_dim,
                                         out + (ulong)tgpig.x * args.out_dim, tgpig.y, lane, sg, nsg);
}

template <short T>
static inline void core_mul_mv_bf16_f32_splitk_body(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint                             row,
        ushort                           lane,
        ushort                           sg,
        ushort                           nsg,
        threadgroup float              (*partial)[16]) {
    const uint in_dim = args.in_dim;
    device const ushort *w = weights + (ulong)row * in_dim;

    float acc[T];
    for (short t = 0; t < T; t++) acc[t] = 0.0f;
    const uint step = 256u * (uint)nsg;
    for (uint k = ((uint)sg * 32u + (uint)lane) * 8u; k < in_dim; k += step) {
        const uint4 wv = *(device const uint4 *)(w + k);
        const float4 wa = core_bf16x4_lo(wv.xy);
        const float4 wb = core_bf16x4_lo(wv.zw);
        for (short t = 0; t < T; t++) {
            device const float4 *xp = (device const float4 *)(x + (ulong)t * in_dim + k);
            acc[t] += dot(wa, xp[0]) + dot(wb, xp[1]);
        }
    }
    for (short t = 0; t < T; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) partial[sg][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < (ushort)T) {
        float s = 0.0f;
        for (ushort i = 0; i < nsg; i++) s += partial[i][lane];
        out[(ulong)lane * args.out_dim + row] = s;
    }
}

template <short T>
kernel void kernel_core_mul_mv_bf16_f32_splitk(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint row [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[8][16];
    core_mul_mv_bf16_f32_splitk_body<T>(args, weights, x, out, row, lane, sg, nsg, partial);
}

typedef decltype(kernel_core_mul_mv_bf16_f32_splitk<1>) core_mul_mv_bf16_splitk_t;

#define CORE_BF16_SPLITK(T_) \
    template [[host_name("kernel_core_mul_mv_bf16_f32_splitk_t" #T_)]] \
    kernel core_mul_mv_bf16_splitk_t kernel_core_mul_mv_bf16_f32_splitk<T_>;
CORE_BF16_SPLITK(1) CORE_BF16_SPLITK(2) CORE_BF16_SPLITK(3) CORE_BF16_SPLITK(4)
CORE_BF16_SPLITK(5) CORE_BF16_SPLITK(6) CORE_BF16_SPLITK(7) CORE_BF16_SPLITK(8)
CORE_BF16_SPLITK(9) CORE_BF16_SPLITK(10) CORE_BF16_SPLITK(11) CORE_BF16_SPLITK(12)
CORE_BF16_SPLITK(13) CORE_BF16_SPLITK(14) CORE_BF16_SPLITK(15) CORE_BF16_SPLITK(16)

kernel void kernel_core_mul_mv_bf16_f32_splitk_rows(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[8][16];
    core_mul_mv_bf16_f32_splitk_body<1>(args, weights, x + (ulong)tgpig.x * args.in_dim,
                                        out + (ulong)tgpig.x * args.out_dim, tgpig.y, lane, sg, nsg, partial);
}

kernel void kernel_core_mul_mv_bf16_f32_row_rows(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    core_mul_mv_bf16_f32_row(args, weights, x, out, uint2(tgpig.y, tgpig.x), lane, sg, nsg);
}

kernel void kernel_core_mul_mv_bf16_f32_qkv(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights_q,
        device const ushort             *weights_k,
        device const ushort             *weights_v,
        device const float              *x,
        device float                    *out_q,
        device float                    *out_k,
        device float                    *out_v,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    device const ushort *weights = tgpig.z == 0u ? weights_q :
                                     (tgpig.z == 1u ? weights_k : weights_v);
    device float *out = tgpig.z == 0u ? out_q :
                            (tgpig.z == 1u ? out_k : out_v);
    core_mul_mv_bf16_f32_row(args, weights, x, out,
                              tgpig.xy, lane, sg, nsg);
}

kernel void kernel_core_mul_mv_bf16_f32_qkv_rows(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights_q,
        device const ushort             *weights_k,
        device const ushort             *weights_v,
        device const float              *x,
        device float                    *out_q,
        device float                    *out_k,
        device float                    *out_v,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    device const ushort *weights = tgpig.z == 0u ? weights_q :
                                     (tgpig.z == 1u ? weights_k : weights_v);
    device float *out = tgpig.z == 0u ? out_q :
                            (tgpig.z == 1u ? out_k : out_v);
    core_mul_mv_bf16_f32_row(args, weights, x, out,
                              uint2(tgpig.y, tgpig.x), lane, sg, nsg);
}

static inline void core_mul_mv_bf16_f32_splitk_multi_body(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint                             row,
        ushort                           lane,
        ushort                           sg,
        ushort                           nsg,
        threadgroup float              (*partial)[16]) {
    if (row >= args.out_dim) return;
    core_mul_mv_bf16_f32_splitk_body<1>(args, weights, x, out, row, lane, sg, nsg, partial);
}

kernel void kernel_core_mul_mv_bf16_f32_splitk_multi3(
        constant core_bf16_matmul_args &args0,
        constant core_bf16_matmul_args &args1,
        constant core_bf16_matmul_args &args2,
        device const ushort             *weights0,
        device const ushort             *weights1,
        device const ushort             *weights2,
        device const float              *x0,
        device const float              *x1,
        device const float              *x2,
        device float                    *out0,
        device float                    *out1,
        device float                    *out2,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[8][16];
    const uint which = tgpig.y;
    const uint row = tgpig.x;
    constant core_bf16_matmul_args &args = which == 1u ? args1 : (which == 2u ? args2 : args0);
    device const ushort *weights = weights0;
    device const float *x = x0;
    device float *out = out0;
    if (which == 1u) { weights = weights1; x = x1; out = out1; }
    else if (which == 2u) { weights = weights2; x = x2; out = out2; }
    core_mul_mv_bf16_f32_splitk_multi_body(args, weights, x, out, row, lane, sg, nsg, partial);
}

kernel void kernel_core_mul_mv_bf16_f32_splitk_multi3_rows(
        constant core_bf16_matmul_args &args0,
        constant core_bf16_matmul_args &args1,
        constant core_bf16_matmul_args &args2,
        device const ushort             *weights0,
        device const ushort             *weights1,
        device const ushort             *weights2,
        device const float              *x0,
        device const float              *x1,
        device const float              *x2,
        device float                    *out0,
        device float                    *out1,
        device float                    *out2,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[8][16];
    const uint which = tgpig.z;
    const uint row = tgpig.y;
    constant core_bf16_matmul_args &args = which == 1u ? args1 : (which == 2u ? args2 : args0);
    device const ushort *weights = weights0;
    device const float *x = x0;
    device float *out = out0;
    if (which == 1u) { weights = weights1; x = x1; out = out1; }
    else if (which == 2u) { weights = weights2; x = x2; out = out2; }
    core_mul_mv_bf16_f32_splitk_multi_body(args, weights, x + (ulong)tgpig.x * args.in_dim,
                                           out + (ulong)tgpig.x * args.out_dim, row, lane, sg, nsg, partial);
}

static inline void core_mul_mv_bf16_f32_wide_multi_body(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint                             tgx,
        ushort                           lane,
        ushort                           sg,
        ushort                           nsg) {
    core_mul_mv_bf16_f32_wide_body<1, 1>(args, weights, x, out, tgx, lane, sg, nsg);
}

kernel void kernel_core_mul_mv_bf16_f32_wide_multi3(
        constant core_bf16_matmul_args &args0,
        constant core_bf16_matmul_args &args1,
        constant core_bf16_matmul_args &args2,
        device const ushort             *weights0,
        device const ushort             *weights1,
        device const ushort             *weights2,
        device const float              *x0,
        device const float              *x1,
        device const float              *x2,
        device float                    *out0,
        device float                    *out1,
        device float                    *out2,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint which = tgpig.y;
    constant core_bf16_matmul_args &args = which == 1u ? args1 : (which == 2u ? args2 : args0);
    device const ushort *weights = weights0;
    device const float *x = x0;
    device float *out = out0;
    if (which == 1u) { weights = weights1; x = x1; out = out1; }
    else if (which == 2u) { weights = weights2; x = x2; out = out2; }
    core_mul_mv_bf16_f32_wide_multi_body(args, weights, x, out, tgpig.x, lane, sg, nsg);
}

kernel void kernel_core_mul_mv_bf16_f32_wide_multi3_rows(
        constant core_bf16_matmul_args &args0,
        constant core_bf16_matmul_args &args1,
        constant core_bf16_matmul_args &args2,
        device const ushort             *weights0,
        device const ushort             *weights1,
        device const ushort             *weights2,
        device const float              *x0,
        device const float              *x1,
        device const float              *x2,
        device float                    *out0,
        device float                    *out1,
        device float                    *out2,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint which = tgpig.z;
    constant core_bf16_matmul_args &args = which == 1u ? args1 : (which == 2u ? args2 : args0);
    device const ushort *weights = weights0;
    device const float *x = x0;
    device float *out = out0;
    if (which == 1u) { weights = weights1; x = x1; out = out1; }
    else if (which == 2u) { weights = weights2; x = x2; out = out2; }
    core_mul_mv_bf16_f32_wide_multi_body(args, weights, x + (ulong)tgpig.x * args.in_dim,
                                         out + (ulong)tgpig.x * args.out_dim, tgpig.y, lane, sg, nsg);
}

template <short T>
kernel void kernel_core_mul_mv_bf16_f32_splitk_multi3_tok(
        constant core_bf16_matmul_args &args0,
        constant core_bf16_matmul_args &args1,
        constant core_bf16_matmul_args &args2,
        device const ushort             *weights0,
        device const ushort             *weights1,
        device const ushort             *weights2,
        device const float              *x0,
        device const float              *x1,
        device const float              *x2,
        device float                    *out0,
        device float                    *out1,
        device float                    *out2,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[8][16];
    const uint which = tgpig.y;
    const uint row = tgpig.x;
    constant core_bf16_matmul_args &args = which == 1u ? args1 : (which == 2u ? args2 : args0);
    if (row >= args.out_dim) return;
    device const ushort *weights = weights0;
    device const float *x = x0;
    device float *out = out0;
    if (which == 1u) { weights = weights1; x = x1; out = out1; }
    else if (which == 2u) { weights = weights2; x = x2; out = out2; }
    core_mul_mv_bf16_f32_splitk_body<T>(args, weights, x, out, row, lane, sg, nsg, partial);
}

typedef decltype(kernel_core_mul_mv_bf16_f32_splitk_multi3_tok<2>) core_mul_mv_bf16_splitk_multi3_tok_t;
#define CORE_BF16_SPLITK_MULTI3_TOK(T_) \
    template [[host_name("kernel_core_mul_mv_bf16_f32_splitk_multi3_t" #T_)]] \
    kernel core_mul_mv_bf16_splitk_multi3_tok_t kernel_core_mul_mv_bf16_f32_splitk_multi3_tok<T_>;
CORE_BF16_SPLITK_MULTI3_TOK(2) CORE_BF16_SPLITK_MULTI3_TOK(3) CORE_BF16_SPLITK_MULTI3_TOK(4)
CORE_BF16_SPLITK_MULTI3_TOK(5) CORE_BF16_SPLITK_MULTI3_TOK(6) CORE_BF16_SPLITK_MULTI3_TOK(7)
CORE_BF16_SPLITK_MULTI3_TOK(8) CORE_BF16_SPLITK_MULTI3_TOK(9) CORE_BF16_SPLITK_MULTI3_TOK(10)
CORE_BF16_SPLITK_MULTI3_TOK(11) CORE_BF16_SPLITK_MULTI3_TOK(12) CORE_BF16_SPLITK_MULTI3_TOK(13)
CORE_BF16_SPLITK_MULTI3_TOK(14) CORE_BF16_SPLITK_MULTI3_TOK(15) CORE_BF16_SPLITK_MULTI3_TOK(16)

template <short T>
kernel void kernel_core_mul_mv_bf16_f32_wide_multi3_tok(
        constant core_bf16_matmul_args &args0,
        constant core_bf16_matmul_args &args1,
        constant core_bf16_matmul_args &args2,
        device const ushort             *weights0,
        device const ushort             *weights1,
        device const ushort             *weights2,
        device const float              *x0,
        device const float              *x1,
        device const float              *x2,
        device float                    *out0,
        device float                    *out1,
        device float                    *out2,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint which = tgpig.y;
    constant core_bf16_matmul_args &args = which == 1u ? args1 : (which == 2u ? args2 : args0);
    device const ushort *weights = weights0;
    device const float *x = x0;
    device float *out = out0;
    if (which == 1u) { weights = weights1; x = x1; out = out1; }
    else if (which == 2u) { weights = weights2; x = x2; out = out2; }
    core_mul_mv_bf16_f32_wide_body<1, T>(args, weights, x, out, tgpig.x, lane, sg, nsg);
}

typedef decltype(kernel_core_mul_mv_bf16_f32_wide_multi3_tok<2>) core_mul_mv_bf16_wide_multi3_tok_t;
#define CORE_BF16_WIDE_MULTI3_TOK(T_) \
    template [[host_name("kernel_core_mul_mv_bf16_f32_wide_multi3_t" #T_)]] \
    kernel core_mul_mv_bf16_wide_multi3_tok_t kernel_core_mul_mv_bf16_f32_wide_multi3_tok<T_>;
CORE_BF16_WIDE_MULTI3_TOK(2) CORE_BF16_WIDE_MULTI3_TOK(3) CORE_BF16_WIDE_MULTI3_TOK(4)
CORE_BF16_WIDE_MULTI3_TOK(5) CORE_BF16_WIDE_MULTI3_TOK(6) CORE_BF16_WIDE_MULTI3_TOK(7)
CORE_BF16_WIDE_MULTI3_TOK(8)

kernel void kernel_core_mul_mv_bf16_f32_wide_multi3_sh16(
        constant core_bf16_matmul_args &args0,
        constant core_bf16_matmul_args &args1,
        constant core_bf16_matmul_args &args2,
        device const ushort             *weights0,
        device const ushort             *weights1,
        device const ushort             *weights2,
        device const float              *x0,
        device const float              *x1,
        device const float              *x2,
        device float                    *out0,
        device float                    *out1,
        device float                    *out2,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float4 xsh0[16][32];
    threadgroup float4 xsh1[16][32];
    const uint which = tgpig.y;
    constant core_bf16_matmul_args &args = which == 1u ? args1 : (which == 2u ? args2 : args0);
    device const ushort *weights = weights0;
    device const float *x = x0;
    device float *out = out0;
    if (which == 1u) { weights = weights1; x = x1; out = out1; }
    else if (which == 2u) { weights = weights2; x = x2; out = out2; }
    core_mul_mv_bf16_f32_wide_sh16_body(args, weights, x, out, tgpig.x, lane, sg, nsg, xsh0, xsh1);
}

template <short T>
kernel void kernel_core_mul_mv_bf16_f32_splitk_pair(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights_a,
        device const ushort             *weights_b,
        device const float              *x,
        device float                    *out_a,
        device float                    *out_b,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[8][16];
    const uint row = tgpig.x;
    const uint in_dim = args.in_dim;
    device const ushort *w = (tgpig.y == 0u ? weights_a : weights_b) + (ulong)row * in_dim;
    device float *out = tgpig.y == 0u ? out_a : out_b;

    float acc[T];
    for (short t = 0; t < T; t++) acc[t] = 0.0f;
    const uint step = 256u * (uint)nsg;
    for (uint k = ((uint)sg * 32u + (uint)lane) * 8u; k < in_dim; k += step) {
        const uint4 wv = *(device const uint4 *)(w + k);
        const float4 wa = core_bf16x4_lo(wv.xy);
        const float4 wb = core_bf16x4_lo(wv.zw);
        for (short t = 0; t < T; t++) {
            device const float4 *xp = (device const float4 *)(x + (ulong)t * in_dim + k);
            acc[t] += dot(wa, xp[0]) + dot(wb, xp[1]);
        }
    }
    for (short t = 0; t < T; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) partial[sg][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < (ushort)T) {
        float s = 0.0f;
        for (ushort i = 0; i < nsg; i++) s += partial[i][lane];
        out[(ulong)lane * args.out_dim + row] = s;
    }
}

typedef decltype(kernel_core_mul_mv_bf16_f32_splitk_pair<2>) core_mul_mv_bf16_splitk_pair_t;

#define CORE_BF16_SPLITK_PAIR(T_) \
    template [[host_name("kernel_core_mul_mv_bf16_f32_splitk_pair_t" #T_)]] \
    kernel core_mul_mv_bf16_splitk_pair_t kernel_core_mul_mv_bf16_f32_splitk_pair<T_>;
CORE_BF16_SPLITK_PAIR(2) CORE_BF16_SPLITK_PAIR(3) CORE_BF16_SPLITK_PAIR(4) CORE_BF16_SPLITK_PAIR(5)
CORE_BF16_SPLITK_PAIR(6) CORE_BF16_SPLITK_PAIR(7) CORE_BF16_SPLITK_PAIR(8) CORE_BF16_SPLITK_PAIR(9)
CORE_BF16_SPLITK_PAIR(10) CORE_BF16_SPLITK_PAIR(11) CORE_BF16_SPLITK_PAIR(12) CORE_BF16_SPLITK_PAIR(13)
CORE_BF16_SPLITK_PAIR(14) CORE_BF16_SPLITK_PAIR(15) CORE_BF16_SPLITK_PAIR(16)


typedef decltype(kernel_mul_mm<
        half, half4x4, simdgroup_half8x8,
        half, half2x4, simdgroup_half8x8,
        ds4_core_block_bf16, 1, ds4_core_dequantize_bf16,
        float, float4x4, float, float2x4>) core_mul_mm_bf16_t;

template [[host_name("kernel_core_mul_mm_bf16_f32")]]
kernel core_mul_mm_bf16_t kernel_mul_mm<
        half, half4x4, simdgroup_half8x8,
        half, half2x4, simdgroup_half8x8,
        ds4_core_block_bf16, 1, ds4_core_dequantize_bf16,
        half, half4x4, float, float2x4>;
