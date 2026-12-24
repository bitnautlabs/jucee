struct ds4_metal_args_core_moe_mv {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t weight_type;
    uint32_t row_bytes;
    uint64_t expert_bytes;
    uint32_t has_shared;
    uint32_t shared_type;
    uint32_t shared_row_bytes;
    uint32_t n_total_expert;
    uint32_t list_cap;
    uint32_t expert_first;
    uint32_t shared_rows;
    uint32_t row_groups;
    float    swiglu_clamp;
    uint32_t pad0;
};

static inline float core_moe_mv_swiglu(float g, float u, float limit) {
    if (limit > 1.0e-6f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    return core_moe_silu(g) * u;
}

static inline uint3 core_moe_mv_place(constant ds4_metal_args_core_moe_mv & args, uint3 tgpig) {
    if (args.row_groups == 0u) return tgpig;
    const uint shared_groups = args.has_shared != 0u ? args.row_groups : 0u;
    if (tgpig.y < shared_groups) return uint3(tgpig.y, args.n_slots, tgpig.x);
    const uint y = tgpig.y - shared_groups;
    return uint3(y / args.n_slots, y % args.n_slots, tgpig.x);
}

static inline float core_q4k_acc8(float acc, float4 wa, float4 wb, float4 ya, float4 yb) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    acc = fma(wa.x, ya.x, acc);
    acc = fma(wa.y, ya.y, acc);
    acc = fma(wa.z, ya.z, acc);
    acc = fma(wa.w, ya.w, acc);
    acc = fma(wb.x, yb.x, acc);
    acc = fma(wb.y, yb.y, acc);
    acc = fma(wb.z, yb.z, acc);
    acc = fma(wb.w, yb.w, acc);
    return acc;
}

static inline float core_row_dot_q4k(device const char *row, device const float *x,
                                     uint in_dim, ushort tiisg) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float acc = 0.0f;
    const uint nb = in_dim / 256u;
    const uint group = (uint)tiisg / 4u, l = ((uint)tiisg % 4u) * 8u;
    const uint shift = (group & 1u) * 4u;
    for (uint ib = 0u; ib < nb; ib++) {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)ib * 144u);
        const uint d2 = *(device const uint *)blk;
        const uint3 sc(*(device const uint *)(blk + 4u),
                       *(device const uint *)(blk + 8u),
                       *(device const uint *)(blk + 12u));
        const uint2 q2 = *(device const uint2 *)(blk + 16u + (group >> 1) * 32u + l);
        const float d = (float)as_type<half>((ushort)(d2 & 0xFFFFu));
        const float dmin = (float)as_type<half>((ushort)(d2 >> 16));
#define CORE_ROW_Q4K_SCB(W_, I_) ((((I_) < 4u ? (W_).x : (I_) < 8u ? (W_).y : (W_).z) >> (8u * ((I_) & 3u))) & 0xFFu)
        uint s, mn;
        if (group < 4u) {
            s = CORE_ROW_Q4K_SCB(sc, group) & 63u;
            mn = CORE_ROW_Q4K_SCB(sc, group + 4u) & 63u;
        } else {
            s = (CORE_ROW_Q4K_SCB(sc, group + 4u) & 0xFu) | ((CORE_ROW_Q4K_SCB(sc, group - 4u) & 0xC0u) >> 2);
            mn = (CORE_ROW_Q4K_SCB(sc, group + 4u) >> 4) | ((CORE_ROW_Q4K_SCB(sc, group) & 0xC0u) >> 2);
        }
#undef CORE_ROW_Q4K_SCB
        const float ds = d * (float)s, dm = dmin * (float)mn;
        const uint yo = ib * 256u + group * 32u + l;
        const float4 ya = *(device const float4 *)(x + yo);
        const float4 yb = *(device const float4 *)(x + yo + 4u);
        const uint qx = q2.x >> shift, qy = q2.y >> shift;
        const float4 wa = fma(ds, float4(qx & 0xFu, (qx >> 8u) & 0xFu, (qx >> 16u) & 0xFu, (qx >> 24u) & 0xFu), -dm);
        const float4 wb = fma(ds, float4(qy & 0xFu, (qy >> 8u) & 0xFu, (qy >> 16u) & 0xFu, (qy >> 24u) & 0xFu), -dm);
        acc = core_q4k_acc8(acc, wa, wb, ya, yb);
    }
    return acc;
}

static inline float core_row_dot(device const char *row, device const float *x,
                                  uint weight_type, uint in_dim, ushort tiisg) {
    float acc = 0.0f;
    if (weight_type == 8) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32;
        for (uint ib = (uint)ix; ib < nb; ib += 4) {
            device const char *b = row + (uint64_t)ib * 34;
            device const float *y = x + ib * 32 + (uint)it * 2;
            const float d = (float)(*(device const half *)b);
            device const char *q = b + 2 + it * 2;
            acc += d * (y[0] * (float)q[0] + y[1] * (float)q[1] +
                        y[16] * (float)q[16] + y[17] * (float)q[17]);
        }
    } else if (weight_type == 39) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32;
        for (uint ib = (uint)ix; ib < nb; ib += 4) {
            device const uchar *b = (device const uchar *)(row + (uint64_t)ib * 17);
            device const float *y = x + ib * 32 + (uint)it * 2;
            const float d = ds4_metal_e8m0_to_f32(b[0]);
            const uint q0 = b[1 + it * 2], q1 = b[2 + it * 2];
            acc += d * (y[0] * ds4_metal_mxfp4_values[q0 & 0xfu] +
                        y[1] * ds4_metal_mxfp4_values[q1 & 0xfu] +
                        y[16] * ds4_metal_mxfp4_values[q0 >> 4] +
                        y[17] * ds4_metal_mxfp4_values[q1 >> 4]);
        }
    } else if (weight_type == 2) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32;
        for (uint ib = (uint)ix; ib < nb; ib += 4) {
            device const uchar *b = (device const uchar *)(row + (uint64_t)ib * 18);
            device const float *y = x + ib * 32 + (uint)it * 2;
            const float d = (float)(*(device const half *)b);
            const uint q0 = b[2 + it * 2], q1 = b[3 + it * 2];
            acc += d * (y[0] * ((float)(q0 & 0xfu) - 8.0f) + y[1] * ((float)(q1 & 0xfu) - 8.0f) +
                        y[16] * ((float)(q0 >> 4) - 8.0f) + y[17] * ((float)(q1 >> 4) - 8.0f));
        }
    } else if (weight_type == 12) {
        acc = core_row_dot_q4k(row, x, in_dim, tiisg);
    } else if (weight_type == 10) {
        const uint nb = (in_dim + 255u) / 256u;
        const uint group = tiisg / 2, l = (tiisg % 2) * 8;
        const uint q_base = 32u * (group / 8u) + 16u * (group & 1u), shift = ((group / 2u) & 3u) * 2u;
        for (uint ib = 0; ib < nb; ib++) {
            if (ib * 256u + group * 16u + l >= in_dim) continue;
            device const uchar *blk = (device const uchar *)(row + (uint64_t)ib * 84);
            const float d = (float)(*(device const half *)(blk + 80));
            const float dmin = (float)(*(device const half *)(blk + 82));
            const uint sc = blk[group];
            const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
            device const uchar *qs = blk + 16 + q_base + l;
            device const float *y = x + ib * 256 + group * 16 + l;
            for (uint i = 0; i < 8; i++) acc += (ds * (float)((qs[i] >> shift) & 3u) - dm) * y[i];
        }
    } else if (weight_type == 16) {
        const uint nb32 = in_dim / 32u;
        for (uint ib32 = (uint)tiisg; ib32 < nb32; ib32 += 32u) {
            const uint ibl = ib32 >> 3u, sub_ib = ib32 & 7u;
            device const uchar *blk = (device const uchar *)(row + (uint64_t)ibl * 66u);
            const float d = (float)(*(device const half *)blk);
            const uint2 aux = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(blk + 2u + 8u * sub_ib)));
            const uint aux_g = aux.x;
            const uint aux_s = aux.y;
            const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
            float part = 0.0f;
            device const float4 *yp = (device const float4 *)(x + ib32 * 32u);
#pragma unroll
            for (uint l = 0u; l < 4u; l++) {
                const ulong gv = ds4_metal_iq2xxs_grid[(aux_g >> (8u * l)) & 0xFFu];
                const uint ks = ds4_metal_ksigns_iq2xs[(aux_s >> (7u * l)) & 127u];
                const half4 g0 = half4(as_type<uchar4>((uint)(gv & 0xfffffffful)));
                const half4 g1 = half4(as_type<uchar4>((uint)(gv >> 32)));
                const half4 s0 = half4((ks &   1u) ? -1.0h : 1.0h, (ks &   2u) ? -1.0h : 1.0h,
                                       (ks &   4u) ? -1.0h : 1.0h, (ks &   8u) ? -1.0h : 1.0h);
                const half4 s1 = half4((ks &  16u) ? -1.0h : 1.0h, (ks &  32u) ? -1.0h : 1.0h,
                                       (ks &  64u) ? -1.0h : 1.0h, (ks & 128u) ? -1.0h : 1.0h);
                part += dot(float4(g0 * s0), yp[2u * l]) + dot(float4(g1 * s1), yp[2u * l + 1u]);
            }
            acc += dl * part;
        }
    } else if (weight_type == 30) {
        device const ushort *w = (device const ushort *)row;
        for (uint i = tiisg * 4; i < in_dim; i += 128) {
            acc += as_type<float>((uint)w[i] << 16) * x[i] + as_type<float>((uint)w[i + 1] << 16) * x[i + 1] +
                   as_type<float>((uint)w[i + 2] << 16) * x[i + 2] + as_type<float>((uint)w[i + 3] << 16) * x[i + 3];
        }
    } else if (weight_type == 1) {
        device const half *w = (device const half *)row;
        for (uint i = tiisg * 4; i < in_dim; i += 128) {
            acc += (float)w[i] * x[i] + (float)w[i + 1] * x[i + 1] + (float)w[i + 2] * x[i + 2] + (float)w[i + 3] * x[i + 3];
        }
    } else {
        device const float *w = (device const float *)row;
#ifndef DS4_METAL_DISABLE_F32_ROW_DOT_UNROLL
#pragma unroll 4
#endif
        for (uint i = tiisg * 4; i < in_dim; i += 128) {
            acc += w[i] * x[i] + w[i + 1] * x[i + 1] + w[i + 2] * x[i + 2] + w[i + 3] * x[i + 3];
        }
    }
    return simd_sum(acc);
}

constant uint core_moe_mv_type [[function_constant(901)]];
constant uint core_moe_mv_shared_type [[function_constant(902)]];
constant uint core_moe_mv_dim [[function_constant(903)]];
constant uint core_moe_mv_rows_fc [[function_constant(904)]];

kernel void kernel_core_moe_mv_mid(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : args.in_dim;
    const uint wt = is_function_constant_defined(core_moe_mv_type) ? core_moe_mv_type : args.weight_type;
    const uint st = is_function_constant_defined(core_moe_mv_shared_type) ? core_moe_mv_shared_type : args.shared_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint type = shared ? st : wt;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    device const char *gb = shared ? sh_gate : gate_base;
    device const char *ub = shared ? sh_up : up_base;
    const int32_t expert = shared ? 0 : selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + nr && r < args.out_rows; r++)
                mid[((uint64_t)tok * n_out + slot) * args.out_rows + r] = 0.0f;
        }
        return;
    }
    const bool rows = shared && args.shared_rows != 0u;
    if (rows && tok != 0u) return;
    const uint t_end = rows ? args.n_tokens : tok + 1u;
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        const uint64_t off = ebase + (uint64_t)r * row_bytes;
        for (uint t = tok; t < t_end; t++) {
            device const float *xt = x + (uint64_t)t * args.in_dim;
            const float g = core_row_dot(gb + off, xt, type, dim, tiisg);
            const float u = core_row_dot(ub + off, xt, type, dim, tiisg);
            if (tiisg == 0) {
                mid[((uint64_t)t * n_out + slot) * args.out_rows + r] = core_moe_silu(g) * u;
            }
        }
    }
}

static inline void core_q4k_scales_word(uint3 sc, uint group,
                                        thread uint &s, thread uint &mn) {
#define CORE_Q4K_SCB(W_, I_) ((((I_) < 4u ? (W_).x : (I_) < 8u ? (W_).y : (W_).z) >> (8u * ((I_) & 3u))) & 0xFFu)
    if (group < 4u) {
        s = CORE_Q4K_SCB(sc, group) & 63u;
        mn = CORE_Q4K_SCB(sc, group + 4u) & 63u;
    } else {
        s = (CORE_Q4K_SCB(sc, group + 4u) & 0xFu) | ((CORE_Q4K_SCB(sc, group - 4u) & 0xC0u) >> 2u);
        mn = (CORE_Q4K_SCB(sc, group + 4u) >> 4u) | ((CORE_Q4K_SCB(sc, group) & 0xC0u) >> 2u);
    }
#undef CORE_Q4K_SCB
}

template <uint NR, uint NJ>
static inline void core_moe_mv_mid_q4k_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint row0, uint nb, uint group, uint l, uint shift, ushort tiisg);

template <uint NR>
kernel void kernel_core_moe_mv_mid_q4k(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base,
        device const char *up_base,
        device const int32_t *selected,
        device const float *x,
        device float *mid,
        device const char *sh_gate,
        device const char *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint3 at = core_moe_mv_place(args, tgpig);
    const uint slot = at.y, tok = at.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (at.x * (ntg.x / 32) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const uint64_t mid_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (slot == args.n_slots) {
        if (args.shared_rows != 0u && tok != 0u) return;
        const uint t_end = args.shared_rows != 0u ? args.n_tokens : tok + 1u;
        for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)r * args.shared_row_bytes;
            for (uint t = tok; t < t_end; t++) {
                device const float *xs = x + (uint64_t)t * args.in_dim;
                const float g = core_row_dot(sh_gate + off, xs, args.shared_type, args.in_dim, tiisg);
                const float u = core_row_dot(sh_up + off, xs, args.shared_type, args.in_dim, tiisg);
                if (tiisg == 0) mid[((uint64_t)t * n_out + slot) * args.out_rows + r] = core_moe_silu(g) * u;
            }
        }
        return;
    }

    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) mid[mid_base + r] = 0.0f;
        }
        return;
    }
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256u;
    const uint group = (uint)tiisg / 4u, l = ((uint)tiisg % 4u) * 8u;
    const uint shift = (group & 1u) * 4u;
    uint pairs[1] = { tok * args.n_slots + slot };
    core_moe_mv_mid_q4k_pairs<NR, 1>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg);
}

#define CORE_MOE_MV_MID_Q4K_INSTANCE(NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_mid_q4k<NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const int32_t *, device const float *, \
        device float *, device const char *, device const char *, uint3, ushort3, ushort, ushort);
CORE_MOE_MV_MID_Q4K_INSTANCE(2, "kernel_core_moe_mv_mid_q4k")
CORE_MOE_MV_MID_Q4K_INSTANCE(1, "kernel_core_moe_mv_mid_q4k_nr1")

template <uint NR, uint NJ>
static inline void core_moe_mv_mid_q4k_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint row0, uint nb, uint group, uint l, uint shift, ushort tiisg) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float sg_[NJ][NR], su_[NJ][NR];
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
#pragma unroll
        for (uint r = 0; r < NR; r++) { sg_[j][r] = 0.0f; su_[j][r] = 0.0f; }
    }
    if (NJ <= 4u) {
        device const float *xs[NJ];
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            xs[j] = x + (uint64_t)(pairs[j] / args.n_slots) * args.in_dim;
        }
        for (uint ib = 0u; ib < nb; ib++) {
            const uint yo = ib * 256u + group * 32u + l;
            float4 ya[NJ], yb[NJ];
#pragma unroll
            for (uint j = 0; j < NJ; j++) {
                ya[j] = *(device const float4 *)(xs[j] + yo);
                yb[j] = *(device const float4 *)(xs[j] + yo + 4u);
            }
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 144u;
                device const uchar *bg = (device const uchar *)(gate_base + off);
                device const uchar *bu = (device const uchar *)(up_base + off);
                const uint dg2 = *(device const uint *)bg, du2 = *(device const uint *)bu;
                const uint3 scg(*(device const uint *)(bg + 4u), *(device const uint *)(bg + 8u), *(device const uint *)(bg + 12u));
                const uint3 scu(*(device const uint *)(bu + 4u), *(device const uint *)(bu + 8u), *(device const uint *)(bu + 12u));
                const uint2 qg2 = *(device const uint2 *)(bg + 16u + (group >> 1) * 32u + l);
                const uint2 qu2 = *(device const uint2 *)(bu + 16u + (group >> 1) * 32u + l);
                const float dg = (float)as_type<half>((ushort)(dg2 & 0xFFFFu));
                const float dmg = (float)as_type<half>((ushort)(dg2 >> 16));
                const float du = (float)as_type<half>((ushort)(du2 & 0xFFFFu));
                const float dmu = (float)as_type<half>((ushort)(du2 >> 16));
                uint sg, mg, su, mu;
                core_q4k_scales_word(scg, group, sg, mg);
                core_q4k_scales_word(scu, group, su, mu);
                const float dsg = dg * (float)sg, dmin_g = dmg * (float)mg;
                const float dsu = du * (float)su, dmin_u = dmu * (float)mu;
                const uint gx = qg2.x >> shift, gy = qg2.y >> shift;
                const float4 wga = fma(dsg, float4(gx & 0xFu, (gx >> 8u) & 0xFu, (gx >> 16u) & 0xFu, (gx >> 24u) & 0xFu), -dmin_g);
                const float4 wgb = fma(dsg, float4(gy & 0xFu, (gy >> 8u) & 0xFu, (gy >> 16u) & 0xFu, (gy >> 24u) & 0xFu), -dmin_g);
                const uint ux = qu2.x >> shift, uy = qu2.y >> shift;
                const float4 wua = fma(dsu, float4(ux & 0xFu, (ux >> 8u) & 0xFu, (ux >> 16u) & 0xFu, (ux >> 24u) & 0xFu), -dmin_u);
                const float4 wub = fma(dsu, float4(uy & 0xFu, (uy >> 8u) & 0xFu, (uy >> 16u) & 0xFu, (uy >> 24u) & 0xFu), -dmin_u);
#pragma unroll
                for (uint j = 0; j < NJ; j++) {
                    sg_[j][r] = core_q4k_acc8(sg_[j][r], wga, wgb, ya[j], yb[j]);
                    su_[j][r] = core_q4k_acc8(su_[j][r], wua, wub, ya[j], yb[j]);
                }
            }
        }
    } else {
        uint xoff[NJ];
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            xoff[j] = (pairs[j] / args.n_slots) * args.in_dim;
        }
        for (uint ib = 0u; ib < nb; ib++) {
            const uint yo = ib * 256u + group * 32u + l;
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 144u;
                device const uchar *bg = (device const uchar *)(gate_base + off);
                device const uchar *bu = (device const uchar *)(up_base + off);
                const uint dg2 = *(device const uint *)bg, du2 = *(device const uint *)bu;
                const uint3 scg(*(device const uint *)(bg + 4u), *(device const uint *)(bg + 8u), *(device const uint *)(bg + 12u));
                const uint3 scu(*(device const uint *)(bu + 4u), *(device const uint *)(bu + 8u), *(device const uint *)(bu + 12u));
                const uint2 qg2 = *(device const uint2 *)(bg + 16u + (group >> 1) * 32u + l);
                const uint2 qu2 = *(device const uint2 *)(bu + 16u + (group >> 1) * 32u + l);
                const float dg = (float)as_type<half>((ushort)(dg2 & 0xFFFFu));
                const float dmg = (float)as_type<half>((ushort)(dg2 >> 16));
                const float du = (float)as_type<half>((ushort)(du2 & 0xFFFFu));
                const float dmu = (float)as_type<half>((ushort)(du2 >> 16));
                uint sg, mg, su, mu;
                core_q4k_scales_word(scg, group, sg, mg);
                core_q4k_scales_word(scu, group, su, mu);
                const float dsg = dg * (float)sg, dmin_g = dmg * (float)mg;
                const float dsu = du * (float)su, dmin_u = dmu * (float)mu;
                const uint gx = qg2.x >> shift, gy = qg2.y >> shift;
                const float4 wga = fma(dsg, float4(gx & 0xFu, (gx >> 8u) & 0xFu, (gx >> 16u) & 0xFu, (gx >> 24u) & 0xFu), -dmin_g);
                const float4 wgb = fma(dsg, float4(gy & 0xFu, (gy >> 8u) & 0xFu, (gy >> 16u) & 0xFu, (gy >> 24u) & 0xFu), -dmin_g);
                const uint ux = qu2.x >> shift, uy = qu2.y >> shift;
                const float4 wua = fma(dsu, float4(ux & 0xFu, (ux >> 8u) & 0xFu, (ux >> 16u) & 0xFu, (ux >> 24u) & 0xFu), -dmin_u);
                const float4 wub = fma(dsu, float4(uy & 0xFu, (uy >> 8u) & 0xFu, (uy >> 16u) & 0xFu, (uy >> 24u) & 0xFu), -dmin_u);
#pragma unroll
                for (uint j = 0; j < NJ; j++) {
                    device const float *xj = x + (uint64_t)xoff[j] + yo;
                    const float4 ya = *(device const float4 *)xj;
                    const float4 yb = *(device const float4 *)(xj + 4u);
                    sg_[j][r] = core_q4k_acc8(sg_[j][r], wga, wgb, ya, yb);
                    su_[j][r] = core_q4k_acc8(su_[j][r], wua, wub, ya, yb);
                }
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            const float g = simd_sum(sg_[j][r]);
            const float u = simd_sum(su_[j][r]);
            const uint pair = pairs[j];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            if (tiisg == 0) mid[out_pair * args.out_rows + row0 + r] = core_moe_mv_swiglu(g, u, args.swiglu_clamp);
        }
    }
}

template <uint NR, uint NJ>
static inline void core_moe_mv_mid_q4k_pass(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid, device const int32_t *list,
        uint64_t ebase, uint row0, uint nb, uint group, uint l, uint shift, ushort tiisg) {
    uint pairs[NJ];
#pragma unroll
    for (uint j = 0; j < NJ; j++) pairs[j] = (uint)list[j];
    core_moe_mv_mid_q4k_pairs<NR, NJ>(args, gate_base, up_base, x, mid, pairs,
                                    args.n_slots, ebase, row0, nb, group, l, shift, tiisg);
}

template <uint NR>
kernel void kernel_core_moe_mv_mid_q4k_grouped(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base,
        device const char *up_base,
        device const int32_t *selected,
        device const float *x,
        device float *mid,
        device const int32_t *lists,
        device const int32_t *counts,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint row0 = (tgpig.x * (ntg.x / 32) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint pair = tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) mid[(uint64_t)pair * args.out_rows + r] = 0.0f;
        }
        return;
    }
    device const int32_t *list = lists + (uint64_t)(uint)expert * args.list_cap;
    const uint count = min((uint)counts[expert], args.list_cap);
    if (count == 0 || (uint)list[0] != pair) return;
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256;
    const uint group = tiisg / 4, l = (tiisg % 4) * 8;
    const uint shift = (group & 1u) * 4u;
    for (uint j0 = 0; j0 < count; j0 += 4u) {
        const uint nj = min(4u, count - j0);
        switch (nj) {
        case 1u: core_moe_mv_mid_q4k_pass<NR, 1>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, nb, group, l, shift, tiisg); break;
        case 2u: core_moe_mv_mid_q4k_pass<NR, 2>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, nb, group, l, shift, tiisg); break;
        case 3u: core_moe_mv_mid_q4k_pass<NR, 3>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, nb, group, l, shift, tiisg); break;
        default: core_moe_mv_mid_q4k_pass<NR, 4>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, nb, group, l, shift, tiisg); break;
        }
    }
}

template [[host_name("kernel_core_moe_mv_mid_q4k_grouped")]]
kernel void kernel_core_moe_mv_mid_q4k_grouped<2>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const char *, device const int32_t *, device const float *,
        device float *, device const int32_t *, device const int32_t *, uint3, ushort3, ushort, ushort);

kernel void kernel_core_moe_mv_mid_q4k_direct(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base,
        device const char *up_base,
        device const int32_t *selected,
        device const float *x,
        device float *mid,
        device const char *sh_gate,
        device const char *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + 1u;
    const uint row0 = tgpig.x * (ntg.x / 32u) + (uint)sgitg;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const uint64_t out_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    if (slot == args.n_slots) {
        if (tok != 0) return;
        const uint64_t off = (uint64_t)row0 * args.shared_row_bytes;
        for (uint t = 0; t < args.n_tokens; t++) {
            device const float *xs = x + (uint64_t)t * args.in_dim;
            const float g = core_row_dot(sh_gate + off, xs, args.shared_type, args.in_dim, tiisg);
            const float u = core_row_dot(sh_up + off, xs, args.shared_type, args.in_dim, tiisg);
            if (tiisg == 0) mid[((uint64_t)t * n_out + slot) * args.out_rows + row0] = core_moe_silu(g) * u;
        }
        return;
    }

    const uint pair = tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) mid[out_base + row0] = 0.0f;
        return;
    }
    for (uint p = 0; p < pair; p++) if (selected[p] == expert) return;
    uint pairs[4];
    uint count = 0;
    const uint n_pairs = args.n_tokens * args.n_slots;
    for (uint p = pair; p < n_pairs; p++) {
        if (selected[p] == expert && count < 4u) pairs[count++] = p;
    }
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256u;
    const uint group = tiisg / 4u, l = (tiisg % 4u) * 8u;
    const uint shift = (group & 1u) * 4u;
    switch (count) {
    case 1u: core_moe_mv_mid_q4k_pairs<1, 1>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
    case 2u: core_moe_mv_mid_q4k_pairs<1, 2>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
    case 3u: core_moe_mv_mid_q4k_pairs<1, 3>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
    default: core_moe_mv_mid_q4k_pairs<1, 4>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
    }
}

template <uint NR, uint NJ>
static inline void core_moe_mv_mid_q4k_direct_pass(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint row0, ushort tiisg) {
    const uint group = tiisg / 4u, l = (tiisg % 4u) * 8u;
    core_moe_mv_mid_q4k_pairs<NR, NJ>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0,
                                      args.in_dim / 256u, group, l, (group & 1u) * 4u, tiisg);
}

template <uint NR>
kernel void kernel_core_moe_mv_mid_q4k_direct_rows(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base,
        device const char *up_base,
        device const int32_t *selected,
        device const float *x,
        device float *mid,
        device const char *sh_gate,
        device const char *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    if (slot == args.n_slots) {
        if (tok != 0) return;
        for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)r * args.shared_row_bytes;
            for (uint t = 0; t < args.n_tokens; t++) {
                device const float *xs = x + (uint64_t)t * args.in_dim;
                const float g = core_row_dot(sh_gate + off, xs, args.shared_type, args.in_dim, tiisg);
                const float u = core_row_dot(sh_up + off, xs, args.shared_type, args.in_dim, tiisg);
                if (tiisg == 0) mid[((uint64_t)t * n_out + slot) * args.out_rows + r] = core_moe_silu(g) * u;
            }
        }
        return;
    }
    const uint pair = tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) {
            const uint64_t out_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
            for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) mid[out_base + r] = 0.0f;
        }
        return;
    }
    const uint n_pairs = args.n_tokens * args.n_slots;
    uint hits[4];
    for (uint k = 0; k < 4u; k++) {
        const uint p = 32u * k + (uint)tiisg;
        hits[k] = (uint)(ulong)simd_ballot(p < n_pairs && selected[p] == expert);
    }
    const uint first_word = hits[0] ? 0u : hits[1] ? 1u : hits[2] ? 2u : 3u;
    if (32u * first_word + ctz(hits[first_word]) != pair) return;
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    uint pairs[4];
    uint held = 0;
    for (uint k = 0; k < 4u; k++) {
        for (uint m = hits[k]; m != 0u; m &= m - 1u) {
            pairs[held++] = 32u * k + ctz(m);
            if (held == 4u) {
                core_moe_mv_mid_q4k_direct_pass<NR, 4>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, tiisg);
                held = 0;
            }
        }
    }
    switch (held) {
    case 1u: core_moe_mv_mid_q4k_direct_pass<NR, 1>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, tiisg); break;
    case 2u: core_moe_mv_mid_q4k_direct_pass<NR, 2>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, tiisg); break;
    case 3u: core_moe_mv_mid_q4k_direct_pass<NR, 3>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, tiisg); break;
    default: break;
    }
}

#define CORE_MOE_MV_MID_Q4K_DIRECT_ROWS_INSTANCE(NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_mid_q4k_direct_rows<NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const int32_t *, device const float *, \
        device float *, device const char *, device const char *, uint3, ushort3, ushort, ushort);
CORE_MOE_MV_MID_Q4K_DIRECT_ROWS_INSTANCE(1, "kernel_core_moe_mv_mid_q4k_direct_rows")
CORE_MOE_MV_MID_Q4K_DIRECT_ROWS_INSTANCE(2, "kernel_core_moe_mv_mid_q4k_direct_rows_nr2")

static inline float4 core_mxfp4_lut4(uchar4 q) {
    return float4(ds4_metal_mxfp4_values[q.x], ds4_metal_mxfp4_values[q.y],
                  ds4_metal_mxfp4_values[q.z], ds4_metal_mxfp4_values[q.w]);
}

kernel void kernel_core_moe_mv_down(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : args.in_dim;
    const uint wt = is_function_constant_defined(core_moe_mv_type) ? core_moe_mv_type : args.weight_type;
    const uint st = is_function_constant_defined(core_moe_mv_shared_type) ? core_moe_mv_shared_type : args.shared_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint type = shared ? st : wt;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    device const char *db = shared ? sh_down : down_base;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    const int32_t expert = shared ? 0 : selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) part[pair * args.out_rows + r] = 0.0f;
        }
        return;
    }
    const bool rows = shared && args.shared_rows != 0u;
    if (rows && tok != 0u) return;
    const uint t_end = rows ? args.n_tokens : tok + 1u;
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    if (!shared && type == 39u && nr <= 4u) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        const uint ix = (uint)tiisg >> 2u, it = (uint)tiisg & 3u, nb = dim / 32u;
        const uint nrows = min(nr, args.out_rows - row0);
        device const float *m = mid + pair * args.in_dim;
        device const uchar *rbase = (device const uchar *)(db + ebase + (uint64_t)row0 * row_bytes);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint ib = ix;
        for (; ib + 24u < nb; ib += 32u) {
            device const float *yp = m + ib * 32u + it * 4u;
            const float4 y0a = *(device const float4 *)(yp),        y0b = *(device const float4 *)(yp + 16u);
            const float4 y1a = *(device const float4 *)(yp + 256u), y1b = *(device const float4 *)(yp + 272u);
            const float4 y2a = *(device const float4 *)(yp + 512u), y2b = *(device const float4 *)(yp + 528u);
            const float4 y3a = *(device const float4 *)(yp + 768u), y3b = *(device const float4 *)(yp + 784u);
            device const uchar *b0 = rbase + (uint64_t)ib * 17u;
            for (uint r = 0u; r < nrows; r++, b0 += row_bytes) {
                device const uchar *b1 = b0 + 8u * 17u, *b2 = b0 + 16u * 17u, *b3 = b0 + 24u * 17u;
                const uchar e0 = b0[0], e1 = b1[0], e2 = b2[0], e3 = b3[0];
                const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
                const uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1 + 1u + it * 4u));
                const uchar4 q2 = uchar4(*(device const packed_uchar4 *)(b2 + 1u + it * 4u));
                const uchar4 q3 = uchar4(*(device const packed_uchar4 *)(b3 + 1u + it * 4u));
                acc[r] = fma(ds4_metal_e8m0_to_f32(e0), dot(y0a, core_mxfp4_lut4(q0 & 15u)) + dot(y0b, core_mxfp4_lut4(q0 >> 4u)), acc[r]);
                acc[r] = fma(ds4_metal_e8m0_to_f32(e1), dot(y1a, core_mxfp4_lut4(q1 & 15u)) + dot(y1b, core_mxfp4_lut4(q1 >> 4u)), acc[r]);
                acc[r] = fma(ds4_metal_e8m0_to_f32(e2), dot(y2a, core_mxfp4_lut4(q2 & 15u)) + dot(y2b, core_mxfp4_lut4(q2 >> 4u)), acc[r]);
                acc[r] = fma(ds4_metal_e8m0_to_f32(e3), dot(y3a, core_mxfp4_lut4(q3 & 15u)) + dot(y3b, core_mxfp4_lut4(q3 >> 4u)), acc[r]);
            }
        }
        for (; ib < nb; ib += 8u) {
            device const float *yp = m + ib * 32u + it * 4u;
            const float4 ya = *(device const float4 *)(yp);
            const float4 yb = *(device const float4 *)(yp + 16u);
            device const uchar *b = rbase + (uint64_t)ib * 17u;
            for (uint r = 0u; r < nrows; r++, b += row_bytes) {
                const float d = ds4_metal_e8m0_to_f32(b[0]);
                const uchar4 q = uchar4(*(device const packed_uchar4 *)(b + 1u + it * 4u));
                const float4 wa = core_mxfp4_lut4(q & 15u);
                const float4 wb = core_mxfp4_lut4(q >> 4u);
                acc[r] = fma(d, dot(ya, wa) + dot(yb, wb), acc[r]);
            }
        }
        for (uint r = 0u; r < nrows; r++) {
            const float v = simd_sum(acc[r]);
            if (tiisg == 0) part[pair * args.out_rows + row0 + r] = v;
        }
        return;
    }
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        for (uint t = tok; t < t_end; t++) {
            const uint64_t p = (uint64_t)t * n_out + slot;
            const float v = core_row_dot(db + ebase + (uint64_t)r * row_bytes, mid + p * args.in_dim, type, dim, tiisg);
            if (tiisg == 0) part[p * args.out_rows + r] = v;
        }
    }
}

static inline void core_iq2xxs_tables(threadgroup ulong *grid, threadgroup uchar *ksigns, ushort tid, ushort nthreads) {
    for (uint i = tid; i < 256u; i += nthreads) grid[i] = ds4_metal_iq2xxs_grid[i];
    for (uint i = tid; i < 128u; i += nthreads) ksigns[i] = ds4_metal_ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float core_iq2xxs_block_dot(threadgroup const ulong *grid, threadgroup const uchar *ksigns,
                                          device const uchar *blk, uint ib32, uint j, device const float *y) {
    const float d = (float)(*(device const half *)blk);
    device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
    const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
    const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
    const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
    threadgroup const uchar *g = (threadgroup const uchar *)(grid + ((aux_g >> (8 * j)) & 0xFFu));
    const uint signs = ksigns[(aux_s >> (7 * j)) & 127u];
    float part = 0.0f;
    for (uint i = 0; i < 8; i++) part += (float)g[i] * ((signs >> i) & 1u ? -y[i] : y[i]);
    return dl * part;
}

static inline void core_iq2xxs_vec4_tables(threadgroup half4 *sgrid4, threadgroup half4 *ssign4,
                                           ushort tid, ushort nthreads) {
    for (uint e = tid; e < 256u; e += nthreads) {
        const ulong gv = ds4_metal_iq2xxs_grid[e];
        sgrid4[2u * e + 0u] = half4(as_type<uchar4>((uint)(gv & 0xfffffffful)));
        sgrid4[2u * e + 1u] = half4(as_type<uchar4>((uint)(gv >> 32)));
    }
    for (uint s = tid; s < 128u; s += nthreads) {
        const uint ks = ds4_metal_ksigns_iq2xs[s];
        ssign4[2u * s + 0u] = half4((ks &   1u) ? -1.0h : 1.0h, (ks &   2u) ? -1.0h : 1.0h,
                                    (ks &   4u) ? -1.0h : 1.0h, (ks &   8u) ? -1.0h : 1.0h);
        ssign4[2u * s + 1u] = half4((ks &  16u) ? -1.0h : 1.0h, (ks &  32u) ? -1.0h : 1.0h,
                                    (ks &  64u) ? -1.0h : 1.0h, (ks & 128u) ? -1.0h : 1.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float core_iq2xxs_vec4_dot32(threadgroup const half4 *sgrid4, threadgroup const half4 *ssign4,
                                           device const uchar *blk, uint sub_ib,
                                           thread const float4 y[8]) {
    const float d = (float)(*(device const half *)blk);
    const uint2 aux = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(blk + 2u + 8u * sub_ib)));
    const uint aux_g = aux.x;
    const uint aux_s = aux.y;
    const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
    float part = 0.0f;
#pragma unroll
    for (uint l = 0; l < 4u; l++) {
        const uint gi = ((aux_g >> (8u * l)) & 0xFFu) * 2u;
        const uint si = ((aux_s >> (7u * l)) & 127u) * 2u;
        const half4 w0 = sgrid4[gi] * ssign4[si];
        const half4 w1 = sgrid4[gi + 1u] * ssign4[si + 1u];
        part += dot(float4(w0), y[2u * l]) + dot(float4(w1), y[2u * l + 1u]);
    }
    return dl * part;
}

static inline void core_iq2xxs_vec4_dot8_loaded(threadgroup const half4 *sgrid4, threadgroup const half4 *ssign4,
                                                float d, uint2 aux, uint j_lane,
                                                float4 ya, float4 yb, thread float &acc) {
    const uint aux_g = aux.x;
    const uint aux_s = aux.y;
    const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
    const uint gi = ((aux_g >> (8u * j_lane)) & 0xFFu) * 2u;
    const uint si = ((aux_s >> (7u * j_lane)) & 127u) * 2u;
    const float4 w0 = float4(sgrid4[gi] * ssign4[si]);
    const float4 w1 = float4(sgrid4[gi + 1u] * ssign4[si + 1u]);
    acc = fma(dl, dot(w0, ya) + dot(w1, yb), acc);
}

static inline void core_iq2xxs_vec4_dot8_acc(threadgroup const half4 *sgrid4, threadgroup const half4 *ssign4,
                                             device const uchar *blk, uint ib32, uint j_lane,
                                             float4 ya, float4 yb, thread float &acc) {
    const float d = (float)(*(device const half *)blk);
    const uint2 aux = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(blk + 2u + 8u * ib32)));
    core_iq2xxs_vec4_dot8_loaded(sgrid4, ssign4, d, aux, j_lane, ya, yb, acc);
}

template <uint NR>
kernel void kernel_core_moe_mv_mid_iq2xxs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 sgrid4[512];
    threadgroup half4 ssign4[256];
    core_iq2xxs_vec4_tables(sgrid4, ssign4, tiitg, ntg.x);
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (r0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint64_t at = ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (slot == args.n_slots) {
        for (uint r = r0; r < r0 + NR && r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)r * args.shared_row_bytes;
            const float g = core_row_dot(sh_gate + off, xt, args.shared_type, args.in_dim, tiisg);
            const float u = core_row_dot(sh_up + off, xt, args.shared_type, args.in_dim, tiisg);
            if (tiisg == 0) mid[at + r] = core_moe_silu(g) * u;
        }
        return;
    }
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0) {
        if (tiisg == 0) for (uint r = r0; r < r0 + NR && r < args.out_rows; r++) mid[at + r] = 0.0f;
        return;
    }
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint nb32 = args.in_dim / 32u;
    float accg[NR], accu[NR];
#pragma unroll
    for (uint k = 0; k < NR; k++) { accg[k] = 0.0f; accu[k] = 0.0f; }
    for (uint ib32 = (uint)tiisg; ib32 < nb32; ib32 += 32u) {
        const uint ibl = ib32 >> 3u, sub_ib = ib32 & 7u;
        device const float4 *yp = (device const float4 *)(xt + ib32 * 32u);
        float4 y[8];
#pragma unroll
        for (uint i = 0; i < 8u; i++) y[i] = yp[i];
#pragma unroll
        for (uint k = 0; k < NR; k++) {
            if (r0 + k >= args.out_rows) break;
            const uint64_t off = ebase + (uint64_t)(r0 + k) * args.row_bytes + (uint64_t)ibl * 66u;
            accg[k] += core_iq2xxs_vec4_dot32(sgrid4, ssign4, (device const uchar *)(gate_base + off), sub_ib, y);
            accu[k] += core_iq2xxs_vec4_dot32(sgrid4, ssign4, (device const uchar *)(up_base + off), sub_ib, y);
        }
    }
    for (uint k = 0; k < NR && r0 + k < args.out_rows; k++) {
        const float g = simd_sum(accg[k]);
        const float u = simd_sum(accu[k]);
        if (tiisg == 0) mid[at + r0 + k] = core_moe_mv_swiglu(g, u, args.swiglu_clamp);
    }
}

#define CORE_MOE_MV_MID_IQ2XXS_INSTANCE(NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_mid_iq2xxs<NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const int32_t *, device const float *, \
        device float *, device const char *, device const char *, uint3, ushort3, ushort, ushort, ushort);
CORE_MOE_MV_MID_IQ2XXS_INSTANCE(1, "kernel_core_moe_mv_mid_iq2xxs")
CORE_MOE_MV_MID_IQ2XXS_INSTANCE(2, "kernel_core_moe_mv_mid_iq2xxs_nr2")
CORE_MOE_MV_MID_IQ2XXS_INSTANCE(4, "kernel_core_moe_mv_mid_iq2xxs_nr4")

template <uint NR>
kernel void kernel_core_moe_mv_down_iq2xxs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 sgrid4[512];
    threadgroup half4 ssign4[256];
    core_iq2xxs_vec4_tables(sgrid4, ssign4, tiitg, ntg.x);
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (r0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    if (slot == args.n_slots) {
        for (uint r = r0; r < r0 + NR && r < args.out_rows; r++) {
            const float v = core_row_dot(sh_down + (uint64_t)r * args.shared_row_bytes, m, args.shared_type, args.in_dim, tiisg);
            if (tiisg == 0) part[pair * args.out_rows + r] = v;
        }
        return;
    }
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0) {
        if (tiisg == 0) for (uint r = r0; r < r0 + NR && r < args.out_rows; r++) part[pair * args.out_rows + r] = 0.0f;
        return;
    }
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint nb32 = args.in_dim / 32u;
    float acc[NR];
#pragma unroll
    for (uint k = 0; k < NR; k++) acc[k] = 0.0f;
    for (uint ib32 = (uint)tiisg; ib32 < nb32; ib32 += 32u) {
        const uint ibl = ib32 >> 3u, sub_ib = ib32 & 7u;
        device const float4 *yp = (device const float4 *)(m + ib32 * 32u);
        float4 y[8];
#pragma unroll
        for (uint i = 0; i < 8u; i++) y[i] = yp[i];
#pragma unroll
        for (uint k = 0; k < NR; k++) {
            if (r0 + k >= args.out_rows) break;
            const uint64_t off = ebase + (uint64_t)(r0 + k) * args.row_bytes + (uint64_t)ibl * 66u;
            acc[k] += core_iq2xxs_vec4_dot32(sgrid4, ssign4, (device const uchar *)(down_base + off), sub_ib, y);
        }
    }
    for (uint k = 0; k < NR && r0 + k < args.out_rows; k++) {
        const float v = simd_sum(acc[k]);
        if (tiisg == 0) part[pair * args.out_rows + r0 + k] = v;
    }
}

#define CORE_MOE_MV_DOWN_IQ2XXS_INSTANCE(NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_down_iq2xxs<NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const int32_t *, device const float *, device float *, device const char *, \
        uint3, ushort3, ushort, ushort, ushort);
CORE_MOE_MV_DOWN_IQ2XXS_INSTANCE(1, "kernel_core_moe_mv_down_iq2xxs")
CORE_MOE_MV_DOWN_IQ2XXS_INSTANCE(2, "kernel_core_moe_mv_down_iq2xxs_nr2")
CORE_MOE_MV_DOWN_IQ2XXS_INSTANCE(4, "kernel_core_moe_mv_down_iq2xxs_nr4")

template <uint W>
static inline float core_iq2xxs_block_words_probe(device const uchar *blk, uint lane) {
    typedef vec<uint, W> word;
    const uint off = (uint)(reinterpret_cast<ulong>(blk) & (ulong)(4u * W - 1u));
    uint bits = 0u;
    if (lane < (off + 66u + 4u * W - 1u) / (4u * W)) {
        const word v = ((device const word *)(blk - off))[lane];
        for (uint i = 0; i < W; i++) bits ^= v[i];
    }
    return (float)(bits & 1u);
}

template <uint MODE>
static inline float core_iq2xxs_block_probe(threadgroup const ulong *grid, threadgroup const uchar *ksigns,
                                            device const uchar *blk, uint ib32, uint j, device const float *y) {
    if (MODE == 4u || MODE == 5u) return core_iq2xxs_block_words_probe<MODE == 4u ? 2u : 4u>(blk, 4u * ib32 + j);
    device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
    const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
    const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
    uint bits = (uint)(*(device const ushort *)blk) ^ aux_g ^ aux_s;
    float part = 0.0f;
    if (MODE == 1u || MODE == 2u) for (uint i = 0; i < 8; i++) part += y[i];
    if (MODE == 2u) {
        threadgroup const uchar *g = (threadgroup const uchar *)(grid + ((aux_g >> (8 * j)) & 0xFFu));
        bits ^= ksigns[(aux_s >> (7 * j)) & 127u];
        for (uint i = 0; i < 8; i++) bits += g[i];
    }
    return part + (float)(bits & 1u);
}

template <uint MODE, uint NR>
kernel void kernel_core_moe_mv_mid_iq2xxs_probe(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup ulong grid[256];
    threadgroup uchar ksigns[128];
    if (MODE != 3u) core_iq2xxs_tables(grid, ksigns, tiitg, ntg.x);
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (r0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint64_t at = ((uint64_t)tok * (args.n_slots + args.has_shared) + slot) * args.out_rows;
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256, ib32 = tiisg / 4, j = tiisg % 4;
    float acc[NR];
    for (uint k = 0; k < NR; k++) acc[k] = 0.0f;
    for (uint ib = 0; ib < nb; ib++) {
        device const float *y = xt + ib * 256 + ib32 * 32 + j * 8;
        for (uint k = 0; k < NR && r0 + k < args.out_rows; k++) {
            const uint64_t off = ebase + (uint64_t)(r0 + k) * args.row_bytes + (uint64_t)ib * 66;
            acc[k] += core_iq2xxs_block_probe<MODE>(grid, ksigns, (device const uchar *)(gate_base + off), ib32, j, y);
            acc[k] += core_iq2xxs_block_probe<MODE>(grid, ksigns, (device const uchar *)(up_base + off), ib32, j, y);
        }
    }
    for (uint k = 0; k < NR && r0 + k < args.out_rows; k++) {
        const float v = simd_sum(acc[k]);
        if (tiisg == 0) mid[at + r0 + k] = v;
    }
}

template <uint MODE, uint NR>
kernel void kernel_core_moe_mv_down_iq2xxs_probe(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup ulong grid[256];
    threadgroup uchar ksigns[128];
    if (MODE != 3u) core_iq2xxs_tables(grid, ksigns, tiitg, ntg.x);
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (r0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * (args.n_slots + args.has_shared) + slot;
    device const float *m = mid + pair * args.in_dim;
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256, ib32 = tiisg / 4, j = tiisg % 4;
    float acc[NR];
    for (uint k = 0; k < NR; k++) acc[k] = 0.0f;
    for (uint ib = 0; ib < nb; ib++) {
        device const float *y = m + ib * 256 + ib32 * 32 + j * 8;
        for (uint k = 0; k < NR && r0 + k < args.out_rows; k++)
            acc[k] += core_iq2xxs_block_probe<MODE>(grid, ksigns,
                (device const uchar *)(down_base + ebase + (uint64_t)(r0 + k) * args.row_bytes + (uint64_t)ib * 66), ib32, j, y);
    }
    for (uint k = 0; k < NR && r0 + k < args.out_rows; k++) {
        const float v = simd_sum(acc[k]);
        if (tiisg == 0) part[pair * args.out_rows + r0 + k] = v;
    }
}

#define CORE_MOE_MV_IQ2XXS_PROBE(MODE_, NR_) \
template [[host_name("kernel_core_moe_mv_mid_iq2xxs_probe" #MODE_ "_nr" #NR_)]] \
kernel void kernel_core_moe_mv_mid_iq2xxs_probe<MODE_, NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const int32_t *, device const float *, \
        device float *, device const char *, device const char *, uint3, ushort3, ushort, ushort, ushort); \
template [[host_name("kernel_core_moe_mv_down_iq2xxs_probe" #MODE_ "_nr" #NR_)]] \
kernel void kernel_core_moe_mv_down_iq2xxs_probe<MODE_, NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const int32_t *, device const float *, device float *, device const char *, \
        uint3, ushort3, ushort, ushort, ushort);
CORE_MOE_MV_IQ2XXS_PROBE(0, 1) CORE_MOE_MV_IQ2XXS_PROBE(1, 1) CORE_MOE_MV_IQ2XXS_PROBE(2, 1)
CORE_MOE_MV_IQ2XXS_PROBE(0, 2) CORE_MOE_MV_IQ2XXS_PROBE(1, 2) CORE_MOE_MV_IQ2XXS_PROBE(2, 2)
CORE_MOE_MV_IQ2XXS_PROBE(0, 4) CORE_MOE_MV_IQ2XXS_PROBE(1, 4) CORE_MOE_MV_IQ2XXS_PROBE(2, 4)
CORE_MOE_MV_IQ2XXS_PROBE(3, 1) CORE_MOE_MV_IQ2XXS_PROBE(3, 2)
CORE_MOE_MV_IQ2XXS_PROBE(4, 1) CORE_MOE_MV_IQ2XXS_PROBE(4, 2) CORE_MOE_MV_IQ2XXS_PROBE(5, 1) CORE_MOE_MV_IQ2XXS_PROBE(5, 2)

template <typename G, typename S>
static inline float core_iq2xxs_arm_dot(G grid, S ksigns, ushort dbits, uint aux_g, uint aux_s, uint j,
                                        device const float *y) {
    const float d = (float)as_type<half>(dbits);
    const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
    const auto g = (decltype(&ksigns[0]))(grid + ((aux_g >> (8 * j)) & 0xFFu));
    const uint signs = ksigns[(aux_s >> (7 * j)) & 127u];
    float part = 0.0f;
    for (uint i = 0; i < 8; i++) part += (float)g[i] * ((signs >> i) & 1u ? -y[i] : y[i]);
    return dl * part;
}

template <uint W>
static inline void core_iq2xxs_arm_words(device const uchar *blk, uint ib32, ushort tiisg,
                                         thread ushort &dbits, thread uint &aux_g, thread uint &aux_s) {
    typedef vec<uint, W> word;
    const uint off = (uint)(reinterpret_cast<ulong>(blk) & (ulong)(4u * W - 1u));
    device const word *base = (device const word *)(blk - off);
    const uint n_words = (off + 66u + 4u * W - 1u) / (4u * W);
    const word mine = (uint)tiisg < n_words ? base[tiisg] : word(0u);
    const uint s = off + 2u + 8u * ib32, a = s / 4u, sh = (s % 4u) * 8u;
    const uint u0 = simd_shuffle(mine, (ushort)(a / W))[a % W];
    const uint u1 = simd_shuffle(mine, (ushort)((a + 1u) / W))[(a + 1u) % W];
    const uint u2 = simd_shuffle(mine, (ushort)((a + 2u) / W))[(a + 2u) % W];
    aux_g = sh ? (u0 >> sh) | (u1 << (32u - sh)) : u0;
    aux_s = sh ? (u1 >> sh) | (u2 << (32u - sh)) : u1;
    const uint dw = simd_shuffle(mine, (ushort)(off / 4u / W))[(off / 4u) % W];
    dbits = (ushort)(dw >> ((off % 4u) * 8u));
}

template <uint ARM>
static inline float core_iq2xxs_arm_block(threadgroup const ulong *grid, threadgroup const uchar *ksigns,
                                          device const uchar *blk, uint ib32, uint j, ushort tiisg,
                                          device const float *y) {
    ushort dbits;
    uint aux_g, aux_s;
    if (ARM == 1u || ARM == 2u) {
        core_iq2xxs_arm_words<ARM == 1u ? 2u : 4u>(blk, ib32, tiisg, dbits, aux_g, aux_s);
    } else {
        dbits = *(device const ushort *)blk;
        device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
        aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
        aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
    }
    if (ARM == 0u)
        return core_iq2xxs_arm_dot(ds4_metal_iq2xxs_grid, ds4_metal_ksigns_iq2xs, dbits, aux_g, aux_s, j, y);
    return core_iq2xxs_arm_dot(grid, ksigns, dbits, aux_g, aux_s, j, y);
}

template <uint ARM, uint NR>
static inline bool core_iq2xxs_arm_place(uint3 tgpig, ushort3 ntg, ushort sgitg, uint out_rows,
                                         thread uint &r0, thread uint &slot) {
    const uint rows_tg = ntg.x / 32u * NR, xg = (out_rows + rows_tg - 1u) / rows_tg;
    const uint x = ARM == 3u ? tgpig.x % xg : tgpig.x;
    slot = ARM == 3u ? tgpig.x / xg : tgpig.y;
    r0 = (x * (ntg.x / 32u) + (uint)sgitg) * NR;
    return r0 < out_rows;
}

template <uint ARM, uint NR>
kernel void kernel_core_moe_mv_mid_iq2xxs_arm(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup ulong grid[256];
    threadgroup uchar ksigns[128];
    if (ARM != 0u) core_iq2xxs_tables(grid, ksigns, tiitg, ntg.x);
    uint r0, slot;
    const uint tok = tgpig.z;
    if (!core_iq2xxs_arm_place<ARM, NR>(tgpig, ntg, sgitg, args.out_rows, r0, slot) ||
        slot >= args.n_slots || tok >= args.n_tokens) return;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint64_t at = ((uint64_t)tok * (args.n_slots + args.has_shared) + slot) * args.out_rows;
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256, ib32 = tiisg / 4, j = tiisg % 4;
    float accg[NR], accu[NR];
    for (uint k = 0; k < NR; k++) { accg[k] = 0.0f; accu[k] = 0.0f; }
    for (uint ib = 0; ib < nb; ib++) {
        device const float *y = xt + ib * 256 + ib32 * 32 + j * 8;
        for (uint k = 0; k < NR && r0 + k < args.out_rows; k++) {
            const uint64_t off = ebase + (uint64_t)(r0 + k) * args.row_bytes + (uint64_t)ib * 66;
            accg[k] += core_iq2xxs_arm_block<ARM>(grid, ksigns, (device const uchar *)(gate_base + off), ib32, j, tiisg, y);
            accu[k] += core_iq2xxs_arm_block<ARM>(grid, ksigns, (device const uchar *)(up_base + off), ib32, j, tiisg, y);
        }
    }
    for (uint k = 0; k < NR && r0 + k < args.out_rows; k++) {
        const float g = simd_sum(accg[k]);
        const float u = simd_sum(accu[k]);
        if (tiisg == 0) mid[at + r0 + k] = core_moe_silu(g) * u;
    }
    (void)sh_gate; (void)sh_up;
}

template <uint ARM, uint NR>
kernel void kernel_core_moe_mv_down_iq2xxs_arm(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup ulong grid[256];
    threadgroup uchar ksigns[128];
    if (ARM != 0u) core_iq2xxs_tables(grid, ksigns, tiitg, ntg.x);
    uint r0, slot;
    const uint tok = tgpig.z;
    if (!core_iq2xxs_arm_place<ARM, NR>(tgpig, ntg, sgitg, args.out_rows, r0, slot) ||
        slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * (args.n_slots + args.has_shared) + slot;
    device const float *m = mid + pair * args.in_dim;
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256, ib32 = tiisg / 4, j = tiisg % 4;
    float acc[NR];
    for (uint k = 0; k < NR; k++) acc[k] = 0.0f;
    for (uint ib = 0; ib < nb; ib++) {
        device const float *y = m + ib * 256 + ib32 * 32 + j * 8;
        for (uint k = 0; k < NR && r0 + k < args.out_rows; k++)
            acc[k] += core_iq2xxs_arm_block<ARM>(grid, ksigns,
                (device const uchar *)(down_base + ebase + (uint64_t)(r0 + k) * args.row_bytes + (uint64_t)ib * 66),
                ib32, j, tiisg, y);
    }
    for (uint k = 0; k < NR && r0 + k < args.out_rows; k++) {
        const float v = simd_sum(acc[k]);
        if (tiisg == 0) part[pair * args.out_rows + r0 + k] = v;
    }
    (void)sh_down;
}

#define CORE_MOE_MV_IQ2XXS_ARM(ARM_, NR_) \
template [[host_name("kernel_core_moe_mv_mid_iq2xxs_arm" #ARM_ "_nr" #NR_)]] \
kernel void kernel_core_moe_mv_mid_iq2xxs_arm<ARM_, NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const int32_t *, device const float *, \
        device float *, device const char *, device const char *, uint3, ushort3, ushort, ushort, ushort); \
template [[host_name("kernel_core_moe_mv_down_iq2xxs_arm" #ARM_ "_nr" #NR_)]] \
kernel void kernel_core_moe_mv_down_iq2xxs_arm<ARM_, NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const int32_t *, device const float *, device float *, device const char *, \
        uint3, ushort3, ushort, ushort, ushort);
CORE_MOE_MV_IQ2XXS_ARM(0, 1) CORE_MOE_MV_IQ2XXS_ARM(1, 1) CORE_MOE_MV_IQ2XXS_ARM(2, 1) CORE_MOE_MV_IQ2XXS_ARM(3, 1)
CORE_MOE_MV_IQ2XXS_ARM(0, 2) CORE_MOE_MV_IQ2XXS_ARM(1, 2) CORE_MOE_MV_IQ2XXS_ARM(2, 2) CORE_MOE_MV_IQ2XXS_ARM(3, 2)

kernel void kernel_core_moe_mv_mid_addr(
        constant ds4_metal_args_core_moe_mv & args,
        device const ulong   *gate_addr,
        device const ulong   *up_addr,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : args.in_dim;
    const uint type = is_function_constant_defined(core_moe_mv_type) ? core_moe_mv_type : args.weight_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) mid[pair * args.out_rows + r] = 0.0f;
        }
        return;
    }
    const ulong ga = gate_addr[expert], ua = up_addr[expert];
    if (ga == 0 || ua == 0) return;
    device const char *gb = (device const char *)ga;
    device const char *ub = (device const char *)ua;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        const uint64_t off = (uint64_t)r * args.row_bytes;
        const float g = core_row_dot(gb + off, xt, type, dim, tiisg);
        const float u = core_row_dot(ub + off, xt, type, dim, tiisg);
        if (tiisg == 0) mid[pair * args.out_rows + r] = core_moe_silu(g) * u;
    }
}

kernel void kernel_core_moe_mv_mid_relu2_addr(
        constant ds4_metal_args_core_moe_mv & args,
        device const ulong   *up_addr,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : args.in_dim;
    const uint type = is_function_constant_defined(core_moe_mv_type) ? core_moe_mv_type : args.weight_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) mid[pair * args.out_rows + r] = 0.0f;
        }
        return;
    }
    const ulong ua = up_addr[expert];
    if (ua == 0) return;
    device const char *ub = (device const char *)ua;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const float limit = args.swiglu_clamp;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        const float u = core_row_dot(ub + (uint64_t)r * args.row_bytes, xt, type, dim, tiisg);
        if (tiisg == 0 && limit > 1.0e-6f) {
            const float t = limit * tanh(u / limit);
            const float relu = t > 0.0f ? t : 0.0f;
            mid[pair * args.out_rows + r] = relu * relu;
        }
    }
}

#define CORE_MOE_MV_MXFP4_PF_ACC_TO(ACC_, E_, Q0_, Q1_, Y0_, Y1_, Y16_, Y17_) do { \
    const float d_ = ds4_metal_e8m0_to_f32(E_); \
    const float t0_ = ds4_metal_mxfp4_values[(Q0_) & 0xfu], t1_ = ds4_metal_mxfp4_values[(Q1_) & 0xfu]; \
    const float t2_ = ds4_metal_mxfp4_values[(Q0_) >> 4], t3_ = ds4_metal_mxfp4_values[(Q1_) >> 4]; \
    float s_ = t0_ * (Y0_); \
    s_ = fma(t1_, (Y1_), s_);\
    s_ = fma(t2_, (Y16_), s_);\
    s_ = fma(t3_, (Y17_), s_);\
    (ACC_) = (ACC_) + s_ * d_;\
} while (0)
#define CORE_MOE_MV_MXFP4_PF_ACC(E_, Q0_, Q1_, Y0_, Y1_, Y16_, Y17_) \
    CORE_MOE_MV_MXFP4_PF_ACC_TO(acc, E_, Q0_, Q1_, Y0_, Y1_, Y16_, Y17_)

static inline void core_mxfp4_dot8_acc(device const uchar *b0, uint it, float4 ya, float4 yb, thread float &acc) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    const float d0 = ds4_metal_e8m0_to_f32(b0[0]);
    const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
    const float4 wa = core_mxfp4_lut4(q0 & 15u);
    const float4 wb = core_mxfp4_lut4(q0 >> 4u);
    acc = fma(d0, dot(ya, wa) + dot(yb, wb), acc);
}

kernel void kernel_core_moe_mv_mid_relu2(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : args.in_dim;
    const uint wt = is_function_constant_defined(core_moe_mv_type) ? core_moe_mv_type : args.weight_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + nr && r < args.out_rows; r++)
                mid[((uint64_t)tok * args.n_slots + slot) * args.out_rows + r] = 0.0f;
        }
        return;
    }
    device const char *ub = up_base + (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const float limit = args.swiglu_clamp;
    if (wt == 39u && (dim % 32u) == 0u && nr <= 4u) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        const uint ix = (uint)tiisg >> 2u, it = (uint)tiisg & 3u;
        const uint nb = dim / 32u;
        const uint nrows = min(nr, args.out_rows - row0);
        device const uchar *rbase = (device const uchar *)(ub + (uint64_t)row0 * args.row_bytes);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint ib = ix;
        for (; ib + 24u < nb; ib += 32u) {
            device const float *yp = xt + ib * 32u + it * 4u;
            const float4 y0a = *(device const float4 *)(yp),        y0b = *(device const float4 *)(yp + 16u);
            const float4 y1a = *(device const float4 *)(yp + 256u), y1b = *(device const float4 *)(yp + 272u);
            const float4 y2a = *(device const float4 *)(yp + 512u), y2b = *(device const float4 *)(yp + 528u);
            const float4 y3a = *(device const float4 *)(yp + 768u), y3b = *(device const float4 *)(yp + 784u);
            device const uchar *b0 = rbase + (uint64_t)ib * 17u;
            for (uint r = 0u; r < nrows; r++, b0 += args.row_bytes) {
                device const uchar *b1 = b0 + 8u * 17u, *b2 = b0 + 16u * 17u, *b3 = b0 + 24u * 17u;
                const uchar e0 = b0[0], e1 = b1[0], e2 = b2[0], e3 = b3[0];
                const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
                const uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1 + 1u + it * 4u));
                const uchar4 q2 = uchar4(*(device const packed_uchar4 *)(b2 + 1u + it * 4u));
                const uchar4 q3 = uchar4(*(device const packed_uchar4 *)(b3 + 1u + it * 4u));
                acc[r] = fma(ds4_metal_e8m0_to_f32(e0), dot(y0a, core_mxfp4_lut4(q0 & 15u)) + dot(y0b, core_mxfp4_lut4(q0 >> 4u)), acc[r]);
                acc[r] = fma(ds4_metal_e8m0_to_f32(e1), dot(y1a, core_mxfp4_lut4(q1 & 15u)) + dot(y1b, core_mxfp4_lut4(q1 >> 4u)), acc[r]);
                acc[r] = fma(ds4_metal_e8m0_to_f32(e2), dot(y2a, core_mxfp4_lut4(q2 & 15u)) + dot(y2b, core_mxfp4_lut4(q2 >> 4u)), acc[r]);
                acc[r] = fma(ds4_metal_e8m0_to_f32(e3), dot(y3a, core_mxfp4_lut4(q3 & 15u)) + dot(y3b, core_mxfp4_lut4(q3 >> 4u)), acc[r]);
            }
        }
        for (; ib + 16u < nb; ib += 24u) {
            device const float *yp = xt + ib * 32u + it * 4u;
            const float4 y0a = *(device const float4 *)(yp),        y0b = *(device const float4 *)(yp + 16u);
            const float4 y1a = *(device const float4 *)(yp + 256u), y1b = *(device const float4 *)(yp + 272u);
            const float4 y2a = *(device const float4 *)(yp + 512u), y2b = *(device const float4 *)(yp + 528u);
            device const uchar *b0 = rbase + (uint64_t)ib * 17u;
            for (uint r = 0u; r < nrows; r++, b0 += args.row_bytes) {
                device const uchar *b1 = b0 + 8u * 17u, *b2 = b0 + 16u * 17u;
                const uchar e0 = b0[0], e1 = b1[0], e2 = b2[0];
                const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
                const uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1 + 1u + it * 4u));
                const uchar4 q2 = uchar4(*(device const packed_uchar4 *)(b2 + 1u + it * 4u));
                acc[r] = fma(ds4_metal_e8m0_to_f32(e0), dot(y0a, core_mxfp4_lut4(q0 & 15u)) + dot(y0b, core_mxfp4_lut4(q0 >> 4u)), acc[r]);
                acc[r] = fma(ds4_metal_e8m0_to_f32(e1), dot(y1a, core_mxfp4_lut4(q1 & 15u)) + dot(y1b, core_mxfp4_lut4(q1 >> 4u)), acc[r]);
                acc[r] = fma(ds4_metal_e8m0_to_f32(e2), dot(y2a, core_mxfp4_lut4(q2 & 15u)) + dot(y2b, core_mxfp4_lut4(q2 >> 4u)), acc[r]);
            }
        }
        for (; ib < nb; ib += 8u) {
            device const float *yp = xt + ib * 32u + it * 4u;
            const float4 y0a = *(device const float4 *)(yp);
            const float4 y0b = *(device const float4 *)(yp + 16u);
            device const uchar *b0 = rbase + (uint64_t)ib * 17u;
            for (uint r = 0u; r < nrows; r++, b0 += args.row_bytes) {
                core_mxfp4_dot8_acc(b0, it, y0a, y0b, acc[r]);
            }
        }
        for (uint r = 0u; r < nrows; r++) {
            const float u = simd_sum(acc[r]);
            if (tiisg == 0) {
                const float t = limit * tanh(u / limit);
                const float relu = t > 0.0f ? t : 0.0f;
                mid[((uint64_t)tok * args.n_slots + slot) * args.out_rows + row0 + r] = relu * relu;
            }
        }
        return;
    }
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        const float u = core_row_dot(ub + (uint64_t)r * args.row_bytes, xt, wt, dim, tiisg);
        if (tiisg == 0) {
            const float t = limit * tanh(u / limit);
            const float relu = t > 0.0f ? t : 0.0f;
            mid[((uint64_t)tok * args.n_slots + slot) * args.out_rows + r] = relu * relu;
        }
    }
}

kernel void kernel_core_moe_mv_down_addr(
        constant ds4_metal_args_core_moe_mv & args,
        device const ulong   *down_addr,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : args.in_dim;
    const uint type = is_function_constant_defined(core_moe_mv_type) ? core_moe_mv_type : args.weight_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) part[pair * args.out_rows + r] = 0.0f;
        }
        return;
    }
    const ulong da = down_addr[expert];
    if (da == 0) return;
    device const char *db = (device const char *)da;
    device const float *m = mid + pair * args.in_dim;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        const float v = core_row_dot(db + (uint64_t)r * args.row_bytes, m, type, dim, tiisg);
        if (tiisg == 0) part[pair * args.out_rows + r] = v;
    }
}

kernel void kernel_core_moe_mv_down_mxfp4_pf(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    const uint3 at = core_moe_mv_place(args, tgpig);
    const uint slot = at.y;
    const uint tok = at.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : args.in_dim;
    const uint st = is_function_constant_defined(core_moe_mv_shared_type) ? core_moe_mv_shared_type : args.shared_type;
    const uint row0 = (at.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    if (slot == args.n_slots) {
        if (tok != 0) return;
        for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
            device const char *wrow = sh_down + (uint64_t)r * args.shared_row_bytes;
            for (uint t = 0; t < args.n_tokens; t++) {
                const uint64_t p = (uint64_t)t * n_out + slot;
                const float v = core_row_dot(wrow, mid + p * args.in_dim, st, dim, tiisg);
                if (tiisg == 0) part[p * args.out_rows + r] = v;
            }
        }
        return;
    }
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) part[pair * args.out_rows + r] = 0.0f;
        }
        return;
    }
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint ix = (uint)tiisg >> 2u, it = (uint)tiisg & 3u;
    const uint nb = dim / 32u;
    const uint nrows = min(nr, args.out_rows - row0);
    device const uchar *rbase = (device const uchar *)(down_base + ebase + (uint64_t)row0 * args.row_bytes);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint ib = ix;
    for (; ib + 24u < nb; ib += 32u) {
        device const float *yp = m + ib * 32u + it * 4u;
        const float4 y0a = *(device const float4 *)(yp),        y0b = *(device const float4 *)(yp + 16u);
        const float4 y1a = *(device const float4 *)(yp + 256u), y1b = *(device const float4 *)(yp + 272u);
        const float4 y2a = *(device const float4 *)(yp + 512u), y2b = *(device const float4 *)(yp + 528u);
        const float4 y3a = *(device const float4 *)(yp + 768u), y3b = *(device const float4 *)(yp + 784u);
        device const uchar *b0 = rbase + (uint64_t)ib * 17u;
        for (uint r = 0u; r < nrows; r++, b0 += args.row_bytes) {
            device const uchar *b1 = b0 + 8u * 17u, *b2 = b0 + 16u * 17u, *b3 = b0 + 24u * 17u;
            const uchar e0 = b0[0], e1 = b1[0], e2 = b2[0], e3 = b3[0];
            const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
            const uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1 + 1u + it * 4u));
            const uchar4 q2 = uchar4(*(device const packed_uchar4 *)(b2 + 1u + it * 4u));
            const uchar4 q3 = uchar4(*(device const packed_uchar4 *)(b3 + 1u + it * 4u));
            acc[r] = fma(ds4_metal_e8m0_to_f32(e0), dot(y0a, core_mxfp4_lut4(q0 & 15u)) + dot(y0b, core_mxfp4_lut4(q0 >> 4u)), acc[r]);
            acc[r] = fma(ds4_metal_e8m0_to_f32(e1), dot(y1a, core_mxfp4_lut4(q1 & 15u)) + dot(y1b, core_mxfp4_lut4(q1 >> 4u)), acc[r]);
            acc[r] = fma(ds4_metal_e8m0_to_f32(e2), dot(y2a, core_mxfp4_lut4(q2 & 15u)) + dot(y2b, core_mxfp4_lut4(q2 >> 4u)), acc[r]);
            acc[r] = fma(ds4_metal_e8m0_to_f32(e3), dot(y3a, core_mxfp4_lut4(q3 & 15u)) + dot(y3b, core_mxfp4_lut4(q3 >> 4u)), acc[r]);
        }
    }
    for (; ib + 16u < nb; ib += 24u) {
        device const float *yp = m + ib * 32u + it * 4u;
        const float4 y0a = *(device const float4 *)(yp),        y0b = *(device const float4 *)(yp + 16u);
        const float4 y1a = *(device const float4 *)(yp + 256u), y1b = *(device const float4 *)(yp + 272u);
        const float4 y2a = *(device const float4 *)(yp + 512u), y2b = *(device const float4 *)(yp + 528u);
        device const uchar *b0 = rbase + (uint64_t)ib * 17u;
        for (uint r = 0u; r < nrows; r++, b0 += args.row_bytes) {
            device const uchar *b1 = b0 + 8u * 17u, *b2 = b0 + 16u * 17u;
            const uchar e0 = b0[0], e1 = b1[0], e2 = b2[0];
            const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
            const uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1 + 1u + it * 4u));
            const uchar4 q2 = uchar4(*(device const packed_uchar4 *)(b2 + 1u + it * 4u));
            acc[r] = fma(ds4_metal_e8m0_to_f32(e0), dot(y0a, core_mxfp4_lut4(q0 & 15u)) + dot(y0b, core_mxfp4_lut4(q0 >> 4u)), acc[r]);
            acc[r] = fma(ds4_metal_e8m0_to_f32(e1), dot(y1a, core_mxfp4_lut4(q1 & 15u)) + dot(y1b, core_mxfp4_lut4(q1 >> 4u)), acc[r]);
            acc[r] = fma(ds4_metal_e8m0_to_f32(e2), dot(y2a, core_mxfp4_lut4(q2 & 15u)) + dot(y2b, core_mxfp4_lut4(q2 >> 4u)), acc[r]);
        }
    }
    for (; ib + 8u < nb; ib += 16u) {
        device const float *yp = m + ib * 32u + it * 4u;
        const float4 y0a = *(device const float4 *)(yp),        y0b = *(device const float4 *)(yp + 16u);
        const float4 y1a = *(device const float4 *)(yp + 256u), y1b = *(device const float4 *)(yp + 272u);
        device const uchar *b0 = rbase + (uint64_t)ib * 17u;
        for (uint r = 0u; r < nrows; r++, b0 += args.row_bytes) {
            device const uchar *b1 = b0 + 8u * 17u;
            const uchar e0 = b0[0], e1 = b1[0];
            const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
            const uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1 + 1u + it * 4u));
            acc[r] = fma(ds4_metal_e8m0_to_f32(e0), dot(y0a, core_mxfp4_lut4(q0 & 15u)) + dot(y0b, core_mxfp4_lut4(q0 >> 4u)), acc[r]);
            acc[r] = fma(ds4_metal_e8m0_to_f32(e1), dot(y1a, core_mxfp4_lut4(q1 & 15u)) + dot(y1b, core_mxfp4_lut4(q1 >> 4u)), acc[r]);
        }
    }
    for (; ib < nb; ib += 8u) {
        device const float *yp = m + ib * 32u + it * 4u;
        const float4 y0a = *(device const float4 *)(yp);
        const float4 y0b = *(device const float4 *)(yp + 16u);
        device const uchar *b0 = rbase + (uint64_t)ib * 17u;
        for (uint r = 0u; r < nrows; r++, b0 += args.row_bytes) {
            core_mxfp4_dot8_acc(b0, it, y0a, y0b, acc[r]);
        }
    }
    for (uint r = 0u; r < nrows; r++) {
        const float v = simd_sum(acc[r]);
        if (tiisg == 0) part[pair * args.out_rows + row0 + r] = v;
    }
}

struct ds4_metal_args_core_moe_mv_reduce {
    ds4_metal_args_core_moe_mv mv;
    uint32_t n_hc;
    uint32_t rows;
};

#define CORE_MOE_MV_REDUCE_MAX_ROWS 4u
#define CORE_MOE_MV_REDUCE_MAX_SLOTS 32u

static inline void core_moe_mv_down_mxfp4_pf_rows(device const uchar *row, uint row_bytes, uint nrows,
                                                  device const float *m, uint nb, uint ix, uint it,
                                                  thread float *v) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float acc[CORE_MOE_MV_REDUCE_MAX_ROWS] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint ib = ix;
    for (; ib + 8u < nb; ib += 16u) {
        device const float *yp = m + ib * 32u + it * 4u;
        const float4 y0a = *(device const float4 *)(yp),        y0b = *(device const float4 *)(yp + 16u);
        const float4 y1a = *(device const float4 *)(yp + 256u), y1b = *(device const float4 *)(yp + 272u);
        device const uchar *b0 = row + (uint64_t)ib * 17u;
        for (uint r = 0u; r < nrows; r++, b0 += row_bytes) {
            device const uchar *b1 = b0 + 8u * 17u;
            const uchar e0 = b0[0], e1 = b1[0];
            const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
            const uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1 + 1u + it * 4u));
            acc[r] = fma(ds4_metal_e8m0_to_f32(e0), dot(y0a, core_mxfp4_lut4(q0 & 15u)) + dot(y0b, core_mxfp4_lut4(q0 >> 4u)), acc[r]);
            acc[r] = fma(ds4_metal_e8m0_to_f32(e1), dot(y1a, core_mxfp4_lut4(q1 & 15u)) + dot(y1b, core_mxfp4_lut4(q1 >> 4u)), acc[r]);
        }
    }
    for (; ib < nb; ib += 8u) {
        device const float *yp = m + ib * 32u + it * 4u;
        const float4 y0a = *(device const float4 *)(yp);
        const float4 y0b = *(device const float4 *)(yp + 16u);
        device const uchar *b0 = row + (uint64_t)ib * 17u;
        for (uint r = 0u; r < nrows; r++, b0 += row_bytes) {
            core_mxfp4_dot8_acc(b0, it, y0a, y0b, acc[r]);
        }
    }
    for (uint r = 0u; r < nrows; r++) {
        v[r] = simd_sum(acc[r]);
    }
}

kernel void kernel_core_moe_mv_down_mxfp4_pf_reduce_sh(
        constant ds4_metal_args_core_moe_mv_reduce & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device const float   *sh_out,
        device const float   *weights,
        device const float   *shared_gate,
        device float         *out,
        device float         *R,
        device const float   *inj,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constant ds4_metal_args_core_moe_mv & mv = args.mv;
    const uint slot = sgitg;
    const uint tok = tgpig.x;
    const uint n_slots = mv.n_slots;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : mv.in_dim;
    const uint row0 = tgpig.y * nr;
    const uint nrows = min(nr, mv.out_rows - row0);
    threadgroup float wgt[8];
    threadgroup float slot_rows[CORE_MOE_MV_REDUCE_MAX_ROWS * CORE_MOE_MV_REDUCE_MAX_SLOTS];
    if (tid < args.n_hc)
        wgt[tid] = core_moe_hc_inject_weight(inj + (uint64_t)tok * args.n_hc * CORE_MOE_HC_CHUNKS * args.n_hc,
                                             args.n_hc, tid);
    const int32_t expert = selected[(uint64_t)tok * n_slots + slot];
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)mv.expert_first) * mv.expert_bytes;
    const uint64_t pair = (uint64_t)tok * n_slots + slot;
    device const float *m = mid + pair * mv.in_dim;
    float v[CORE_MOE_MV_REDUCE_MAX_ROWS] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (expert >= 0) {
        core_moe_mv_down_mxfp4_pf_rows((device const uchar *)(down_base + ebase + (uint64_t)row0 * mv.row_bytes),
                                       mv.row_bytes, nrows, m, dim / 32u, (uint)tiisg >> 2u, (uint)tiisg & 3u, v);
    }
    if (tiisg == 0) {
#pragma unroll
        for (uint r = 0; r < CORE_MOE_MV_REDUCE_MAX_ROWS; r++) {
            if (r >= nrows) break;
            slot_rows[r * n_slots + slot] = v[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = row0 + tiisg;
    if (sgitg != 0 || tiisg >= nrows) return;
    threadgroup const float *p = slot_rows + tiisg * n_slots;
    device const float *w = weights + (uint64_t)tok * n_slots;
    float acc = 0.0f;
    for (uint s = 0; s < n_slots; s++) acc += w[s] * p[s];
    acc += core_moe_sigmoid(shared_gate[tok]) * sh_out[(uint64_t)tok * mv.out_rows + d];
    out[(uint64_t)tok * mv.out_rows + d] = acc;
    device float *Rt = R + (uint64_t)tok * mv.out_rows * args.n_hc;
    for (uint s = 0; s < args.n_hc; s++) Rt[s * mv.out_rows + d] = Rt[s * mv.out_rows + d] + wgt[s] * acc;
}

kernel void kernel_core_moe_mv_down_mxfp4_pf_reduce(
        constant ds4_metal_args_core_moe_mv_reduce & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        device const float   *weights,
        device const float   *shared_gate,
        device float         *out,
        device float         *R,
        device const float   *inj,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constant ds4_metal_args_core_moe_mv & mv = args.mv;
    const uint slot = sgitg;
    const uint tok = tgpig.x;
    const uint n_out = mv.n_slots + 1u;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : mv.in_dim;
    const uint st = is_function_constant_defined(core_moe_mv_shared_type) ? core_moe_mv_shared_type : mv.shared_type;
    const uint row0 = tgpig.y * nr;
    const uint nrows = min(nr, mv.out_rows - row0);
    threadgroup float wgt[8];
    threadgroup float slot_rows[CORE_MOE_MV_REDUCE_MAX_ROWS * CORE_MOE_MV_REDUCE_MAX_SLOTS];
    if (tid < args.n_hc)
        wgt[tid] = core_moe_hc_inject_weight(inj + (uint64_t)tok * args.n_hc * CORE_MOE_HC_CHUNKS * args.n_hc,
                                             args.n_hc, tid);
    const bool shared = slot == mv.n_slots;
    const int32_t expert = shared ? 0 : selected[(uint64_t)tok * mv.n_slots + slot];
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)mv.expert_first) * mv.expert_bytes;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * mv.in_dim;
    float v[CORE_MOE_MV_REDUCE_MAX_ROWS] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (shared) {
#pragma unroll
        for (uint r = 0; r < CORE_MOE_MV_REDUCE_MAX_ROWS; r++) {
            if (r >= nrows) break;
            v[r] = core_row_dot(sh_down + (uint64_t)(row0 + r) * mv.shared_row_bytes, m, st, dim, tiisg);
        }
    } else if (expert >= 0) {
        core_moe_mv_down_mxfp4_pf_rows((device const uchar *)(down_base + ebase + (uint64_t)row0 * mv.row_bytes),
                                       mv.row_bytes, nrows, m, dim / 32u, (uint)tiisg >> 2u, (uint)tiisg & 3u, v);
    }
    if (tiisg == 0) {
#pragma unroll
        for (uint r = 0; r < CORE_MOE_MV_REDUCE_MAX_ROWS; r++) {
            if (r >= nrows) break;
            part[pair * mv.out_rows + row0 + r] = v[r];
            slot_rows[r * n_out + slot] = v[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = row0 + tiisg;
    if (sgitg != 0 || tiisg >= nrows) return;
    threadgroup const float *p = slot_rows + tiisg * n_out;
    device const float *w = weights + (uint64_t)tok * mv.n_slots;
    float acc = 0.0f;
    for (uint s = 0; s < mv.n_slots; s++) acc += w[s] * p[s];
    acc += core_moe_sigmoid(shared_gate[tok]) * p[mv.n_slots];
    out[(uint64_t)tok * mv.out_rows + d] = acc;
    device float *Rt = R + (uint64_t)tok * mv.out_rows * args.n_hc;
    for (uint s = 0; s < args.n_hc; s++) Rt[s * mv.out_rows + d] = Rt[s * mv.out_rows + d] + wgt[s] * acc;
}

#define CORE_MOE_MV_MXFP4_GROUPED_ROWS(ACC_, M_, IB_) do { \
    device const float *y0 = (M_) + (IB_) * 32u + it * 2u; \
    device const float *y1 = y0 + 128u, *y2 = y0 + 256u, *y3 = y0 + 384u; \
    const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17]; \
    const float y1a = y1[0], y1b = y1[1], y1c = y1[16], y1d = y1[17]; \
    const float y2a = y2[0], y2b = y2[1], y2c = y2[16], y2d = y2[17]; \
    const float y3a = y3[0], y3b = y3[1], y3c = y3[16], y3d = y3[17]; \
    CORE_MOE_MV_MXFP4_PF_ACC_TO(ACC_, e0, p0, q0, y0a, y0b, y0c, y0d); \
    CORE_MOE_MV_MXFP4_PF_ACC_TO(ACC_, e1, p1, q1, y1a, y1b, y1c, y1d); \
    CORE_MOE_MV_MXFP4_PF_ACC_TO(ACC_, e2, p2, q2, y2a, y2b, y2c, y2d); \
    CORE_MOE_MV_MXFP4_PF_ACC_TO(ACC_, e3, p3, q3, y3a, y3b, y3c, y3d); \
} while (0)
#define CORE_MOE_MV_MXFP4_GROUPED_TAIL(ACC_, M_, IB_) do { \
    device const float *y0 = (M_) + (IB_) * 32u + it * 2u; \
    const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17]; \
    CORE_MOE_MV_MXFP4_PF_ACC_TO(ACC_, e0, p0, q0, y0a, y0b, y0c, y0d); \
} while (0)

template <uint NJ, bool TWO_ROWS>
static inline void core_moe_mv_down_mxfp4_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base, device const float *mid, device float *part,
        thread const uint *pairs, uint n_out, uint64_t ebase, uint row0, uint nb, uint ix, uint it, ushort tiisg) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    const bool two = TWO_ROWS && row0 + 1u < args.out_rows;
    device const uchar *rowa = (device const uchar *)(down_base + ebase + (uint64_t)row0 * args.row_bytes);
    device const uchar *rowb = rowa + (two ? args.row_bytes : 0u);
    float acca[NJ], accb[NJ];
#pragma unroll
    for (uint j = 0; j < NJ; j++) { acca[j] = 0.0f; accb[j] = 0.0f; }
    uint moff[NJ];
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
        const uint pair = pairs[j];
        const uint out_pair = (pair / args.n_slots) * n_out + pair % args.n_slots;
        moff[j] = out_pair * args.in_dim;
    }
    uint ib = ix;
    if (NJ <= 4u) {
        for (; ib + 8u < nb; ib += 16u) {
            device const uchar *a0 = rowa + (uint64_t)ib * 17u;
            device const uchar *a1 = a0 + 8u * 17u;
            const float da0 = ds4_metal_e8m0_to_f32(a0[0]);
            const float da1 = ds4_metal_e8m0_to_f32(a1[0]);
            const uchar4 qa0 = uchar4(*(device const packed_uchar4 *)(a0 + 1u + it * 4u));
            const uchar4 qa1 = uchar4(*(device const packed_uchar4 *)(a1 + 1u + it * 4u));
            const float4 waa0 = core_mxfp4_lut4(qa0 & 15u), wab0 = core_mxfp4_lut4(qa0 >> 4u);
            const float4 waa1 = core_mxfp4_lut4(qa1 & 15u), wab1 = core_mxfp4_lut4(qa1 >> 4u);
            device const uchar *c0 = rowb + (uint64_t)ib * 17u;
            device const uchar *c1 = c0 + 8u * 17u;
            const float db0 = ds4_metal_e8m0_to_f32(c0[0]);
            const float db1 = ds4_metal_e8m0_to_f32(c1[0]);
            const uchar4 qb0 = uchar4(*(device const packed_uchar4 *)(c0 + 1u + it * 4u));
            const uchar4 qb1 = uchar4(*(device const packed_uchar4 *)(c1 + 1u + it * 4u));
            const float4 wba0 = core_mxfp4_lut4(qb0 & 15u), wbb0 = core_mxfp4_lut4(qb0 >> 4u);
            const float4 wba1 = core_mxfp4_lut4(qb1 & 15u), wbb1 = core_mxfp4_lut4(qb1 >> 4u);
            const uint yoff = ib * 32u + it * 4u;
#pragma unroll
            for (uint j = 0; j < NJ; j++) {
                device const float *yp = mid + (uint64_t)moff[j] + yoff;
                const float4 y0a = *(device const float4 *)(yp);
                const float4 y0b = *(device const float4 *)(yp + 16u);
                const float4 y1a = *(device const float4 *)(yp + 256u);
                const float4 y1b = *(device const float4 *)(yp + 272u);
                acca[j] = fma(da0, dot(y0a, waa0) + dot(y0b, wab0), acca[j]);
                acca[j] = fma(da1, dot(y1a, waa1) + dot(y1b, wab1), acca[j]);
                if (two) {
                    accb[j] = fma(db0, dot(y0a, wba0) + dot(y0b, wbb0), accb[j]);
                    accb[j] = fma(db1, dot(y1a, wba1) + dot(y1b, wbb1), accb[j]);
                }
            }
        }
    }
    for (; ib < nb; ib += 8u) {
        device const uchar *a0 = rowa + (uint64_t)ib * 17u;
        const float da0 = ds4_metal_e8m0_to_f32(a0[0]);
        const uchar4 qa0 = uchar4(*(device const packed_uchar4 *)(a0 + 1u + it * 4u));
        const float4 waa = core_mxfp4_lut4(qa0 & 15u);
        const float4 wab = core_mxfp4_lut4(qa0 >> 4u);
        device const uchar *c0 = rowb + (uint64_t)ib * 17u;
        const float db0 = ds4_metal_e8m0_to_f32(c0[0]);
        const uchar4 qb0 = uchar4(*(device const packed_uchar4 *)(c0 + 1u + it * 4u));
        const float4 wba = core_mxfp4_lut4(qb0 & 15u);
        const float4 wbb = core_mxfp4_lut4(qb0 >> 4u);
        const uint yoff = ib * 32u + it * 4u;
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            device const float *yp = mid + (uint64_t)moff[j] + yoff;
            const float4 y0a = *(device const float4 *)(yp);
            const float4 y0b = *(device const float4 *)(yp + 16u);
            acca[j] = fma(da0, dot(y0a, waa) + dot(y0b, wab), acca[j]);
            if (two) accb[j] = fma(db0, dot(y0a, wba) + dot(y0b, wbb), accb[j]);
        }
    }
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
        const float va = simd_sum(acca[j]);
        const float vb = two ? simd_sum(accb[j]) : 0.0f;
        const uint pair = pairs[j];
        const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
        if (tiisg == 0) {
            part[out_pair * args.out_rows + row0] = va;
            if (two) part[out_pair * args.out_rows + row0 + 1u] = vb;
        }
    }
}

template <uint NJ>
static inline void core_moe_mv_down_mxfp4_pass(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base, device const float *mid, device float *part,
        device const int32_t *list, uint64_t ebase, uint row0, uint nb, uint ix, uint it, ushort tiisg) {
    uint pairs[NJ];
#pragma unroll
    for (uint j = 0; j < NJ; j++) pairs[j] = (uint)list[j];
    core_moe_mv_down_mxfp4_pairs<NJ, true>(args, down_base, mid, part, pairs, args.n_slots,
                                         ebase, row0, nb, ix, it, tiisg);
}
#undef CORE_MOE_MV_MXFP4_GROUPED_ROWS
#undef CORE_MOE_MV_MXFP4_GROUPED_TAIL

kernel void kernel_core_moe_mv_down_mxfp4_grouped(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const int32_t *lists,
        device const int32_t *counts,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint pair = tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + 2u && r < args.out_rows; r++) part[(uint64_t)pair * args.out_rows + r] = 0.0f;
        }
        return;
    }
    device const int32_t *list = lists + (uint64_t)(uint)expert * args.list_cap;
    const uint count = min((uint)counts[expert], args.list_cap);
    if (count == 0 || (uint)list[0] != pair) return;
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint ix = (uint)tiisg >> 2u, it = (uint)tiisg & 3u;
    const uint nb = args.in_dim / 32u;
    for (uint j0 = 0; j0 < count; j0 += 4u) {
        const uint nj = min(4u, count - j0);
        switch (nj) {
        case 1u: core_moe_mv_down_mxfp4_pass<1>(args, down_base, mid, part, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        case 2u: core_moe_mv_down_mxfp4_pass<2>(args, down_base, mid, part, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        case 3u: core_moe_mv_down_mxfp4_pass<3>(args, down_base, mid, part, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        default: core_moe_mv_down_mxfp4_pass<4>(args, down_base, mid, part, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        }
    }
}

kernel void kernel_core_moe_mv_down_mxfp4_direct(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + 1u;
    const uint row0 = tgpig.x * (ntg.x / 32u) + (uint)sgitg;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const uint64_t out_pair = (uint64_t)tok * n_out + slot;
    if (slot == args.n_slots) {
        device const float *m = mid + out_pair * args.in_dim;
        const float v = core_row_dot(sh_down + (uint64_t)row0 * args.shared_row_bytes,
                                      m, args.shared_type, args.in_dim, tiisg);
        if (tiisg == 0) part[out_pair * args.out_rows + row0] = v;
        return;
    }

    const uint pair = tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) {
            part[out_pair * args.out_rows + row0] = 0.0f;
        }
        return;
    }
    for (uint p = 0; p < pair; p++) if (selected[p] == expert) return;
    uint pairs[4];
    uint count = 0;
    const uint n_pairs = args.n_tokens * args.n_slots;
    for (uint p = pair; p < n_pairs; p++) {
        if (selected[p] == expert && count < 4u) pairs[count++] = p;
    }
    const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
    const uint ix = (uint)tiisg >> 2u, it = (uint)tiisg & 3u;
    const uint nb = args.in_dim / 32u;
    switch (count) {
    case 1u: core_moe_mv_down_mxfp4_pairs<1, false>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 2u: core_moe_mv_down_mxfp4_pairs<2, false>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 3u: core_moe_mv_down_mxfp4_pairs<3, false>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    default: core_moe_mv_down_mxfp4_pairs<4, false>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    }
}

static inline uint core_moe_walk_q8_0_row(device const char *row, uint in_dim, ushort tiisg) {
    const uint ix = tiisg / 8u, it = tiisg % 8u;
    uint bits = 0u;
    for (uint ib = ix; ib < in_dim / 32u; ib += 4u) {
        device const uchar *b = (device const uchar *)(row + (uint64_t)ib * 34u);
        device const uchar *q = b + 2u + it * 2u;
        bits ^= (uint)*(device const ushort *)b ^ q[0] ^ q[1] ^ q[16] ^ q[17];
    }
    return bits;
}

template <uint NR, bool VEC>
kernel void kernel_core_moe_mv_walk_mid_q4k(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base,
        device const char *up_base,
        device const int32_t *selected,
        device const float *x,
        device float *mid,
        device const char *sh_gate,
        device const char *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint3 at = core_moe_mv_place(args, tgpig);
    const uint slot = at.y, tok = at.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (at.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const uint64_t mid_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
    uint bits = 0u;
    if (slot == args.n_slots) {
        if (args.shared_rows != 0u && tok != 0u) return;
        for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)r * args.shared_row_bytes;
            bits ^= core_moe_walk_q8_0_row(sh_gate + off, args.in_dim, tiisg) ^
                    core_moe_walk_q8_0_row(sh_up + off, args.in_dim, tiisg);
        }
    } else {
        const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
        if (expert < 0 || (uint)expert >= args.n_total_expert) return;
        const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
        const uint group = tiisg / 4u, l = (tiisg % 4u) * 8u;
        for (uint ib = 0; ib < args.in_dim / 256u; ib++) {
            for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 144u;
                device const uchar *bg = (device const uchar *)(gate_base + off);
                device const uchar *bu = (device const uchar *)(up_base + off);
                if (VEC) {
                    const uint3 scg = *(device const uint3 *)(bg + 4), scu = *(device const uint3 *)(bu + 4);
                    const uint2 qg = *(device const uint2 *)(bg + 16 + (group >> 1) * 32 + l);
                    const uint2 qu = *(device const uint2 *)(bu + 16 + (group >> 1) * 32 + l);
                    bits ^= *(device const uint *)bg ^ *(device const uint *)bu ^ scg.x ^ scg.y ^ scg.z ^
                            scu.x ^ scu.y ^ scu.z ^ qg.x ^ qg.y ^ qu.x ^ qu.y;
                } else {
                    bits ^= (uint)*(device const ushort *)bg ^ (uint)*(device const ushort *)(bg + 2) ^
                            (uint)*(device const ushort *)bu ^ (uint)*(device const ushort *)(bu + 2);
                    bits ^= bg[4 + group] ^ bg[8 + group] ^ bu[4 + group] ^ bu[8 + group];
                    if (group >= 4u) bits ^= bg[group] ^ bu[group];
                    device const uchar *qg = bg + 16 + (group >> 1) * 32 + l;
                    device const uchar *qu = bu + 16 + (group >> 1) * 32 + l;
                    for (uint i = 0; i < 8; i++) bits ^= qg[i] ^ qu[i];
                }
            }
        }
    }
    const float v = simd_sum((float)(bits & 1u));
    if (tiisg == 0) mid[mid_base + row0] = v;
}

#define CORE_MOE_MV_WALK_MID_Q4K_INSTANCE(NR_, VEC_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_walk_mid_q4k<NR_, VEC_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const int32_t *, device const float *, \
        device float *, device const char *, device const char *, uint3, ushort3, ushort, ushort);
CORE_MOE_MV_WALK_MID_Q4K_INSTANCE(1, false, "kernel_core_moe_mv_walk_mid_q4k_nr1")
CORE_MOE_MV_WALK_MID_Q4K_INSTANCE(2, false, "kernel_core_moe_mv_walk_mid_q4k")
CORE_MOE_MV_WALK_MID_Q4K_INSTANCE(1, true, "kernel_core_moe_mv_walk_mid_q4k_words")
CORE_MOE_MV_WALK_MID_Q4K_INSTANCE(2, true, "kernel_core_moe_mv_walk_mid_q4k_words_nr2")

kernel void kernel_core_moe_mv_walk_down_mxfp4(
        constant ds4_metal_args_core_moe_mv & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    const uint3 at = core_moe_mv_place(args, tgpig);
    const uint slot = at.y, tok = at.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nr = is_function_constant_defined(core_moe_mv_rows_fc) ? core_moe_mv_rows_fc : 2u;
    const uint dim = is_function_constant_defined(core_moe_mv_dim) ? core_moe_mv_dim : args.in_dim;
    const uint row0 = (at.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    uint bits = 0u;
    if (slot == args.n_slots) {
        if (tok != 0) return;
        for (uint r = row0; r < row0 + nr && r < args.out_rows; r++)
            bits ^= core_moe_walk_q8_0_row(sh_down + (uint64_t)r * args.shared_row_bytes, dim, tiisg);
    } else {
        const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
        if (expert < 0) return;
        const uint64_t ebase = (uint64_t)(uint)(expert - (int32_t)args.expert_first) * args.expert_bytes;
        const uint ix = tiisg / 8u, it = tiisg % 8u, nb = dim / 32u;
        for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
            device const uchar *row = (device const uchar *)(down_base + ebase + (uint64_t)r * args.row_bytes);
            uint ib = ix;
            for (; ib + 12u < nb; ib += 16u) {
                device const uchar *b0 = row + (uint64_t)ib * 17u;
                device const uchar *b1 = b0 + 4u * 17u, *b2 = b0 + 8u * 17u, *b3 = b0 + 12u * 17u;
                bits ^= b0[0] ^ b1[0] ^ b2[0] ^ b3[0];
                bits ^= b0[1 + it * 2u] ^ b0[2 + it * 2u] ^ b1[1 + it * 2u] ^ b1[2 + it * 2u];
                bits ^= b2[1 + it * 2u] ^ b2[2 + it * 2u] ^ b3[1 + it * 2u] ^ b3[2 + it * 2u];
            }
            for (; ib < nb; ib += 4u) {
                device const uchar *b0 = row + (uint64_t)ib * 17u;
                bits ^= b0[0] ^ b0[1 + it * 2u] ^ b0[2 + it * 2u];
            }
        }
    }
    const float v = simd_sum((float)(bits & 1u));
    if (tiisg == 0) part[pair * args.out_rows + row0] = v;
}

kernel void kernel_core_moe_walk_reduce(
        constant ds4_core_args_moe_reduce & args,
        device const float *part,
        device const float *weights,
        device const float *shared_gate,
        device float       *out,
        device float       *R,
        device const float *inj,
        device const float *shared,
        device const int32_t *selected,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint d = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens || d >= args.dim) return;
    out[(uint64_t)tok * args.dim + d] = part[(uint64_t)tok * args.part_stride * args.dim + d];
}

struct ds4_metal_args_core_moe_tiles {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t n_total_expert;
    uint32_t own_first;
    uint32_t own_count;
    uint32_t mid_row_groups;
    uint32_t down_row_groups;
    uint32_t tile_w;
};

kernel void kernel_core_moe_active_tiles(
        constant ds4_metal_args_core_moe_tiles & args,
        device const int32_t *selected,
        device uint          *packed_pairs,
        device uint4         *tiles,
        device uint          *indirect,
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint tg_cnt[512];
    threadgroup uint tg_off[512];
    threadgroup uint sg_p_sum[8];
    threadgroup uint sg_t_sum[8];
    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_cnt[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_pairs = args.n_tokens * args.n_slots;
    int32_t my_e = -1;
    uint my_pos = 0u;
    if ((uint)tid < n_pairs) {
        const int32_t e = selected[tid];
        if (e >= 0 && (uint)e >= args.own_first && (uint)e < args.own_first + args.own_count &&
            (uint)e < args.n_total_expert) {
            my_e = e;
            my_pos = atomic_fetch_add_explicit(&tg_cnt[(uint)e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tw = args.tile_w >= 8u ? 8u : 4u;
    const uint e0 = 2u * (uint)tid;
    const uint e1 = e0 + 1u;
    const uint c0 = e0 < args.n_total_expert ? atomic_load_explicit(&tg_cnt[e0], memory_order_relaxed) : 0u;
    const uint c1 = e1 < args.n_total_expert ? atomic_load_explicit(&tg_cnt[e1], memory_order_relaxed) : 0u;
    const uint t0 = tw == 8u ? ((c0 + 7u) >> 3) : ((c0 + 3u) >> 2);
    const uint t1 = tw == 8u ? ((c1 + 7u) >> 3) : ((c1 + 3u) >> 2);
    const uint pc = c0 + c1;
    const uint tc = t0 + t1;
    const uint sg_p = simd_prefix_exclusive_sum(pc);
    const uint sg_t = simd_prefix_exclusive_sum(tc);
    if (tiisg == 31u) {
        sg_p_sum[sgitg] = sg_p + pc;
        sg_t_sum[sgitg] = sg_t + tc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        const uint vp = tiisg < 8u ? sg_p_sum[tiisg] : 0u;
        const uint vt = tiisg < 8u ? sg_t_sum[tiisg] : 0u;
        const uint sp = simd_prefix_exclusive_sum(vp);
        const uint st = simd_prefix_exclusive_sum(vt);
        if (tiisg < 8u) {
            sg_p_sum[tiisg] = sp;
            sg_t_sum[tiisg] = st;
        }
        if (tiisg == 7u) {
            const uint total_tiles = st + vt;
            indirect[0] = args.mid_row_groups;
            indirect[1] = total_tiles;
            indirect[2] = 1u;
            indirect[3] = args.down_row_groups;
            indirect[4] = total_tiles;
            indirect[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_p = sg_p_sum[sgitg] + sg_p;
    const uint base_t = sg_t_sum[sgitg] + sg_t;
    if (e0 < args.n_total_expert) tg_off[e0] = base_p;
    if (e1 < args.n_total_expert) tg_off[e1] = base_p + c0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (my_e >= 0) packed_pairs[tg_off[(uint)my_e] + my_pos] = (uint)tid;
    if (c0 > 0u) {
        for (uint j = 0u, ti = 0u; j < c0; j += tw, ti++) {
            tiles[base_t + ti] = uint4(e0, base_p + j, min(tw, c0 - j), 0u);
        }
    }
    if (c1 > 0u) {
        for (uint j = 0u, ti = 0u; j < c1; j += tw, ti++) {
            tiles[base_t + t0 + ti] = uint4(e1, base_p + c0 + j, min(tw, c1 - j), 0u);
        }
    }
}

template <uint NR, uint MAXW = 8u>
kernel void kernel_core_moe_mv_mid_q4k_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base,
        device const char *up_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *x,
        device float *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = min(tile.z, MAXW);
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nb = args.in_dim / 256u;
    const uint group = tiisg / 4u, l = (tiisg % 4u) * 8u, shift = (group & 1u) * 4u;
    uint pairs[MAXW];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    if (MAXW <= 4u) {
        switch (count) {
        case 1u: core_moe_mv_mid_q4k_pairs<NR, 1>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 2u: core_moe_mv_mid_q4k_pairs<NR, 2>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 3u: core_moe_mv_mid_q4k_pairs<NR, 3>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        default: core_moe_mv_mid_q4k_pairs<NR, 4>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        }
    } else {
        switch (count) {
        case 1u: core_moe_mv_mid_q4k_pairs<NR, 1>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 2u: core_moe_mv_mid_q4k_pairs<NR, 2>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 3u: core_moe_mv_mid_q4k_pairs<NR, 3>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 4u: core_moe_mv_mid_q4k_pairs<NR, 4>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 5u: core_moe_mv_mid_q4k_pairs<NR, 5>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 6u: core_moe_mv_mid_q4k_pairs<NR, 6>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 7u: core_moe_mv_mid_q4k_pairs<NR, 7>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        default: core_moe_mv_mid_q4k_pairs<NR, 8>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        }
    }
}

#define CORE_MOE_MV_MID_Q4K_TILED_INSTANCE(NR_, MAXW_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_mid_q4k_tiled<NR_, MAXW_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const uint *, device const uint4 *, \
        device const float *, device float *, uint3, ushort3, ushort, ushort);
CORE_MOE_MV_MID_Q4K_TILED_INSTANCE(1, 8, "kernel_core_moe_mv_mid_q4k_tiled_nr1")
CORE_MOE_MV_MID_Q4K_TILED_INSTANCE(2, 8, "kernel_core_moe_mv_mid_q4k_tiled")
CORE_MOE_MV_MID_Q4K_TILED_INSTANCE(1, 4, "kernel_core_moe_mv_mid_q4k_tiled_w4_nr1")
CORE_MOE_MV_MID_Q4K_TILED_INSTANCE(2, 4, "kernel_core_moe_mv_mid_q4k_tiled_w4")

template <uint NR, uint NJ>
static inline void core_moe_mv_down_q4k_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const float *mid, device float *part, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint row0, uint nb, uint group, uint l, uint shift, ushort tiisg) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float acc[NJ][NR];
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
#pragma unroll
        for (uint r = 0; r < NR; r++) acc[j][r] = 0.0f;
    }
    if (NJ <= 4u) {
        device const float *ms[NJ];
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            const uint pair = pairs[j];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            ms[j] = mid + out_pair * args.in_dim;
        }
        for (uint ib = 0u; ib < nb; ib++) {
            const uint yo = ib * 256u + group * 32u + l;
            float4 ya[NJ], yb[NJ];
#pragma unroll
            for (uint j = 0; j < NJ; j++) {
                ya[j] = *(device const float4 *)(ms[j] + yo);
                yb[j] = *(device const float4 *)(ms[j] + yo + 4u);
            }
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 144u;
                device const uchar *b = (device const uchar *)(down_base + off);
                const uint d2 = *(device const uint *)b;
                const uint3 sc(*(device const uint *)(b + 4u), *(device const uint *)(b + 8u), *(device const uint *)(b + 12u));
                const uint2 q2 = *(device const uint2 *)(b + 16u + (group >> 1) * 32u + l);
                const float d = (float)as_type<half>((ushort)(d2 & 0xFFFFu));
                const float dmin = (float)as_type<half>((ushort)(d2 >> 16));
                uint scale_i, min_i;
                core_q4k_scales_word(sc, group, scale_i, min_i);
                const float ds = d * (float)scale_i, dm = dmin * (float)min_i;
                const uint qx = q2.x >> shift, qy = q2.y >> shift;
                const float4 wa = fma(ds, float4(qx & 0xFu, (qx >> 8u) & 0xFu, (qx >> 16u) & 0xFu, (qx >> 24u) & 0xFu), -dm);
                const float4 wb = fma(ds, float4(qy & 0xFu, (qy >> 8u) & 0xFu, (qy >> 16u) & 0xFu, (qy >> 24u) & 0xFu), -dm);
#pragma unroll
                for (uint j = 0; j < NJ; j++) {
                    acc[j][r] = core_q4k_acc8(acc[j][r], wa, wb, ya[j], yb[j]);
                }
            }
        }
    } else {
        uint moff[NJ];
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            const uint pair = pairs[j];
            const uint out_pair = (pair / args.n_slots) * n_out + pair % args.n_slots;
            moff[j] = out_pair * args.in_dim;
        }
        for (uint ib = 0u; ib < nb; ib++) {
            const uint yo = ib * 256u + group * 32u + l;
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 144u;
                device const uchar *b = (device const uchar *)(down_base + off);
                const uint d2 = *(device const uint *)b;
                const uint3 sc(*(device const uint *)(b + 4u), *(device const uint *)(b + 8u), *(device const uint *)(b + 12u));
                const uint2 q2 = *(device const uint2 *)(b + 16u + (group >> 1) * 32u + l);
                const float d = (float)as_type<half>((ushort)(d2 & 0xFFFFu));
                const float dmin = (float)as_type<half>((ushort)(d2 >> 16));
                uint scale_i, min_i;
                core_q4k_scales_word(sc, group, scale_i, min_i);
                const float ds = d * (float)scale_i, dm = dmin * (float)min_i;
                const uint qx = q2.x >> shift, qy = q2.y >> shift;
                const float4 wa = fma(ds, float4(qx & 0xFu, (qx >> 8u) & 0xFu, (qx >> 16u) & 0xFu, (qx >> 24u) & 0xFu), -dm);
                const float4 wb = fma(ds, float4(qy & 0xFu, (qy >> 8u) & 0xFu, (qy >> 16u) & 0xFu, (qy >> 24u) & 0xFu), -dm);
#pragma unroll
                for (uint j = 0; j < NJ; j++) {
                    device const float *mj = mid + (uint64_t)moff[j] + yo;
                    const float4 ya = *(device const float4 *)mj;
                    const float4 yb = *(device const float4 *)(mj + 4u);
                    acc[j][r] = core_q4k_acc8(acc[j][r], wa, wb, ya, yb);
                }
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            const float v = simd_sum(acc[j][r]);
            const uint pair = pairs[j];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            if (tiisg == 0) part[out_pair * args.out_rows + row0 + r] = v;
        }
    }
}

template <uint NR, uint MAXW = 8u>
kernel void kernel_core_moe_mv_down_q4k_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = min(tile.z, MAXW);
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nb = args.in_dim / 256u;
    const uint group = tiisg / 4u, l = (tiisg % 4u) * 8u, shift = (group & 1u) * 4u;
    uint pairs[MAXW];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    if (MAXW <= 4u) {
        switch (count) {
        case 1u: core_moe_mv_down_q4k_pairs<NR, 1>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 2u: core_moe_mv_down_q4k_pairs<NR, 2>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 3u: core_moe_mv_down_q4k_pairs<NR, 3>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        default: core_moe_mv_down_q4k_pairs<NR, 4>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        }
    } else {
        switch (count) {
        case 1u: core_moe_mv_down_q4k_pairs<NR, 1>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 2u: core_moe_mv_down_q4k_pairs<NR, 2>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 3u: core_moe_mv_down_q4k_pairs<NR, 3>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 4u: core_moe_mv_down_q4k_pairs<NR, 4>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 5u: core_moe_mv_down_q4k_pairs<NR, 5>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 6u: core_moe_mv_down_q4k_pairs<NR, 6>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        case 7u: core_moe_mv_down_q4k_pairs<NR, 7>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        default: core_moe_mv_down_q4k_pairs<NR, 8>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, shift, tiisg); break;
        }
    }
}

template [[host_name("kernel_core_moe_mv_down_q4k_tiled")]]
kernel void kernel_core_moe_mv_down_q4k_tiled<2, 8>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_down_q4k_tiled_w4")]]
kernel void kernel_core_moe_mv_down_q4k_tiled<2, 4>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);

template <uint NR, uint NJ>
static inline void core_moe_mv_down_q6k_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const float *mid, device float *part, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint row0, uint nb, ushort tiisg) {
    constexpr uint kmask1 = 0x03u;
    constexpr uint kmask2 = 0x0Cu;
    constexpr uint kmask3 = 0x30u;
    constexpr uint kmask4 = 0xC0u;

    const short tid = tiisg / 2;
    const short ix = tiisg % 2;
    const short ip = tid / 8;
    const short il = tid % 8;
    const short l0 = 4 * il;
    const short is = 8 * ip + l0 / 16;
    const uint y_offset = (uint)(128 * ip + l0);
    const uint q_offset_l = (uint)(64 * ip + l0);
    const uint q_offset_h = (uint)(32 * ip + l0);

    device const float *ms[NJ];
#pragma unroll
    for (uint j = 0u; j < NJ; j++) {
        const uint pair = pairs[j];
        const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
        ms[j] = mid + out_pair * args.in_dim;
    }
    float acc[NJ][NR];
#pragma unroll
    for (uint j = 0u; j < NJ; j++) {
#pragma unroll
        for (uint r = 0u; r < NR; r++) acc[j][r] = 0.0f;
    }
    for (uint ib = (uint)ix; ib < nb; ib += 2u) {
        const uint boff = ib * 256u + y_offset;
        if (NJ <= 2u) {
            float4 y0[NJ], y1[NJ], y2[NJ], y3[NJ];
#pragma unroll
            for (uint j = 0u; j < NJ; j++) {
                device const float *y = ms[j] + boff;
                y0[j] = float4(*(device const packed_float4 *)(y + 0u));
                y1[j] = float4(*(device const packed_float4 *)(y + 32u));
                y2[j] = float4(*(device const packed_float4 *)(y + 64u));
                y3[j] = float4(*(device const packed_float4 *)(y + 96u));
            }
#pragma unroll
            for (uint r = 0u; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 210u;
                device const block_q6_K *xb = (device const block_q6_K *)(down_base + off);
                device const uchar *q1 = xb->ql + q_offset_l;
                device const uchar *q2 = q1 + 32u;
                device const uchar *qh = xb->qh + q_offset_h;
                device const char *sc = xb->scales + is;
                const float d = (float)xb->d;
                const float sc0 = (float)sc[0], sc2 = (float)sc[2], sc4 = (float)sc[4], sc6 = (float)sc[6];
                const uchar4 vq1 = uchar4(*(device const packed_uchar4 *)q1);
                const uchar4 vq2 = uchar4(*(device const packed_uchar4 *)q2);
                const uchar4 vqh = uchar4(*(device const packed_uchar4 *)qh);
                half4 w0, w1, w2, w3;
#pragma unroll
                for (short l = 0; l < 4; ++l) {
                    const uint h = (uint)vqh[l];
                    w0[l] = (half)((int)((vq1[l] & 0x0Fu) | ((h & kmask1) << 4u)) - 32);
                    w1[l] = (half)((int)((vq2[l] & 0x0Fu) | ((h & kmask2) << 2u)) - 32);
                    w2[l] = (half)((int)((vq1[l] >> 4u) | (h & kmask3)) - 32);
                    w3[l] = (half)((int)((vq2[l] >> 4u) | ((h & kmask4) >> 2u)) - 32);
                }
#pragma unroll
                for (uint j = 0u; j < NJ; j++) {
                    acc[j][r] = core_moe_q6_K_unpacked_acc(acc[j][r], d, sc0, sc2, sc4, sc6,
                                                           w0, w1, w2, w3, y0[j], y1[j], y2[j], y3[j]);
                }
            }
        } else {
#pragma unroll
            for (uint r = 0u; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 210u;
                device const block_q6_K *xb = (device const block_q6_K *)(down_base + off);
                device const uchar *q1 = xb->ql + q_offset_l;
                device const uchar *q2 = q1 + 32u;
                device const uchar *qh = xb->qh + q_offset_h;
                device const char *sc = xb->scales + is;
                const float d = (float)xb->d;
                const float sc0 = (float)sc[0], sc2 = (float)sc[2], sc4 = (float)sc[4], sc6 = (float)sc[6];
                const uchar4 vq1 = uchar4(*(device const packed_uchar4 *)q1);
                const uchar4 vq2 = uchar4(*(device const packed_uchar4 *)q2);
                const uchar4 vqh = uchar4(*(device const packed_uchar4 *)qh);
                half4 w0, w1, w2, w3;
#pragma unroll
                for (short l = 0; l < 4; ++l) {
                    const uint h = (uint)vqh[l];
                    w0[l] = (half)((int)((vq1[l] & 0x0Fu) | ((h & kmask1) << 4u)) - 32);
                    w1[l] = (half)((int)((vq2[l] & 0x0Fu) | ((h & kmask2) << 2u)) - 32);
                    w2[l] = (half)((int)((vq1[l] >> 4u) | (h & kmask3)) - 32);
                    w3[l] = (half)((int)((vq2[l] >> 4u) | ((h & kmask4) >> 2u)) - 32);
                }
#pragma unroll
                for (uint j = 0u; j < NJ; j++) {
                    device const float *y = ms[j] + boff;
                    const float4 y0 = float4(*(device const packed_float4 *)(y + 0u));
                    const float4 y1 = float4(*(device const packed_float4 *)(y + 32u));
                    const float4 y2 = float4(*(device const packed_float4 *)(y + 64u));
                    const float4 y3 = float4(*(device const packed_float4 *)(y + 96u));
                    acc[j][r] = core_moe_q6_K_unpacked_acc(acc[j][r], d, sc0, sc2, sc4, sc6,
                                                           w0, w1, w2, w3, y0, y1, y2, y3);
                }
            }
        }
    }
#pragma unroll
    for (uint r = 0u; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma unroll
        for (uint j = 0u; j < NJ; j++) {
            const float v = simd_sum(acc[j][r]);
            const uint pair = pairs[j];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            if (tiisg == 0) part[out_pair * args.out_rows + row0 + r] = v;
        }
    }
}

template <uint NR>
kernel void kernel_core_moe_mv_down_q6k_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nb = args.in_dim / 256u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    switch (count) {
    case 1u: core_moe_mv_down_q6k_pairs<NR, 1>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, tiisg); break;
    case 2u: core_moe_mv_down_q6k_pairs<NR, 2>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, tiisg); break;
    case 3u: core_moe_mv_down_q6k_pairs<NR, 3>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, tiisg); break;
    default: core_moe_mv_down_q6k_pairs<NR, 4>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, tiisg); break;
    }
}

template [[host_name("kernel_core_moe_mv_down_q6k_tiled")]]
kernel void kernel_core_moe_mv_down_q6k_tiled<2>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);

template <uint NR, uint NJ>
static inline void core_moe_mv_mid_mxfp4_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint row0, uint nb, uint ix, uint it, ushort tiisg) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float accg[NR][NJ], accu[NR][NJ];
#pragma unroll
    for (uint r = 0; r < NR; r++) {
#pragma unroll
        for (uint j = 0; j < NJ; j++) { accg[r][j] = 0.0f; accu[r][j] = 0.0f; }
    }
    if (NJ <= 4u) {
        device const float *xs[NJ];
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            xs[j] = x + (uint64_t)(pairs[j] / args.n_slots) * args.in_dim;
        }
        uint ib = ix;
        for (; ib + 12u < nb; ib += 16u) {
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 17u;
                device const uchar *g0 = (device const uchar *)(gate_base + off);
                device const uchar *g1 = g0 + 4u * 17u, *g2 = g0 + 8u * 17u, *g3 = g0 + 12u * 17u;
                device const uchar *u0 = (device const uchar *)(up_base + off);
                device const uchar *u1 = u0 + 4u * 17u, *u2 = u0 + 8u * 17u, *u3 = u0 + 12u * 17u;
                const uchar eg0 = g0[0], eg1 = g1[0], eg2 = g2[0], eg3 = g3[0];
                const uint pg0 = g0[1 + it * 2u], qg0 = g0[2 + it * 2u];
                const uint pg1 = g1[1 + it * 2u], qg1 = g1[2 + it * 2u];
                const uint pg2 = g2[1 + it * 2u], qg2 = g2[2 + it * 2u];
                const uint pg3 = g3[1 + it * 2u], qg3 = g3[2 + it * 2u];
                const uchar eu0 = u0[0], eu1 = u1[0], eu2 = u2[0], eu3 = u3[0];
                const uint pu0 = u0[1 + it * 2u], qu0 = u0[2 + it * 2u];
                const uint pu1 = u1[1 + it * 2u], qu1 = u1[2 + it * 2u];
                const uint pu2 = u2[1 + it * 2u], qu2 = u2[2 + it * 2u];
                const uint pu3 = u3[1 + it * 2u], qu3 = u3[2 + it * 2u];
#pragma unroll
                for (uint j = 0; j < NJ; j++) {
                    device const float *y0 = xs[j] + ib * 32u + it * 2u;
                    device const float *y1 = y0 + 128u, *y2 = y0 + 256u, *y3 = y0 + 384u;
                    const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
                    const float y1a = y1[0], y1b = y1[1], y1c = y1[16], y1d = y1[17];
                    const float y2a = y2[0], y2b = y2[1], y2c = y2[16], y2d = y2[17];
                    const float y3a = y3[0], y3b = y3[1], y3c = y3[16], y3d = y3[17];
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accg[r][j], eg0, pg0, qg0, y0a, y0b, y0c, y0d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accg[r][j], eg1, pg1, qg1, y1a, y1b, y1c, y1d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accg[r][j], eg2, pg2, qg2, y2a, y2b, y2c, y2d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accg[r][j], eg3, pg3, qg3, y3a, y3b, y3c, y3d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accu[r][j], eu0, pu0, qu0, y0a, y0b, y0c, y0d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accu[r][j], eu1, pu1, qu1, y1a, y1b, y1c, y1d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accu[r][j], eu2, pu2, qu2, y2a, y2b, y2c, y2d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accu[r][j], eu3, pu3, qu3, y3a, y3b, y3c, y3d);
                }
            }
        }
        for (; ib < nb; ib += 4u) {
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 17u;
                device const uchar *g0 = (device const uchar *)(gate_base + off);
                device const uchar *u0 = (device const uchar *)(up_base + off);
                const uchar eg0 = g0[0], eu0 = u0[0];
                const uint pg0 = g0[1 + it * 2u], qg0 = g0[2 + it * 2u];
                const uint pu0 = u0[1 + it * 2u], qu0 = u0[2 + it * 2u];
#pragma unroll
                for (uint j = 0; j < NJ; j++) {
                    device const float *y0 = xs[j] + ib * 32u + it * 2u;
                    const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accg[r][j], eg0, pg0, qg0, y0a, y0b, y0c, y0d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accu[r][j], eu0, pu0, qu0, y0a, y0b, y0c, y0d);
                }
            }
        }
    } else {
        uint xoff[NJ];
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            xoff[j] = (pairs[j] / args.n_slots) * args.in_dim;
        }
        uint ib = ix;
        for (; ib + 4u < nb; ib += 8u) {
            const uint yoff = ib * 32u + it * 2u;
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 17u;
                device const uchar *g0 = (device const uchar *)(gate_base + off);
                device const uchar *g1 = g0 + 4u * 17u;
                device const uchar *u0 = (device const uchar *)(up_base + off);
                device const uchar *u1 = u0 + 4u * 17u;
                const uchar eg0 = g0[0], eg1 = g1[0];
                const uint pg0 = g0[1 + it * 2u], qg0 = g0[2 + it * 2u];
                const uint pg1 = g1[1 + it * 2u], qg1 = g1[2 + it * 2u];
                const uchar eu0 = u0[0], eu1 = u1[0];
                const uint pu0 = u0[1 + it * 2u], qu0 = u0[2 + it * 2u];
                const uint pu1 = u1[1 + it * 2u], qu1 = u1[2 + it * 2u];
#pragma unroll
                for (uint j = 0; j < NJ; j++) {
                    device const float *y0 = x + (uint64_t)xoff[j] + yoff;
                    device const float *y1 = y0 + 128u;
                    const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
                    const float y1a = y1[0], y1b = y1[1], y1c = y1[16], y1d = y1[17];
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accg[r][j], eg0, pg0, qg0, y0a, y0b, y0c, y0d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accg[r][j], eg1, pg1, qg1, y1a, y1b, y1c, y1d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accu[r][j], eu0, pu0, qu0, y0a, y0b, y0c, y0d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accu[r][j], eu1, pu1, qu1, y1a, y1b, y1c, y1d);
                }
            }
        }
        for (; ib < nb; ib += 4u) {
            const uint yoff = ib * 32u + it * 2u;
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 17u;
                device const uchar *g0 = (device const uchar *)(gate_base + off);
                device const uchar *u0 = (device const uchar *)(up_base + off);
                const uchar eg0 = g0[0], eu0 = u0[0];
                const uint pg0 = g0[1 + it * 2u], qg0 = g0[2 + it * 2u];
                const uint pu0 = u0[1 + it * 2u], qu0 = u0[2 + it * 2u];
#pragma unroll
                for (uint j = 0; j < NJ; j++) {
                    device const float *y0 = x + (uint64_t)xoff[j] + yoff;
                    const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accg[r][j], eg0, pg0, qg0, y0a, y0b, y0c, y0d);
                    CORE_MOE_MV_MXFP4_PF_ACC_TO(accu[r][j], eu0, pu0, qu0, y0a, y0b, y0c, y0d);
                }
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            const float g = simd_sum(accg[r][j]);
            const float u = simd_sum(accu[r][j]);
            const uint pair = pairs[j];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            if (tiisg == 0) mid[out_pair * args.out_rows + row0 + r] = core_moe_mv_swiglu(g, u, args.swiglu_clamp);
        }
    }
}

template <uint NR, uint MAXW>
kernel void kernel_core_moe_mv_mid_mxfp4_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base,
        device const char *up_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *x,
        device float *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = min(tile.z, MAXW);
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint ix = tiisg / 8u, it = tiisg % 8u, nb = args.in_dim / 32u;
    uint pairs[MAXW];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    if (MAXW <= 4u) {
        switch (count) {
        case 1u: core_moe_mv_mid_mxfp4_pairs<NR, 1>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        case 2u: core_moe_mv_mid_mxfp4_pairs<NR, 2>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        case 3u: core_moe_mv_mid_mxfp4_pairs<NR, 3>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        default: core_moe_mv_mid_mxfp4_pairs<NR, 4>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        }
        return;
    }
    switch (count) {
    case 1u: core_moe_mv_mid_mxfp4_pairs<NR, 1>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 2u: core_moe_mv_mid_mxfp4_pairs<NR, 2>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 3u: core_moe_mv_mid_mxfp4_pairs<NR, 3>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 4u: core_moe_mv_mid_mxfp4_pairs<NR, 4>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 5u: core_moe_mv_mid_mxfp4_pairs<NR, 5>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 6u: core_moe_mv_mid_mxfp4_pairs<NR, 6>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 7u: core_moe_mv_mid_mxfp4_pairs<NR, 7>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    default: core_moe_mv_mid_mxfp4_pairs<NR, 8>(args, gate_base, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    }
}

#define CORE_MOE_MV_MID_MXFP4_TILED_INSTANCE(NR_, MAXW_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_mid_mxfp4_tiled<NR_, MAXW_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const uint *, device const uint4 *, \
        device const float *, device float *, uint3, ushort3, ushort, ushort);
CORE_MOE_MV_MID_MXFP4_TILED_INSTANCE(1, 8, "kernel_core_moe_mv_mid_mxfp4_tiled_nr1")
CORE_MOE_MV_MID_MXFP4_TILED_INSTANCE(2, 8, "kernel_core_moe_mv_mid_mxfp4_tiled")
CORE_MOE_MV_MID_MXFP4_TILED_INSTANCE(1, 4, "kernel_core_moe_mv_mid_mxfp4_tiled_w4_nr1")
CORE_MOE_MV_MID_MXFP4_TILED_INSTANCE(2, 4, "kernel_core_moe_mv_mid_mxfp4_tiled_w4")

template <uint NR, uint NJ>
static inline void core_moe_mv_mid_relu2_mxfp4_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *up_base,
        device const float *x, device float *mid, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint row0, uint nb, uint ix, uint it, ushort tiisg) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float acc[NR][NJ];
#pragma unroll
    for (uint r = 0; r < NR; r++) {
#pragma unroll
        for (uint j = 0; j < NJ; j++) acc[r][j] = 0.0f;
    }
    device const float *xs[NJ];
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
        xs[j] = x + (uint64_t)(pairs[j] / args.n_slots) * args.in_dim;
    }
    uint ib = ix;
    if (NJ <= 4u) {
        for (; ib + 8u < nb; ib += 16u) {
            const uint yoff = ib * 32u + it * 4u;
            float4 y0a[NJ], y0b[NJ], y1a[NJ], y1b[NJ];
#pragma unroll
            for (uint j = 0; j < NJ; j++) {
                device const float *yp = xs[j] + yoff;
                y0a[j] = *(device const float4 *)(yp);
                y0b[j] = *(device const float4 *)(yp + 16u);
                y1a[j] = *(device const float4 *)(yp + 256u);
                y1b[j] = *(device const float4 *)(yp + 272u);
            }
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= args.out_rows) break;
                device const uchar *b0 = (device const uchar *)(up_base + ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 17u);
                device const uchar *b1 = b0 + 8u * 17u;
                const float d0 = ds4_metal_e8m0_to_f32(b0[0]);
                const float d1 = ds4_metal_e8m0_to_f32(b1[0]);
                const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
                const uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1 + 1u + it * 4u));
                const float4 w0a = core_mxfp4_lut4(q0 & 15u), w0b = core_mxfp4_lut4(q0 >> 4u);
                const float4 w1a = core_mxfp4_lut4(q1 & 15u), w1b = core_mxfp4_lut4(q1 >> 4u);
#pragma unroll
                for (uint j = 0; j < NJ; j++) {
                    acc[r][j] = fma(d0, dot(y0a[j], w0a) + dot(y0b[j], w0b), acc[r][j]);
                    acc[r][j] = fma(d1, dot(y1a[j], w1a) + dot(y1b[j], w1b), acc[r][j]);
                }
            }
        }
    }
    for (; ib < nb; ib += 8u) {
        const uint yoff = ib * 32u + it * 4u;
#pragma unroll
        for (uint r = 0; r < NR; r++) {
            if (row0 + r >= args.out_rows) break;
            device const uchar *b0 = (device const uchar *)(up_base + ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 17u);
            const float d0 = ds4_metal_e8m0_to_f32(b0[0]);
            const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0 + 1u + it * 4u));
            const float4 w0a = core_mxfp4_lut4(q0 & 15u);
            const float4 w0b = core_mxfp4_lut4(q0 >> 4u);
#pragma unroll
            for (uint j = 0; j < NJ; j++) {
                device const float *yp = xs[j] + yoff;
                acc[r][j] = fma(d0, dot(*(device const float4 *)(yp), w0a) + dot(*(device const float4 *)(yp + 16u), w0b), acc[r][j]);
            }
        }
    }
    const float limit = args.swiglu_clamp;
#pragma unroll
    for (uint r = 0; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            const float u = simd_sum(acc[r][j]);
            const uint pair = pairs[j];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            if (tiisg == 0) {
                const float t = limit * tanh(u / limit);
                const float relu = t > 0.0f ? t : 0.0f;
                mid[out_pair * args.out_rows + row0 + r] = relu * relu;
            }
        }
    }
}

template <uint NR, uint MAXW>
kernel void kernel_core_moe_mv_mid_relu2_mxfp4_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *up_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *x,
        device float *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = min(tile.z, MAXW);
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint ix = (uint)tiisg >> 2u, it = (uint)tiisg & 3u, nb = args.in_dim / 32u;
    uint pairs[MAXW];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    if (MAXW <= 4u) {
        switch (count) {
        case 1u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 1>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        case 2u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 2>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        case 3u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 3>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        default: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 4>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        }
        return;
    }
    switch (count) {
    case 1u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 1>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 2u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 2>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 3u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 3>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 4u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 4>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 5u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 5>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 6u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 6>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 7u: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 7>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    default: core_moe_mv_mid_relu2_mxfp4_pairs<NR, 8>(args, up_base, x, mid, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    }
}

#define CORE_MOE_MV_MID_RELU2_MXFP4_TILED_INSTANCE(NR_, MAXW_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_mid_relu2_mxfp4_tiled<NR_, MAXW_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const uint *, device const uint4 *, \
        device const float *, device float *, uint3, ushort3, ushort, ushort);
CORE_MOE_MV_MID_RELU2_MXFP4_TILED_INSTANCE(1, 8, "kernel_core_moe_mv_mid_relu2_mxfp4_tiled_nr1")
CORE_MOE_MV_MID_RELU2_MXFP4_TILED_INSTANCE(2, 8, "kernel_core_moe_mv_mid_relu2_mxfp4_tiled")
CORE_MOE_MV_MID_RELU2_MXFP4_TILED_INSTANCE(1, 4, "kernel_core_moe_mv_mid_relu2_mxfp4_tiled_w4_nr1")
CORE_MOE_MV_MID_RELU2_MXFP4_TILED_INSTANCE(2, 4, "kernel_core_moe_mv_mid_relu2_mxfp4_tiled_w4")

template <uint MAXW>
kernel void kernel_core_moe_mv_down_mxfp4_tiled_t(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = min(tile.z, MAXW);
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint ix = (uint)tiisg >> 2u, it = (uint)tiisg & 3u, nb = args.in_dim / 32u;
    uint pairs[MAXW];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    if (MAXW <= 4u) {
        switch (count) {
        case 1u: core_moe_mv_down_mxfp4_pairs<1, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        case 2u: core_moe_mv_down_mxfp4_pairs<2, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        case 3u: core_moe_mv_down_mxfp4_pairs<3, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        default: core_moe_mv_down_mxfp4_pairs<4, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
        }
        return;
    }
    switch (count) {
    case 1u: core_moe_mv_down_mxfp4_pairs<1, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 2u: core_moe_mv_down_mxfp4_pairs<2, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 3u: core_moe_mv_down_mxfp4_pairs<3, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 4u: core_moe_mv_down_mxfp4_pairs<4, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 5u: core_moe_mv_down_mxfp4_pairs<5, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 6u: core_moe_mv_down_mxfp4_pairs<6, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    case 7u: core_moe_mv_down_mxfp4_pairs<7, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    default: core_moe_mv_down_mxfp4_pairs<8, true>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, ix, it, tiisg); break;
    }
}

template [[host_name("kernel_core_moe_mv_down_mxfp4_tiled")]]
kernel void kernel_core_moe_mv_down_mxfp4_tiled_t<8>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_down_mxfp4_tiled_w4")]]
kernel void kernel_core_moe_mv_down_mxfp4_tiled_t<4>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);

template <uint NJ>
static inline void core_iq2xxs_vec4_acc8(threadgroup const half4 *sgrid4, threadgroup const half4 *ssign4,
                                         device const uchar *blk, uint ib32, uint j_lane,
                                         thread const float4 ya[NJ], thread const float4 yb[NJ],
                                         thread float acc[NJ]) {
    const float d = (float)(*(device const half *)blk);
    const uint2 aux = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(blk + 2u + 8u * ib32)));
    const uint aux_g = aux.x;
    const uint aux_s = aux.y;
    const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
    const uint gi = ((aux_g >> (8u * j_lane)) & 0xFFu) * 2u;
    const uint si = ((aux_s >> (7u * j_lane)) & 127u) * 2u;
    const float4 w0 = float4(sgrid4[gi] * ssign4[si]);
    const float4 w1 = float4(sgrid4[gi + 1u] * ssign4[si + 1u]);
#pragma unroll
    for (uint k = 0; k < NJ; k++) {
        acc[k] = fma(dl, dot(w0, ya[k]) + dot(w1, yb[k]), acc[k]);
    }
}

template <uint NJ>
static inline void core_iq2xxs_vec4_acc32(threadgroup const half4 *sgrid4, threadgroup const half4 *ssign4,
                                          device const uchar *blk, uint sub_ib,
                                          device const float *const xs[NJ], uint yoff,
                                          thread float acc[NJ]) {
    const float d = (float)(*(device const half *)blk);
    const uint2 aux = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(blk + 2u + 8u * sub_ib)));
    const uint aux_g = aux.x;
    const uint aux_s = aux.y;
    const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
    float part[NJ];
#pragma unroll
    for (uint k = 0; k < NJ; k++) part[k] = 0.0f;
#pragma unroll
    for (uint l = 0; l < 4u; l++) {
        const uint gi = ((aux_g >> (8u * l)) & 0xFFu) * 2u;
        const uint si = ((aux_s >> (7u * l)) & 127u) * 2u;
        const float4 w0 = float4(sgrid4[gi] * ssign4[si]);
        const float4 w1 = float4(sgrid4[gi + 1u] * ssign4[si + 1u]);
        const uint ylo = yoff + l * 8u;
#pragma unroll
        for (uint k = 0; k < NJ; k++) {
            device const float4 *yp = (device const float4 *)(xs[k] + ylo);
            part[k] += dot(w0, yp[0]) + dot(w1, yp[1]);
        }
    }
#pragma unroll
    for (uint k = 0; k < NJ; k++) acc[k] += dl * part[k];
}

template <uint NR, uint NJ>
static inline void core_moe_mv_mid_iq2xxs_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        threadgroup const half4 *sgrid4, threadgroup const half4 *ssign4,
        device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint r0, uint nb32, ushort tiisg) {
    device const float *xs[NJ];
#pragma unroll
    for (uint k = 0; k < NJ; k++) xs[k] = x + (uint64_t)(pairs[k] / args.n_slots) * args.in_dim;
    float accg[NR][NJ], accu[NR][NJ];
#pragma unroll
    for (uint r = 0; r < NR; r++) {
#pragma unroll
        for (uint k = 0; k < NJ; k++) { accg[r][k] = 0.0f; accu[r][k] = 0.0f; }
    }
    for (uint ib32 = (uint)tiisg; ib32 < nb32; ib32 += 32u) {
        const uint ibl = ib32 >> 3u, sub_ib = ib32 & 7u;
        const uint yoff = ib32 * 32u;
        float dlg[NR], dlu[NR];
        uint2 auxg[NR], auxu[NR];
        float pg[NR][NJ], pu[NR][NJ];
#pragma unroll
        for (uint r = 0; r < NR; r++) {
            if (r0 + r >= args.out_rows) break;
            const uint64_t off = ebase + (uint64_t)(r0 + r) * args.row_bytes + (uint64_t)ibl * 66u;
            device const uchar *bg = (device const uchar *)(gate_base + off);
            device const uchar *bu = (device const uchar *)(up_base + off);
            auxg[r] = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bg + 2u + 8u * sub_ib)));
            auxu[r] = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bu + 2u + 8u * sub_ib)));
            dlg[r] = (float)(*(device const half *)bg) * (0.5f + (float)(auxg[r].y >> 28)) * 0.25f;
            dlu[r] = (float)(*(device const half *)bu) * (0.5f + (float)(auxu[r].y >> 28)) * 0.25f;
#pragma unroll
            for (uint k = 0; k < NJ; k++) { pg[r][k] = 0.0f; pu[r][k] = 0.0f; }
        }
#pragma unroll
        for (uint l = 0u; l < 4u; l++) {
            const uint ylo = yoff + l * 8u;
            float4 ya[NJ], yb[NJ];
#pragma unroll
            for (uint k = 0; k < NJ; k++) {
                device const float4 *yp = (device const float4 *)(xs[k] + ylo);
                ya[k] = yp[0];
                yb[k] = yp[1];
            }
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (r0 + r >= args.out_rows) break;
                const uint gig = ((auxg[r].x >> (8u * l)) & 0xFFu) * 2u;
                const uint sig = ((auxg[r].y >> (7u * l)) & 127u) * 2u;
                const float4 wg0 = float4(sgrid4[gig] * ssign4[sig]);
                const float4 wg1 = float4(sgrid4[gig + 1u] * ssign4[sig + 1u]);
                const uint giu = ((auxu[r].x >> (8u * l)) & 0xFFu) * 2u;
                const uint siu = ((auxu[r].y >> (7u * l)) & 127u) * 2u;
                const float4 wu0 = float4(sgrid4[giu] * ssign4[siu]);
                const float4 wu1 = float4(sgrid4[giu + 1u] * ssign4[siu + 1u]);
#pragma unroll
                for (uint k = 0; k < NJ; k++) {
                    pg[r][k] += dot(wg0, ya[k]) + dot(wg1, yb[k]);
                    pu[r][k] += dot(wu0, ya[k]) + dot(wu1, yb[k]);
                }
            }
        }
#pragma unroll
        for (uint r = 0; r < NR; r++) {
            if (r0 + r >= args.out_rows) break;
#pragma unroll
            for (uint k = 0; k < NJ; k++) {
                accg[r][k] += dlg[r] * pg[r][k];
                accu[r][k] += dlu[r] * pu[r][k];
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < NR; r++) {
        if (r0 + r >= args.out_rows) break;
#pragma unroll
        for (uint k = 0; k < NJ; k++) {
            const float g = simd_sum(accg[r][k]);
            const float u = simd_sum(accu[r][k]);
            const uint pair = pairs[k];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            if (tiisg == 0) mid[out_pair * args.out_rows + r0 + r] = core_moe_mv_swiglu(g, u, args.swiglu_clamp);
        }
    }
}

template <uint NR>
kernel void kernel_core_moe_mv_mid_iq2xxs_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base,
        device const char *up_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *x,
        device float *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 sgrid4[512];
    threadgroup half4 ssign4[256];
    core_iq2xxs_vec4_tables(sgrid4, ssign4, tiitg, ntg.x);
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (r0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nb32 = args.in_dim / 32u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    switch (count) {
    case 1u: core_moe_mv_mid_iq2xxs_pairs<NR, 1>(args, sgrid4, ssign4, gate_base, up_base, x, mid, pairs, n_out, ebase, r0, nb32, tiisg); break;
    case 2u: core_moe_mv_mid_iq2xxs_pairs<NR, 2>(args, sgrid4, ssign4, gate_base, up_base, x, mid, pairs, n_out, ebase, r0, nb32, tiisg); break;
    case 3u: core_moe_mv_mid_iq2xxs_pairs<NR, 3>(args, sgrid4, ssign4, gate_base, up_base, x, mid, pairs, n_out, ebase, r0, nb32, tiisg); break;
    default: core_moe_mv_mid_iq2xxs_pairs<NR, 4>(args, sgrid4, ssign4, gate_base, up_base, x, mid, pairs, n_out, ebase, r0, nb32, tiisg); break;
    }
}

#define CORE_MOE_MV_MID_IQ2XXS_TILED_INSTANCE(NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_mid_iq2xxs_tiled<NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const uint *, device const uint4 *, \
        device const float *, device float *, uint3, ushort3, ushort, ushort, ushort);
CORE_MOE_MV_MID_IQ2XXS_TILED_INSTANCE(1, "kernel_core_moe_mv_mid_iq2xxs_tiled")
CORE_MOE_MV_MID_IQ2XXS_TILED_INSTANCE(2, "kernel_core_moe_mv_mid_iq2xxs_tiled_nr2")
CORE_MOE_MV_MID_IQ2XXS_TILED_INSTANCE(4, "kernel_core_moe_mv_mid_iq2xxs_tiled_nr4")

static inline void core_iq2xxs_hgrid_tables(threadgroup half *sgrid, threadgroup uchar *ssigns,
                                            ushort tid, ushort nthreads) {
    for (uint e = tid; e < 256u; e += nthreads) {
        const ulong gv = ds4_metal_iq2xxs_grid[e];
        for (uint j = 0u; j < 8u; j++) sgrid[e * 8u + j] = (half)(float)((gv >> (8u * j)) & 0xFFu);
    }
    for (uint i = tid; i < 128u; i += nthreads) ssigns[i] = ds4_metal_ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static __attribute__((noinline)) void core_iq2xxs_pair_dot32(
        threadgroup const half *sgrid, threadgroup const uchar *ssigns,
        device const float *yk, uint aux_gg, uint aux_sg, uint aux_gu, uint aux_su,
        float dg, float du, thread float &sumg, thread float &sumu) {
    float yl[32];
    for (short i = 0; i < 32; ++i) yl[i] = yk[i];
    float sg = 0;
    float su = 0;
    for (short l = 0; l < 4; ++l) {
        const threadgroup half *gridg = sgrid + 8 * ((aux_gg >> (8 * l)) & 0xFFu);
        const threadgroup half *gridu = sgrid + 8 * ((aux_gu >> (8 * l)) & 0xFFu);
        const uint8_t signg = ssigns[(aux_sg >> (7 * l)) & 127u];
        const uint8_t signu = ssigns[(aux_su >> (7 * l)) & 127u];
        for (short j = 0; j < 8; ++j) {
            const float v = yl[8 * l + j];
            sg += v * (float)gridg[j] * (signg & ds4_metal_kmask_iq2xs[j] ? -1.f : 1.f);
            su += v * (float)gridu[j] * (signu & ds4_metal_kmask_iq2xs[j] ? -1.f : 1.f);
        }
    }
    sumg += dg * sg;
    sumu += du * su;
}

template <uint NR, uint NJ>
static inline void core_moe_mv_mid_iq2xxs_weighted_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        threadgroup const half *sgrid, threadgroup const uchar *ssigns,
        device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid, device const float *weights, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint r0, uint nb32, ushort tiisg) {
    device const float *xs[NJ];
#pragma unroll
    for (uint k = 0; k < NJ; k++) xs[k] = x + (uint64_t)(pairs[k] / args.n_slots) * args.in_dim;
    float sumg[NR][NJ], sumu[NR][NJ];
#pragma unroll
    for (uint r = 0; r < NR; r++) {
#pragma unroll
        for (uint k = 0; k < NJ; k++) { sumg[r][k] = 0.0f; sumu[r][k] = 0.0f; }
    }
    for (uint ib32 = (uint)tiisg; ib32 < nb32; ib32 += 32u) {
        const uint ibl = ib32 / 8u, ib = ib32 % 8u;
#pragma unroll
        for (uint r = 0; r < NR; r++) {
            if (r0 + r >= args.out_rows) break;
            const uint64_t off = ebase + (uint64_t)(r0 + r) * args.row_bytes + (uint64_t)ibl * 66u;
            device const uchar *blkg = (device const uchar *)(gate_base + off);
            device const uchar *blku = (device const uchar *)(up_base + off);
            const ushort4 qvg = ushort4(*(device const packed_ushort4 *)(blkg + 2u + 8u * ib));
            const ushort4 qvu = ushort4(*(device const packed_ushort4 *)(blku + 2u + 8u * ib));
            const uint aux_gg = (uint)qvg.x | ((uint)qvg.y << 16);
            const uint aux_sg = (uint)qvg.z | ((uint)qvg.w << 16);
            const uint aux_gu = (uint)qvu.x | ((uint)qvu.y << 16);
            const uint aux_su = (uint)qvu.z | ((uint)qvu.w << 16);
            const float dg = (float)(*(device const half *)blkg) * (0.5f + (float)(aux_sg >> 28));
            const float du = (float)(*(device const half *)blku) * (0.5f + (float)(aux_su >> 28));
            for (uint k = 0; k < NJ; k++) {
                core_iq2xxs_pair_dot32(sgrid, ssigns, xs[k] + ib32 * 32u,
                                       aux_gg, aux_sg, aux_gu, aux_su, dg, du, sumg[r][k], sumu[r][k]);
            }
        }
    }
    const float c = args.swiglu_clamp;
    float rws[NJ];
#pragma unroll
    for (uint k = 0; k < NJ; k++) rws[k] = weights[pairs[k]];
#pragma unroll
    for (uint r = 0; r < NR; r++) {
        if (r0 + r >= args.out_rows) break;
#pragma unroll
        for (uint k = 0; k < NJ; k++) {
            const float gate = simd_sum(sumg[r][k]) * 0.25f;
            const float up = simd_sum(sumu[r][k]) * 0.25f;
            if (tiisg == 0) {
                float g = gate, u = up;
                if (c > 1.0e-6f) {
                    g = min(g, c);
                    u = clamp(u, -c, c);
                }
                const float silu = g / (1.0f + exp(-g));
                const uint pair = pairs[k];
                const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
                mid[out_pair * args.out_rows + r0 + r] = silu * u * rws[k];
            }
        }
    }
}

template <uint NR>
kernel void kernel_core_moe_mv_mid_iq2xxs_weighted_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *gate_base,
        device const char *up_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *x,
        device float *mid,
        device const float *weights,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sgrid[256 * 8];
    threadgroup uchar ssigns[128];
    core_iq2xxs_hgrid_tables(sgrid, ssigns, tiitg, ntg.x);
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (r0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nb32 = args.in_dim / 32u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    switch (count) {
    case 1u: core_moe_mv_mid_iq2xxs_weighted_pairs<NR, 1>(args, sgrid, ssigns, gate_base, up_base, x, mid, weights, pairs, n_out, ebase, r0, nb32, tiisg); break;
    case 2u: core_moe_mv_mid_iq2xxs_weighted_pairs<NR, 2>(args, sgrid, ssigns, gate_base, up_base, x, mid, weights, pairs, n_out, ebase, r0, nb32, tiisg); break;
    case 3u: core_moe_mv_mid_iq2xxs_weighted_pairs<NR, 3>(args, sgrid, ssigns, gate_base, up_base, x, mid, weights, pairs, n_out, ebase, r0, nb32, tiisg); break;
    default: core_moe_mv_mid_iq2xxs_weighted_pairs<NR, 4>(args, sgrid, ssigns, gate_base, up_base, x, mid, weights, pairs, n_out, ebase, r0, nb32, tiisg); break;
    }
}

#define CORE_MOE_MV_MID_IQ2XXS_WEIGHTED_TILED_INSTANCE(NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_mid_iq2xxs_weighted_tiled<NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const char *, device const uint *, device const uint4 *, \
        device const float *, device float *, device const float *, uint3, ushort3, ushort, ushort, ushort);
CORE_MOE_MV_MID_IQ2XXS_WEIGHTED_TILED_INSTANCE(1, "kernel_core_moe_mv_mid_iq2xxs_weighted_tiled")
CORE_MOE_MV_MID_IQ2XXS_WEIGHTED_TILED_INSTANCE(2, "kernel_core_moe_mv_mid_iq2xxs_weighted_tiled_nr2")
CORE_MOE_MV_MID_IQ2XXS_WEIGHTED_TILED_INSTANCE(4, "kernel_core_moe_mv_mid_iq2xxs_weighted_tiled_nr4")

template <uint NR, uint NJ>
static inline void core_moe_mv_down_iq2xxs_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        threadgroup const half4 *sgrid4, threadgroup const half4 *ssign4,
        device const char *down_base,
        device const float *mid, device float *part, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint r0, uint nb32, ushort tiisg) {
    device const float *ms[NJ];
#pragma unroll
    for (uint k = 0; k < NJ; k++) {
        const uint pair = pairs[k];
        const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
        ms[k] = mid + out_pair * args.in_dim;
    }
    float acc[NR][NJ];
#pragma unroll
    for (uint r = 0; r < NR; r++) {
#pragma unroll
        for (uint k = 0; k < NJ; k++) acc[r][k] = 0.0f;
    }
    for (uint ib32 = (uint)tiisg; ib32 < nb32; ib32 += 32u) {
        const uint ibl = ib32 >> 3u, sub_ib = ib32 & 7u;
        const uint yoff = ib32 * 32u;
        float dl[NR];
        uint2 aux[NR];
        float p[NR][NJ];
#pragma unroll
        for (uint r = 0; r < NR; r++) {
            if (r0 + r >= args.out_rows) break;
            const uint64_t off = ebase + (uint64_t)(r0 + r) * args.row_bytes + (uint64_t)ibl * 66u;
            device const uchar *b = (device const uchar *)(down_base + off);
            aux[r] = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(b + 2u + 8u * sub_ib)));
            dl[r] = (float)(*(device const half *)b) * (0.5f + (float)(aux[r].y >> 28)) * 0.25f;
#pragma unroll
            for (uint k = 0; k < NJ; k++) p[r][k] = 0.0f;
        }
#pragma unroll
        for (uint l = 0u; l < 4u; l++) {
            const uint ylo = yoff + l * 8u;
            float4 ya[NJ], yb[NJ];
#pragma unroll
            for (uint k = 0; k < NJ; k++) {
                device const float4 *yp = (device const float4 *)(ms[k] + ylo);
                ya[k] = yp[0];
                yb[k] = yp[1];
            }
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                if (r0 + r >= args.out_rows) break;
                const uint gi = ((aux[r].x >> (8u * l)) & 0xFFu) * 2u;
                const uint si = ((aux[r].y >> (7u * l)) & 127u) * 2u;
                const float4 w0 = float4(sgrid4[gi] * ssign4[si]);
                const float4 w1 = float4(sgrid4[gi + 1u] * ssign4[si + 1u]);
#pragma unroll
                for (uint k = 0; k < NJ; k++) {
                    p[r][k] += dot(w0, ya[k]) + dot(w1, yb[k]);
                }
            }
        }
#pragma unroll
        for (uint r = 0; r < NR; r++) {
            if (r0 + r >= args.out_rows) break;
#pragma unroll
            for (uint k = 0; k < NJ; k++) acc[r][k] += dl[r] * p[r][k];
        }
    }
#pragma unroll
    for (uint r = 0; r < NR; r++) {
        if (r0 + r >= args.out_rows) break;
#pragma unroll
        for (uint k = 0; k < NJ; k++) {
            const float v = simd_sum(acc[r][k]);
            const uint pair = pairs[k];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            if (tiisg == 0) part[out_pair * args.out_rows + r0 + r] = v;
        }
    }
}

template <uint NR>
kernel void kernel_core_moe_mv_down_iq2xxs_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 sgrid4[512];
    threadgroup half4 ssign4[256];
    core_iq2xxs_vec4_tables(sgrid4, ssign4, tiitg, ntg.x);
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (r0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nb32 = args.in_dim / 32u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    switch (count) {
    case 1u: core_moe_mv_down_iq2xxs_pairs<NR, 1>(args, sgrid4, ssign4, down_base, mid, part, pairs, n_out, ebase, r0, nb32, tiisg); break;
    case 2u: core_moe_mv_down_iq2xxs_pairs<NR, 2>(args, sgrid4, ssign4, down_base, mid, part, pairs, n_out, ebase, r0, nb32, tiisg); break;
    case 3u: core_moe_mv_down_iq2xxs_pairs<NR, 3>(args, sgrid4, ssign4, down_base, mid, part, pairs, n_out, ebase, r0, nb32, tiisg); break;
    default: core_moe_mv_down_iq2xxs_pairs<NR, 4>(args, sgrid4, ssign4, down_base, mid, part, pairs, n_out, ebase, r0, nb32, tiisg); break;
    }
}

#define CORE_MOE_MV_DOWN_IQ2XXS_TILED_INSTANCE(NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_core_moe_mv_down_iq2xxs_tiled<NR_>(constant ds4_metal_args_core_moe_mv &, \
        device const char *, device const uint *, device const uint4 *, \
        device const float *, device float *, uint3, ushort3, ushort, ushort, ushort);
CORE_MOE_MV_DOWN_IQ2XXS_TILED_INSTANCE(1, "kernel_core_moe_mv_down_iq2xxs_tiled")
CORE_MOE_MV_DOWN_IQ2XXS_TILED_INSTANCE(2, "kernel_core_moe_mv_down_iq2xxs_tiled_nr2")
CORE_MOE_MV_DOWN_IQ2XXS_TILED_INSTANCE(4, "kernel_core_moe_mv_down_iq2xxs_tiled_nr4")

template <uint NR, uint NJ>
static inline void core_moe_mv_down_q2k_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const float *mid, device float *part, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint row0, uint nb, uint group, uint l, uint q_base, uint shift, ushort tiisg) {
    device const float *ms[NJ];
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
        const uint pair = pairs[j];
        const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
        ms[j] = mid + out_pair * args.in_dim;
    }
    float acc[NJ][NR];
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
#pragma unroll
        for (uint r = 0; r < NR; r++) acc[j][r] = 0.0f;
    }
    for (uint ib = 0; ib < nb; ib++) {
        const uint yo = ib * 256u + group * 16u + l;
        if (yo >= args.in_dim) continue;
        float y[NJ][8];
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            const float4 ya = *(device const float4 *)(ms[j] + yo);
            const float4 yb = *(device const float4 *)(ms[j] + yo + 4u);
            y[j][0] = ya.x; y[j][1] = ya.y; y[j][2] = ya.z; y[j][3] = ya.w;
            y[j][4] = yb.x; y[j][5] = yb.y; y[j][6] = yb.z; y[j][7] = yb.w;
        }
#pragma unroll
        for (uint r = 0; r < NR; r++) {
            if (row0 + r >= args.out_rows) break;
            device const uchar *blk = (device const uchar *)(down_base + ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 84u);
            const float d = (float)(*(device const half *)(blk + 80));
            const float dmin = (float)(*(device const half *)(blk + 82));
            const uint sc = blk[group];
            const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
            device const uchar *qs = blk + 16u + q_base + l;
#pragma unroll
            for (uint i = 0; i < 8u; i++) {
                const float w = ds * (float)((qs[i] >> shift) & 3u) - dm;
#pragma unroll
                for (uint j = 0; j < NJ; j++) acc[j][r] += w * y[j][i];
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            const float v = simd_sum(acc[j][r]);
            const uint pair = pairs[j];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            if (tiisg == 0) part[out_pair * args.out_rows + row0 + r] = v;
        }
    }
}

template <uint NR>
kernel void kernel_core_moe_mv_down_q2k_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nb = (args.in_dim + 255u) / 256u;
    const uint group = tiisg / 2u, l = (tiisg % 2u) * 8u;
    const uint q_base = 32u * (group / 8u) + 16u * (group & 1u), shift = ((group / 2u) & 3u) * 2u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    switch (count) {
    case 1u: core_moe_mv_down_q2k_pairs<NR, 1>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, q_base, shift, tiisg); break;
    case 2u: core_moe_mv_down_q2k_pairs<NR, 2>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, q_base, shift, tiisg); break;
    case 3u: core_moe_mv_down_q2k_pairs<NR, 3>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, q_base, shift, tiisg); break;
    default: core_moe_mv_down_q2k_pairs<NR, 4>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, group, l, q_base, shift, tiisg); break;
    }
}

template [[host_name("kernel_core_moe_mv_down_q2k_tiled")]]
kernel void kernel_core_moe_mv_down_q2k_tiled<2>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);

template <uint NR, uint NJ>
static inline void core_moe_mv_down_q2k_exact_pairs(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const float *mid, device float *part, thread const uint *pairs,
        uint n_out, uint64_t ebase, uint row0, uint nb, ushort tiisg) {
    device const float *ms[NJ];
#pragma unroll
    for (uint j = 0; j < NJ; j++) {
        const uint pair = pairs[j];
        const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
        ms[j] = mid + out_pair * args.in_dim;
    }
    const uint ix = tiisg / 8u, it = tiisg % 8u, iq = it / 4u, ir = it % 4u, is = (8u * ir) / 16u;
    float sumf[NR][NJ];
#pragma unroll
    for (uint r = 0; r < NR; r++) {
#pragma unroll
        for (uint j = 0; j < NJ; j++) sumf[r][j] = 0.0f;
    }
    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint y_off = ib * 256u + 128u * iq + 8u * ir;
        ushort qv[NR][4];
        uchar sv[NR][4];
        float dall[NR], dmin[NR];
#pragma unroll
        for (uint r = 0; r < NR; r++) {
            const uint rr = min(row0 + r, args.out_rows - 1u);
            device const uchar *blk = (device const uchar *)(down_base + ebase + (uint64_t)rr * args.row_bytes + (uint64_t)ib * 84u);
            device const uchar *sc = blk + 8u * iq + is;
            device const ushort *qsp = (device const ushort *)(blk + 16u) + 16u * iq + 4u * ir;
            qv[r][0] = qsp[0]; qv[r][1] = qsp[1]; qv[r][2] = qsp[2]; qv[r][3] = qsp[3];
            sv[r][0] = sc[0]; sv[r][1] = sc[2]; sv[r][2] = sc[4]; sv[r][3] = sc[6];
            dall[r] = (float)(*(device const half *)(blk + 80u));
            dmin[r] = (float)(*(device const half *)(blk + 82u)) * 1.f / 16.f;
        }
        for (uint j = 0; j < NJ; j++) {
            device const float *y4 = ms[j] + y_off;
            float yl[32];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short i = 0; i < 8; ++i) {
                yl[i + 0] = y4[i + 0]; sumy[0] += yl[i + 0];
                yl[i + 8] = y4[i + 32]; sumy[1] += yl[i + 8];
                yl[i + 16] = y4[i + 64]; sumy[2] += yl[i + 16];
                yl[i + 24] = y4[i + 96]; sumy[3] += yl[i + 24];
            }
            for (short r = 0; r < (short)NR; r++) {
                float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                float4 acc2 = {0.f, 0.f, 0.f, 0.f};
                for (int i = 0; i < 8; i += 2) {
                    acc1[0] += yl[i + 0] * (qv[r][i / 2] & 0x0003);
                    acc2[0] += yl[i + 1] * (qv[r][i / 2] & 0x0300);
                    acc1[1] += yl[i + 8] * (qv[r][i / 2] & 0x000c);
                    acc2[1] += yl[i + 9] * (qv[r][i / 2] & 0x0c00);
                    acc1[2] += yl[i + 16] * (qv[r][i / 2] & 0x0030);
                    acc2[2] += yl[i + 17] * (qv[r][i / 2] & 0x3000);
                    acc1[3] += yl[i + 24] * (qv[r][i / 2] & 0x00c0);
                    acc2[3] += yl[i + 25] * (qv[r][i / 2] & 0xc000);
                }
                sumf[r][j] += dall[r] * ((acc1[0] + 1.f / 256.f * acc2[0]) * (sv[r][0] & 0xF) * 1.f / 1.f +
                                         (acc1[1] + 1.f / 256.f * acc2[1]) * (sv[r][1] & 0xF) * 1.f / 4.f +
                                         (acc1[2] + 1.f / 256.f * acc2[2]) * (sv[r][2] & 0xF) * 1.f / 16.f +
                                         (acc1[3] + 1.f / 256.f * acc2[3]) * (sv[r][3] & 0xF) * 1.f / 64.f) -
                              dmin[r] * (sumy[0] * (sv[r][0] & 0xF0) + sumy[1] * (sv[r][1] & 0xF0) +
                                         sumy[2] * (sv[r][2] & 0xF0) + sumy[3] * (sv[r][3] & 0xF0));
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma unroll
        for (uint j = 0; j < NJ; j++) {
            const float v = simd_sum(sumf[r][j]);
            const uint pair = pairs[j];
            const uint64_t out_pair = (uint64_t)(pair / args.n_slots) * n_out + pair % args.n_slots;
            if (tiisg == 0) part[out_pair * args.out_rows + row0 + r] = v;
        }
    }
}

template <uint NR>
kernel void kernel_core_moe_mv_down_q2k_exact_tiled(
        constant ds4_metal_args_core_moe_mv & args,
        device const char *down_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const uint64_t ebase = (uint64_t)(expert - args.expert_first) * args.expert_bytes;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nb = args.in_dim / 256u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    switch (count) {
    case 1u: core_moe_mv_down_q2k_exact_pairs<NR, 1>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, tiisg); break;
    case 2u: core_moe_mv_down_q2k_exact_pairs<NR, 2>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, tiisg); break;
    case 3u: core_moe_mv_down_q2k_exact_pairs<NR, 3>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, tiisg); break;
    default: core_moe_mv_down_q2k_exact_pairs<NR, 4>(args, down_base, mid, part, pairs, n_out, ebase, row0, nb, tiisg); break;
    }
}

template [[host_name("kernel_core_moe_mv_down_q2k_exact_tiled")]]
kernel void kernel_core_moe_mv_down_q2k_exact_tiled<2>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);

kernel void kernel_core_moe_mv_shared_mid(
        constant ds4_metal_args_core_moe_mv & args,
        device const char  *sh_gate,
        device const char  *sh_up,
        device const float *x,
        device float       *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows) return;
    const uint n_out = args.n_slots + 1u;
    for (uint r = row0; r < row0 + 2u && r < args.out_rows; r++) {
        const uint64_t off = (uint64_t)r * args.shared_row_bytes;
        for (uint t = 0u; t < args.n_tokens; t++) {
            device const float *xs = x + (uint64_t)t * args.in_dim;
            const float g = core_row_dot(sh_gate + off, xs, args.shared_type, args.in_dim, tiisg);
            const float u = core_row_dot(sh_up + off, xs, args.shared_type, args.in_dim, tiisg);
            if (tiisg == 0) mid[((uint64_t)t * n_out + args.n_slots) * args.out_rows + r] =
                core_moe_mv_swiglu(g, u, args.swiglu_clamp);
        }
    }
}

kernel void kernel_core_moe_mv_shared_down(
        constant ds4_metal_args_core_moe_mv & args,
        device const char  *sh_down,
        device const float *mid,
        device float       *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows) return;
    const uint n_out = args.n_slots + 1u;
    for (uint r = row0; r < row0 + 2u && r < args.out_rows; r++) {
        const uint64_t off = (uint64_t)r * args.shared_row_bytes;
        for (uint t = 0u; t < args.n_tokens; t++) {
            const uint64_t p = (uint64_t)t * n_out + args.n_slots;
            const float v = core_row_dot(sh_down + off, mid + p * args.in_dim, args.shared_type, args.in_dim, tiisg);
            if (tiisg == 0) part[p * args.out_rows + r] = v;
        }
    }
}

static inline float core_moe_mv_q8_0_acc4(float acc, float d,
                                          float q0, float q1, float q16, float q17,
                                          float y0, float y1, float y16, float y17) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float s = y0 * q0;
    s = fma(y1, q1, s);
    s = fma(y16, q16, s);
    s = fma(y17, q17, s);
    return fma(d, s, acc);
}

template <uint NT>
kernel void kernel_core_moe_mv_shared_mid_q8_0(
        constant ds4_metal_args_core_moe_mv & args,
        device const char  *sh_gate,
        device const char  *sh_up,
        device const float *x,
        device float       *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint r = tgpig.x * (ntg.x / 32u) + (uint)sgitg;
    const uint t0 = tgpig.y * NT;
    if (r >= args.out_rows || t0 >= args.n_tokens) return;
    const uint t_cnt = min(NT, args.n_tokens - t0);
    const uint n_out = args.n_slots + 1u;
    const short ix = tiisg / 8, it = tiisg % 8;
    const uint nb = args.in_dim / 32u;
    const uint64_t off = (uint64_t)r * args.shared_row_bytes;
    device const char *g_row = sh_gate + off;
    device const char *u_row = sh_up + off;
    device const float *x_tile = x + (uint64_t)t0 * args.in_dim;
    float g_acc[NT];
    float u_acc[NT];
    #pragma unroll
    for (uint j = 0u; j < NT; j++) {
        g_acc[j] = 0.0f;
        u_acc[j] = 0.0f;
    }
    if (t_cnt == NT) {
        uint ib = (uint)ix;
        if (NT <= 8u) {
            for (; ib + 12u < nb; ib += 16u) {
                device const char *gb0 = g_row + (uint64_t)ib * 34u;
                device const char *gb1 = gb0 + 4u * 34u, *gb2 = gb0 + 8u * 34u, *gb3 = gb0 + 12u * 34u;
                device const char *ub0 = u_row + (uint64_t)ib * 34u;
                device const char *ub1 = ub0 + 4u * 34u, *ub2 = ub0 + 8u * 34u, *ub3 = ub0 + 12u * 34u;
                const float gd0 = (float)(*(device const half *)gb0), gd1 = (float)(*(device const half *)gb1);
                const float gd2 = (float)(*(device const half *)gb2), gd3 = (float)(*(device const half *)gb3);
                const char2 ga0 = *(device const char2 *)(gb0 + 2u + (uint)it * 2u);
                const char2 gb0_ = *(device const char2 *)(gb0 + 18u + (uint)it * 2u);
                const char2 ga1 = *(device const char2 *)(gb1 + 2u + (uint)it * 2u);
                const char2 gb1_ = *(device const char2 *)(gb1 + 18u + (uint)it * 2u);
                const char2 ga2 = *(device const char2 *)(gb2 + 2u + (uint)it * 2u);
                const char2 gb2_ = *(device const char2 *)(gb2 + 18u + (uint)it * 2u);
                const char2 ga3 = *(device const char2 *)(gb3 + 2u + (uint)it * 2u);
                const char2 gb3_ = *(device const char2 *)(gb3 + 18u + (uint)it * 2u);
                const float ud0 = (float)(*(device const half *)ub0), ud1 = (float)(*(device const half *)ub1);
                const float ud2 = (float)(*(device const half *)ub2), ud3 = (float)(*(device const half *)ub3);
                const char2 ua0 = *(device const char2 *)(ub0 + 2u + (uint)it * 2u);
                const char2 ub0_ = *(device const char2 *)(ub0 + 18u + (uint)it * 2u);
                const char2 ua1 = *(device const char2 *)(ub1 + 2u + (uint)it * 2u);
                const char2 ub1_ = *(device const char2 *)(ub1 + 18u + (uint)it * 2u);
                const char2 ua2 = *(device const char2 *)(ub2 + 2u + (uint)it * 2u);
                const char2 ub2_ = *(device const char2 *)(ub2 + 18u + (uint)it * 2u);
                const char2 ua3 = *(device const char2 *)(ub3 + 2u + (uint)it * 2u);
                const char2 ub3_ = *(device const char2 *)(ub3 + 18u + (uint)it * 2u);
                const uint x_off = ib * 32u + (uint)it * 2u;
                #pragma unroll
                for (uint j = 0u; j < NT; j++) {
                    device const float *y = x_tile + (uint64_t)j * args.in_dim + x_off;
                    const float2 y0a = *(device const float2 *)y,          y0b = *(device const float2 *)(y + 16u);
                    const float2 y1a = *(device const float2 *)(y + 128u), y1b = *(device const float2 *)(y + 144u);
                    const float2 y2a = *(device const float2 *)(y + 256u), y2b = *(device const float2 *)(y + 272u);
                    const float2 y3a = *(device const float2 *)(y + 384u), y3b = *(device const float2 *)(y + 400u);
                    g_acc[j] = core_moe_mv_q8_0_acc4(g_acc[j], gd0, (float)ga0.x, (float)ga0.y, (float)gb0_.x, (float)gb0_.y, y0a.x, y0a.y, y0b.x, y0b.y);
                    g_acc[j] = core_moe_mv_q8_0_acc4(g_acc[j], gd1, (float)ga1.x, (float)ga1.y, (float)gb1_.x, (float)gb1_.y, y1a.x, y1a.y, y1b.x, y1b.y);
                    g_acc[j] = core_moe_mv_q8_0_acc4(g_acc[j], gd2, (float)ga2.x, (float)ga2.y, (float)gb2_.x, (float)gb2_.y, y2a.x, y2a.y, y2b.x, y2b.y);
                    g_acc[j] = core_moe_mv_q8_0_acc4(g_acc[j], gd3, (float)ga3.x, (float)ga3.y, (float)gb3_.x, (float)gb3_.y, y3a.x, y3a.y, y3b.x, y3b.y);
                    u_acc[j] = core_moe_mv_q8_0_acc4(u_acc[j], ud0, (float)ua0.x, (float)ua0.y, (float)ub0_.x, (float)ub0_.y, y0a.x, y0a.y, y0b.x, y0b.y);
                    u_acc[j] = core_moe_mv_q8_0_acc4(u_acc[j], ud1, (float)ua1.x, (float)ua1.y, (float)ub1_.x, (float)ub1_.y, y1a.x, y1a.y, y1b.x, y1b.y);
                    u_acc[j] = core_moe_mv_q8_0_acc4(u_acc[j], ud2, (float)ua2.x, (float)ua2.y, (float)ub2_.x, (float)ub2_.y, y2a.x, y2a.y, y2b.x, y2b.y);
                    u_acc[j] = core_moe_mv_q8_0_acc4(u_acc[j], ud3, (float)ua3.x, (float)ua3.y, (float)ub3_.x, (float)ub3_.y, y3a.x, y3a.y, y3b.x, y3b.y);
                }
            }
        } else {
            for (; ib + 4u < nb; ib += 8u) {
                device const char *gb0 = g_row + (uint64_t)ib * 34u;
                device const char *gb1 = gb0 + 4u * 34u;
                device const char *ub0 = u_row + (uint64_t)ib * 34u;
                device const char *ub1 = ub0 + 4u * 34u;
                const float gd0 = (float)(*(device const half *)gb0), gd1 = (float)(*(device const half *)gb1);
                const char2 ga0 = *(device const char2 *)(gb0 + 2u + (uint)it * 2u);
                const char2 gb0_ = *(device const char2 *)(gb0 + 18u + (uint)it * 2u);
                const char2 ga1 = *(device const char2 *)(gb1 + 2u + (uint)it * 2u);
                const char2 gb1_ = *(device const char2 *)(gb1 + 18u + (uint)it * 2u);
                const float ud0 = (float)(*(device const half *)ub0), ud1 = (float)(*(device const half *)ub1);
                const char2 ua0 = *(device const char2 *)(ub0 + 2u + (uint)it * 2u);
                const char2 ub0_ = *(device const char2 *)(ub0 + 18u + (uint)it * 2u);
                const char2 ua1 = *(device const char2 *)(ub1 + 2u + (uint)it * 2u);
                const char2 ub1_ = *(device const char2 *)(ub1 + 18u + (uint)it * 2u);
                const uint x_off = ib * 32u + (uint)it * 2u;
                #pragma unroll
                for (uint j = 0u; j < NT; j++) {
                    device const float *y = x_tile + (uint64_t)j * args.in_dim + x_off;
                    const float2 y0a = *(device const float2 *)y,          y0b = *(device const float2 *)(y + 16u);
                    const float2 y1a = *(device const float2 *)(y + 128u), y1b = *(device const float2 *)(y + 144u);
                    g_acc[j] = core_moe_mv_q8_0_acc4(g_acc[j], gd0, (float)ga0.x, (float)ga0.y, (float)gb0_.x, (float)gb0_.y, y0a.x, y0a.y, y0b.x, y0b.y);
                    g_acc[j] = core_moe_mv_q8_0_acc4(g_acc[j], gd1, (float)ga1.x, (float)ga1.y, (float)gb1_.x, (float)gb1_.y, y1a.x, y1a.y, y1b.x, y1b.y);
                    u_acc[j] = core_moe_mv_q8_0_acc4(u_acc[j], ud0, (float)ua0.x, (float)ua0.y, (float)ub0_.x, (float)ub0_.y, y0a.x, y0a.y, y0b.x, y0b.y);
                    u_acc[j] = core_moe_mv_q8_0_acc4(u_acc[j], ud1, (float)ua1.x, (float)ua1.y, (float)ub1_.x, (float)ub1_.y, y1a.x, y1a.y, y1b.x, y1b.y);
                }
            }
        }
        for (; ib < nb; ib += 4u) {
            device const char *gb = g_row + (uint64_t)ib * 34u;
            device const char *ub = u_row + (uint64_t)ib * 34u;
            const float gd = (float)(*(device const half *)gb);
            const char2 gq0 = *(device const char2 *)(gb + 2u + (uint)it * 2u);
            const char2 gq1 = *(device const char2 *)(gb + 18u + (uint)it * 2u);
            const float ud = (float)(*(device const half *)ub);
            const char2 uq0 = *(device const char2 *)(ub + 2u + (uint)it * 2u);
            const char2 uq1 = *(device const char2 *)(ub + 18u + (uint)it * 2u);
            const uint x_off = ib * 32u + (uint)it * 2u;
            #pragma unroll
            for (uint j = 0u; j < NT; j++) {
                device const float *y = x_tile + (uint64_t)j * args.in_dim + x_off;
                const float2 y0 = *(device const float2 *)y;
                const float2 y1 = *(device const float2 *)(y + 16u);
                g_acc[j] = core_moe_mv_q8_0_acc4(g_acc[j], gd, (float)gq0.x, (float)gq0.y, (float)gq1.x, (float)gq1.y, y0.x, y0.y, y1.x, y1.y);
                u_acc[j] = core_moe_mv_q8_0_acc4(u_acc[j], ud, (float)uq0.x, (float)uq0.y, (float)uq1.x, (float)uq1.y, y0.x, y0.y, y1.x, y1.y);
            }
        }
    } else {
        for (uint ib = (uint)ix; ib < nb; ib += 4u) {
            device const char *gb = g_row + (uint64_t)ib * 34u;
            device const char *ub = u_row + (uint64_t)ib * 34u;
            const float gd = (float)(*(device const half *)gb);
            const char2 gq0 = *(device const char2 *)(gb + 2u + (uint)it * 2u);
            const char2 gq1 = *(device const char2 *)(gb + 18u + (uint)it * 2u);
            const float ud = (float)(*(device const half *)ub);
            const char2 uq0 = *(device const char2 *)(ub + 2u + (uint)it * 2u);
            const char2 uq1 = *(device const char2 *)(ub + 18u + (uint)it * 2u);
            const uint x_off = ib * 32u + (uint)it * 2u;
            #pragma unroll
            for (uint j = 0u; j < NT; j++) {
                if (j < t_cnt) {
                    device const float *y = x_tile + (uint64_t)j * args.in_dim + x_off;
                    const float2 y0 = *(device const float2 *)y;
                    const float2 y1 = *(device const float2 *)(y + 16u);
                    g_acc[j] = core_moe_mv_q8_0_acc4(g_acc[j], gd, (float)gq0.x, (float)gq0.y, (float)gq1.x, (float)gq1.y, y0.x, y0.y, y1.x, y1.y);
                    u_acc[j] = core_moe_mv_q8_0_acc4(u_acc[j], ud, (float)uq0.x, (float)uq0.y, (float)uq1.x, (float)uq1.y, y0.x, y0.y, y1.x, y1.y);
                }
            }
        }
    }
    #pragma unroll
    for (uint j = 0u; j < NT; j++) {
        if (j < t_cnt) {
            const float g = simd_sum(g_acc[j]);
            const float u = simd_sum(u_acc[j]);
            if (tiisg == 0) {
                mid[((uint64_t)(t0 + j) * n_out + args.n_slots) * args.out_rows + r] =
                    core_moe_mv_swiglu(g, u, args.swiglu_clamp);
            }
        }
    }
}

template [[host_name("kernel_core_moe_mv_shared_mid_q8_0_t1")]]
kernel void kernel_core_moe_mv_shared_mid_q8_0<1>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_shared_mid_q8_0_t2")]]
kernel void kernel_core_moe_mv_shared_mid_q8_0<2>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_shared_mid_q8_0_t4")]]
kernel void kernel_core_moe_mv_shared_mid_q8_0<4>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_shared_mid_q8_0_t8")]]
kernel void kernel_core_moe_mv_shared_mid_q8_0<8>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_shared_mid_q8_0_t16")]]
kernel void kernel_core_moe_mv_shared_mid_q8_0<16>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);

template <uint NT>
kernel void kernel_core_moe_mv_shared_down_q8_0(
        constant ds4_metal_args_core_moe_mv & args,
        device const char  *sh_down,
        device const float *mid,
        device float       *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint r = tgpig.x * (ntg.x / 32u) + (uint)sgitg;
    const uint t0 = tgpig.y * NT;
    if (r >= args.out_rows || t0 >= args.n_tokens) return;
    const uint t_cnt = min(NT, args.n_tokens - t0);
    const uint n_out = args.n_slots + 1u;
    const short ix = tiisg / 8, it = tiisg % 8;
    const uint nb = args.in_dim / 32u;
    device const char *row0 = sh_down + (uint64_t)r * args.shared_row_bytes;
    const uint64_t mid_stride = (uint64_t)n_out * args.in_dim;
    device const float *mid_tile = mid + ((uint64_t)t0 * n_out + args.n_slots) * args.in_dim;
    float acc0[NT];
    #pragma unroll
    for (uint j = 0u; j < NT; j++) acc0[j] = 0.0f;
    if (t_cnt == NT) {
        uint ib = (uint)ix;
        for (; ib + 12u < nb; ib += 16u) {
            device const char *b0 = row0 + (uint64_t)ib * 34u;
            device const char *b1 = b0 + 4u * 34u, *b2 = b0 + 8u * 34u, *b3 = b0 + 12u * 34u;
            const float d0 = (float)(*(device const half *)b0), d1 = (float)(*(device const half *)b1);
            const float d2 = (float)(*(device const half *)b2), d3 = (float)(*(device const half *)b3);
            const char2 q0a = *(device const char2 *)(b0 + 2u + (uint)it * 2u);
            const char2 q0b = *(device const char2 *)(b0 + 18u + (uint)it * 2u);
            const char2 q1a = *(device const char2 *)(b1 + 2u + (uint)it * 2u);
            const char2 q1b = *(device const char2 *)(b1 + 18u + (uint)it * 2u);
            const char2 q2a = *(device const char2 *)(b2 + 2u + (uint)it * 2u);
            const char2 q2b = *(device const char2 *)(b2 + 18u + (uint)it * 2u);
            const char2 q3a = *(device const char2 *)(b3 + 2u + (uint)it * 2u);
            const char2 q3b = *(device const char2 *)(b3 + 18u + (uint)it * 2u);
            const uint m_off = ib * 32u + (uint)it * 2u;
            #pragma unroll
            for (uint j = 0u; j < NT; j++) {
                device const float *y = mid_tile + (uint64_t)j * mid_stride + m_off;
                const float2 y0a = *(device const float2 *)y,          y0b = *(device const float2 *)(y + 16u);
                const float2 y1a = *(device const float2 *)(y + 128u), y1b = *(device const float2 *)(y + 144u);
                const float2 y2a = *(device const float2 *)(y + 256u), y2b = *(device const float2 *)(y + 272u);
                const float2 y3a = *(device const float2 *)(y + 384u), y3b = *(device const float2 *)(y + 400u);
                acc0[j] = core_moe_mv_q8_0_acc4(acc0[j], d0, (float)q0a.x, (float)q0a.y, (float)q0b.x, (float)q0b.y, y0a.x, y0a.y, y0b.x, y0b.y);
                acc0[j] = core_moe_mv_q8_0_acc4(acc0[j], d1, (float)q1a.x, (float)q1a.y, (float)q1b.x, (float)q1b.y, y1a.x, y1a.y, y1b.x, y1b.y);
                acc0[j] = core_moe_mv_q8_0_acc4(acc0[j], d2, (float)q2a.x, (float)q2a.y, (float)q2b.x, (float)q2b.y, y2a.x, y2a.y, y2b.x, y2b.y);
                acc0[j] = core_moe_mv_q8_0_acc4(acc0[j], d3, (float)q3a.x, (float)q3a.y, (float)q3b.x, (float)q3b.y, y3a.x, y3a.y, y3b.x, y3b.y);
            }
        }
        for (; ib < nb; ib += 4u) {
            device const char *b0 = row0 + (uint64_t)ib * 34u;
            const float d0 = (float)(*(device const half *)b0);
            const char2 q0a = *(device const char2 *)(b0 + 2u + (uint)it * 2u);
            const char2 q0b = *(device const char2 *)(b0 + 18u + (uint)it * 2u);
            const uint m_off = ib * 32u + (uint)it * 2u;
            #pragma unroll
            for (uint j = 0u; j < NT; j++) {
                device const float *y = mid_tile + (uint64_t)j * mid_stride + m_off;
                const float2 y0 = *(device const float2 *)y;
                const float2 y1 = *(device const float2 *)(y + 16u);
                acc0[j] = core_moe_mv_q8_0_acc4(acc0[j], d0, (float)q0a.x, (float)q0a.y, (float)q0b.x, (float)q0b.y, y0.x, y0.y, y1.x, y1.y);
            }
        }
    } else {
        for (uint ib = (uint)ix; ib < nb; ib += 4u) {
            device const char *b0 = row0 + (uint64_t)ib * 34u;
            const float d0 = (float)(*(device const half *)b0);
            const char2 q0a = *(device const char2 *)(b0 + 2u + (uint)it * 2u);
            const char2 q0b = *(device const char2 *)(b0 + 18u + (uint)it * 2u);
            const uint m_off = ib * 32u + (uint)it * 2u;
            #pragma unroll
            for (uint j = 0u; j < NT; j++) {
                if (j < t_cnt) {
                    device const float *y = mid_tile + (uint64_t)j * mid_stride + m_off;
                    const float2 y0 = *(device const float2 *)y;
                    const float2 y1 = *(device const float2 *)(y + 16u);
                    acc0[j] = core_moe_mv_q8_0_acc4(acc0[j], d0, (float)q0a.x, (float)q0a.y, (float)q0b.x, (float)q0b.y, y0.x, y0.y, y1.x, y1.y);
                }
            }
        }
    }
    #pragma unroll
    for (uint j = 0u; j < NT; j++) {
        if (j < t_cnt) {
            const float v0 = simd_sum(acc0[j]);
            if (tiisg == 0) {
                const uint64_t p = (uint64_t)(t0 + j) * n_out + args.n_slots;
                part[p * args.out_rows + r] = v0;
            }
        }
    }
}

template [[host_name("kernel_core_moe_mv_shared_down_q8_0_t1")]]
kernel void kernel_core_moe_mv_shared_down_q8_0<1>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_shared_down_q8_0_t2")]]
kernel void kernel_core_moe_mv_shared_down_q8_0<2>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_shared_down_q8_0_t4")]]
kernel void kernel_core_moe_mv_shared_down_q8_0<4>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_shared_down_q8_0_t8")]]
kernel void kernel_core_moe_mv_shared_down_q8_0<8>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);
template [[host_name("kernel_core_moe_mv_shared_down_q8_0_t16")]]
kernel void kernel_core_moe_mv_shared_down_q8_0<16>(constant ds4_metal_args_core_moe_mv &,
        device const char *, device const float *, device float *,
        uint3, ushort3, ushort, ushort);

DS4_Q6_K_DENSE_TOK(5) DS4_Q6_K_DENSE_TOK(6) DS4_Q6_K_DENSE_TOK(7) DS4_Q6_K_DENSE_TOK(8)
DS4_Q6_K_DENSE_TOK(9) DS4_Q6_K_DENSE_TOK(10) DS4_Q6_K_DENSE_TOK(11) DS4_Q6_K_DENSE_TOK(12)
DS4_Q6_K_DENSE_TOK(13) DS4_Q6_K_DENSE_TOK(14) DS4_Q6_K_DENSE_TOK(15) DS4_Q6_K_DENSE_TOK(16)

kernel void kernel_mul_mv_q6_K_dense_tok8_tiles_f32(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint64_t t0 = (uint64_t)tgpig.y * 8u;
    kernel_mul_mv_q6_K_f32_tok_impl<2, 8>(
        args,
        src0,
        src1 + t0 * args.nb11,
        dst + t0 * (uint64_t)args.ne0 * sizeof(float),
        shmem,
        tgpig,
        tiisg,
        sgitg);
}

kernel void kernel_mul_mv_q6_K_dense_tok16_tiles_f32(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint64_t t0 = (uint64_t)tgpig.y * 16u;
    kernel_mul_mv_q6_K_f32_tok_impl<2, 16>(
        args,
        src0,
        src1 + t0 * args.nb11,
        dst + t0 * (uint64_t)args.ne0 * sizeof(float),
        shmem,
        tgpig,
        tiisg,
        sgitg);
}

DS4_Q4_K_DENSE_TOK(4) DS4_Q4_K_DENSE_TOK(5) DS4_Q4_K_DENSE_TOK(6) DS4_Q4_K_DENSE_TOK(7) DS4_Q4_K_DENSE_TOK(8)

DS4_CORE_MV_JOIN4_Q4_K_TOK(4) DS4_CORE_MV_JOIN4_Q4_K_TOK(5) DS4_CORE_MV_JOIN4_Q4_K_TOK(6)
DS4_CORE_MV_JOIN4_Q4_K_TOK(7) DS4_CORE_MV_JOIN4_Q4_K_TOK(8)
