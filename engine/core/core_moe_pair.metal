#define N_R0_CORE_MOE_Q2_PAIR2_K 1

struct ds4_metal_args_core_moe_pair {
    uint32_t in_dim;
    uint32_t mid_dim;
    uint32_t out_dim;
    uint32_t n_total_expert;
    uint32_t n_expert_used;
    uint32_t n_tokens;
    uint32_t mid_token_stride;
    uint32_t down_type;
    float    swiglu_clamp;
    int32_t  tp_rank;
    int32_t  tp_world;
    int32_t  tp_expert_base;
    uint64_t gate_expert_bytes;
    uint64_t gate_row_bytes;
    uint64_t up_expert_bytes;
    uint64_t up_row_bytes;
    uint64_t down_expert_bytes;
    uint64_t down_row_bytes;
    int32_t  tp_own_first;
    int32_t  tp_own_count;
    uint64_t exact_row_bytes;
};

struct ds4_core_args_moe_tail {
    uint32_t shared_n;
    uint32_t pair_groups;
    float limit;
    float alpha;
};

static inline float core_swiglu_flat_value(float x0, float x1, float limit, float alpha) {
    if (limit > 1.0e-6f) {
        x0 = min(x0, limit);
        x1 = clamp(x1, -limit, limit);
    }
    const float silu = x0 / (1.0f + exp(-x0));
    return silu*x1*alpha;
}

static inline bool core_moe_pair_tail_swiglu(constant ds4_core_args_moe_tail &tail, device const float *shared_gate,
                                             device const float *shared_up, device float *shared_mid, uint3 tgpig,
                                             ushort tiisg, ushort sgitg) {
    if (tgpig.x < tail.pair_groups) return false;
    if (tgpig.y != 0u || tgpig.z != 0u) return true;
    const uint i = (tgpig.x - tail.pair_groups) * 64u + (uint)sgitg * 32u + tiisg;
    if (i < tail.shared_n) shared_mid[i] = core_swiglu_flat_value(shared_gate[i], shared_up[i], tail.limit, tail.alpha);
    return true;
}

static inline void core_moe_pair_exact_store(constant ds4_metal_args_core_moe_pair &args,
                                             device long *out_i64, device float *out_f32,
                                             uint token, uint row, core_moe_exact_value v) {
    const ulong at = (ulong)token * args.out_dim + row;
    if (args.exact_row_bytes) {
        core_moe_exact_write((device char *)out_i64 + (ulong)token * args.exact_row_bytes, args.out_dim, row, v);
        if (out_f32) out_f32[at] = core_moe_exact_f32(v);
    } else {
        const long q = as_type<long>(v.low);
        out_i64[at] = q;
        if (out_f32) out_f32[at] = (float)q * CORE_MOE_EXACT_UNSCALE;
    }
}

static inline float core_moe_pair_swiglu(float gate, float up, float limit) {
    if (limit > 1.0e-6f) {
        gate = min(gate, limit);
        up = clamp(up, -limit, limit);
    }
    return (gate / (1.0f + exp(-gate))) * up;
}

struct core_moe_pair_addr {
    device const char *gate;
    device const char *up;
    int expert;
};

static inline bool core_moe_pair_addr_take(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *gate_addrs,
        device const uint64_t *up_addrs,
        int expert,
        thread core_moe_pair_addr &out) {
    out.gate = nullptr;
    out.up = nullptr;
    out.expert = -1;
    if (expert < 0 || (uint)expert >= args.n_total_expert) return true;
    if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) return false;
    const uint64_t gate_addr = gate_addrs[(uint)expert];
    const uint64_t up_addr = up_addrs[(uint)expert];
    if (gate_addr == 0 || up_addr == 0) return true;
    out.gate = reinterpret_cast<device const char *>(gate_addr);
    out.up = reinterpret_cast<device const char *>(up_addr);
    out.expert = 0;
    return true;
}

static inline ds4_metal_args_core_moe_pair core_moe_pair_addr_args(
        constant ds4_metal_args_core_moe_pair &args) {
    ds4_metal_args_core_moe_pair local = args;
    local.n_total_expert = 1;
    local.gate_expert_bytes = 0;
    local.up_expert_bytes = 0;
    return local;
}

template <bool Addr>
static inline device const char *core_moe_down_expert_base(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const uint64_t *down_addrs,
        int expert) {
    if (Addr) return reinterpret_cast<device const char *>(down_addrs[(uint)expert]);
    return down + (uint64_t)(uint)(expert - args.tp_expert_base) * args.down_expert_bytes;
}

static inline float core_moe_q4_K_value(device const block_q4_K *blocks, uint k) {
    const uint block = k / QK_K;
    const uint idx = k - block * QK_K;
    device const block_q4_K *xb = blocks + block;
    const uint group = idx / 32u;
    const uint l = idx - group * 32u;
    const uchar2 sm = get_scale_min_k4_just2((int)group, 0, xb->scales);
    const uint byte_off = (group >> 1u) * 32u + l;
    const uint shift = (group & 1u) * 4u;
    const uint q = (xb->qs[byte_off] >> shift) & 0x0Fu;
    return (float)xb->d * (float)sm.x * (float)q -
           (float)xb->dmin * (float)sm.y;
}

kernel void kernel_core_moe_q4_K_pair_swiglu_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint ntg = 256u;
    const uint row = tgpig.x;
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (row >= args.mid_dim || slot >= args.n_expert_used || token >= args.n_tokens) return;

    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const uint64_t mid_off = (uint64_t)token * args.mid_token_stride +
                             (uint64_t)slot * args.mid_dim + row;
    const int expert = selected[selected_off];
    if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) {
        if (tid == 0u) mid[mid_off] = 0.0f;
        return;
    }
    const int local_expert = expert - args.tp_expert_base;

    device const block_q4_K *gate_row =
        (device const block_q4_K *)(gate +
            (uint64_t)(uint)local_expert * args.gate_expert_bytes +
            (uint64_t)row * args.gate_row_bytes);
    device const block_q4_K *up_row =
        (device const block_q4_K *)(up +
            (uint64_t)(uint)local_expert * args.up_expert_bytes +
            (uint64_t)row * args.up_row_bytes);

    float acc_gate = 0.0f;
    float acc_up = 0.0f;
    device const float *token_x = x + (uint64_t)token * args.in_dim;
    for (uint k = tid; k < args.in_dim; k += ntg) {
        const float xv = token_x[k];
        acc_gate += core_moe_q4_K_value(gate_row, k) * xv;
        acc_up += core_moe_q4_K_value(up_row, k) * xv;
    }

    scratch[tid] = acc_gate;
    scratch[ntg + tid] = acc_up;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = ntg >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
            scratch[ntg + tid] += scratch[ntg + tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        mid[mid_off] = core_moe_pair_swiglu(scratch[0], scratch[ntg],
                                      args.swiglu_clamp) * weights[selected_off];
    }
}

template <short N_R0>
static inline void core_moe_q2_K_pair_swiglu_simd_f32_impl(
        ds4_metal_args_core_moe_pair args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch,
        uint3 tgpig,
        uint slot,
        uint token,
        uint64_t selected_off,
        int expert,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = 2;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0;
    if (row0 >= args.mid_dim || slot >= args.n_expert_used || token >= args.n_tokens) return;

    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride +
                              (uint64_t)slot * args.mid_dim;
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0 && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const short is = (8 * ir) / 16;
    const int nb = args.in_dim / QK_K;
    const uint64_t expert_gate = (uint64_t)(uint)expert * args.gate_expert_bytes;
    const uint64_t expert_up = (uint64_t)(uint)expert * args.up_expert_bytes;
    device const block_q2_K *xg =
        (device const block_q2_K *)(gate + expert_gate +
            (uint64_t)row0 * args.gate_row_bytes);
    device const block_q2_K *xu =
        (device const block_q2_K *)(up + expert_up +
            (uint64_t)row0 * args.up_row_bytes);
    device const float *y = x + (uint64_t)token * args.in_dim;
    device const float *y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    float yl[32];
    float sumg[N_R0] = {0.f};
    float sumu[N_R0] = {0.f};

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i +  0] = y4[i +  0]; sumy[0] += yl[i +  0];
            yl[i +  8] = y4[i + 32]; sumy[1] += yl[i +  8];
            yl[i + 16] = y4[i + 64]; sumy[2] += yl[i + 16];
            yl[i + 24] = y4[i + 96]; sumy[3] += yl[i + 24];
        }

        device const uint8_t *scg = (device const uint8_t *)xg[ib].scales + 8 * iq + is;
        device const uint16_t *qsg = (device const uint16_t *)xg[ib].qs + 16 * iq + 4 * ir;
        device const half *dhg = &xg[ib].d;
        device const uint8_t *scu = (device const uint8_t *)xu[ib].scales + 8 * iq + is;
        device const uint16_t *qsu = (device const uint16_t *)xu[ib].qs + 16 * iq + 4 * ir;
        device const half *dhu = &xu[ib].d;

        for (short row = 0;
             row < N_R0 && row0 + (uint)row < args.mid_dim;
             row++) {
            float4 acc1g = {0.f, 0.f, 0.f, 0.f};
            float4 acc2g = {0.f, 0.f, 0.f, 0.f};
            float4 acc1u = {0.f, 0.f, 0.f, 0.f};
            float4 acc2u = {0.f, 0.f, 0.f, 0.f};

            for (int i = 0; i < 8; i += 2) {
                acc1g[0] += yl[i +  0] * (qsg[i / 2] & 0x0003);
                acc2g[0] += yl[i +  1] * (qsg[i / 2] & 0x0300);
                acc1g[1] += yl[i +  8] * (qsg[i / 2] & 0x000c);
                acc2g[1] += yl[i +  9] * (qsg[i / 2] & 0x0c00);
                acc1g[2] += yl[i + 16] * (qsg[i / 2] & 0x0030);
                acc2g[2] += yl[i + 17] * (qsg[i / 2] & 0x3000);
                acc1g[3] += yl[i + 24] * (qsg[i / 2] & 0x00c0);
                acc2g[3] += yl[i + 25] * (qsg[i / 2] & 0xc000);

                acc1u[0] += yl[i +  0] * (qsu[i / 2] & 0x0003);
                acc2u[0] += yl[i +  1] * (qsu[i / 2] & 0x0300);
                acc1u[1] += yl[i +  8] * (qsu[i / 2] & 0x000c);
                acc2u[1] += yl[i +  9] * (qsu[i / 2] & 0x0c00);
                acc1u[2] += yl[i + 16] * (qsu[i / 2] & 0x0030);
                acc2u[2] += yl[i + 17] * (qsu[i / 2] & 0x3000);
                acc1u[3] += yl[i + 24] * (qsu[i / 2] & 0x00c0);
                acc2u[3] += yl[i + 25] * (qsu[i / 2] & 0xc000);
            }

            const float dg = dhg[0];
            const float mg = dhg[1] * 1.f / 16.f;
            sumg[row] += dg * ((acc1g[0] + 1.f / 256.f * acc2g[0]) * (scg[0] & 0xF) * 1.f /  1.f +
                               (acc1g[1] + 1.f / 256.f * acc2g[1]) * (scg[2] & 0xF) * 1.f /  4.f +
                               (acc1g[2] + 1.f / 256.f * acc2g[2]) * (scg[4] & 0xF) * 1.f / 16.f +
                               (acc1g[3] + 1.f / 256.f * acc2g[3]) * (scg[6] & 0xF) * 1.f / 64.f) -
                         mg * (sumy[0] * (scg[0] & 0xF0) + sumy[1] * (scg[2] & 0xF0) +
                               sumy[2] * (scg[4] & 0xF0) + sumy[3] * (scg[6] & 0xF0));

            const float du = dhu[0];
            const float mu = dhu[1] * 1.f / 16.f;
            sumu[row] += du * ((acc1u[0] + 1.f / 256.f * acc2u[0]) * (scu[0] & 0xF) * 1.f /  1.f +
                               (acc1u[1] + 1.f / 256.f * acc2u[1]) * (scu[2] & 0xF) * 1.f /  4.f +
                               (acc1u[2] + 1.f / 256.f * acc2u[2]) * (scu[4] & 0xF) * 1.f / 16.f +
                               (acc1u[3] + 1.f / 256.f * acc2u[3]) * (scu[6] & 0xF) * 1.f / 64.f) -
                         mu * (sumy[0] * (scu[0] & 0xF0) + sumy[1] * (scu[2] & 0xF0) +
                               sumy[2] * (scu[4] & 0xF0) + sumy[3] * (scu[6] & 0xF0));

            qsg += args.gate_row_bytes / 2;
            scg += args.gate_row_bytes;
            dhg += args.gate_row_bytes / 2;
            qsu += args.up_row_bytes / 2;
            scu += args.up_row_bytes;
            dhu += args.up_row_bytes / 2;
        }

        y4 += 4 * QK_K;
    }

    for (short row = 0;
         row < N_R0 && row0 + (uint)row < args.mid_dim;
         row++) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0u) {
            mid[mid_base + row0 + (uint)row] =
                core_moe_pair_swiglu(g, u, args.swiglu_clamp) * weights[selected_off];
        }
    }

    (void)scratch;
}

kernel void kernel_core_moe_q2_K_pair_swiglu_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) return;
    core_moe_q2_K_pair_swiglu_simd_f32_impl<N_R0_Q2_K>(
        args, gate, up, x, weights, mid, scratch,
        tgpig, slot, token, selected_off, expert - args.tp_expert_base,
        tiisg, sgitg);
}

kernel void kernel_core_moe_q2_K_addr_pair_swiglu2_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *gate_addrs,
        device const uint64_t *up_addrs,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;

    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    const short NSG = 2;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_CORE_MOE_Q2_PAIR2_K;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride +
                              (uint64_t)slot * args.mid_dim;
    if (row0 >= args.mid_dim) return;

    if (expert < 0 || (uint)expert >= args.n_total_expert ||
        !ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0_CORE_MOE_Q2_PAIR2_K && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }
    const uint64_t gate_addr = gate_addrs[(uint)expert];
    const uint64_t up_addr = up_addrs[(uint)expert];
    if (gate_addr == 0 || up_addr == 0) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0_CORE_MOE_Q2_PAIR2_K && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }

    ds4_metal_args_core_moe_pair local = args;
    local.n_total_expert = 1;
    local.gate_expert_bytes = 0;
    local.up_expert_bytes = 0;
    core_moe_q2_K_pair_swiglu_simd_f32_impl<N_R0_CORE_MOE_Q2_PAIR2_K>(
        local,
        reinterpret_cast<device const char *>(gate_addr),
        reinterpret_cast<device const char *>(up_addr),
        x, weights, mid, scratch,
        tgpig, slot, token, selected_off, 0, tiisg, sgitg);
}

kernel void kernel_core_moe_q2_K_addr_pair_swiglu2_f32_masked(
        constant ds4_metal_args_core_moe_pair &args,
        constant uint32_t &active_mask,
        device const uint64_t *gate_addrs,
        device const uint64_t *up_addrs,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    if ((active_mask & (1u << slot)) == 0u) return;

    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    const short NSG = 2;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_CORE_MOE_Q2_PAIR2_K;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride +
                              (uint64_t)slot * args.mid_dim;
    if (row0 >= args.mid_dim) return;

    if (expert < 0 || (uint)expert >= args.n_total_expert ||
        !ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0_CORE_MOE_Q2_PAIR2_K && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }
    const uint64_t gate_addr = gate_addrs[(uint)expert];
    const uint64_t up_addr = up_addrs[(uint)expert];
    if (gate_addr == 0 || up_addr == 0) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0_CORE_MOE_Q2_PAIR2_K && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }

    ds4_metal_args_core_moe_pair local = args;
    local.n_total_expert = 1;
    local.gate_expert_bytes = 0;
    local.up_expert_bytes = 0;
    core_moe_q2_K_pair_swiglu_simd_f32_impl<N_R0_CORE_MOE_Q2_PAIR2_K>(
        local,
        reinterpret_cast<device const char *>(gate_addr),
        reinterpret_cast<device const char *>(up_addr),
        x, weights, mid, scratch,
        tgpig, slot, token, selected_off, 0, tiisg, sgitg);
}

struct core_moe_q4_K_block_unpacked {
    half     d0;
    half     d1;
    uint16_t sc16[4];
    uint16_t q1[4];
    uint16_t q2[4];
};

static inline void core_moe_q4_K_block_load(
        device const block_q4_K *b,
        short iq,
        short ir,
        thread core_moe_q4_K_block_unpacked &w) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;
    device const uint16_t *sc = (device const uint16_t *)b->scales + iq;
    device const uint16_t *q1 = (device const uint16_t *)b->qs + 16 * iq + 4 * ir;
    device const uint16_t *q2 = q1 + 32;
    device const half *dh = &b->d;
    w.d0 = dh[0];
    w.d1 = dh[1];
    w.sc16[0] = sc[0] & kmask1;
    w.sc16[1] = sc[2] & kmask1;
    w.sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
    w.sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        w.q1[i] = q1[i];
        w.q2[i] = q2[i];
    }
}

static inline void core_moe_q4_K_load_y(
        device const float *yb,
        thread float *yl,
        thread float *yh,
        thread float4 &sumy) {
    sumy = {0.f, 0.f, 0.f, 0.f};
    for (short i = 0; i < 8; ++i) {
        yl[i + 0] = yb[i +   0]; sumy[0] += yl[i + 0];
        yl[i + 8] = yb[i +  32]; sumy[1] += yl[i + 8];
        yh[i + 0] = yb[i + 128]; sumy[2] += yh[i + 0];
        yh[i + 8] = yb[i + 160]; sumy[3] += yh[i + 8];
    }
}

static inline void core_moe_q4_K_block_accum_unpacked(
        thread float &sum,
        thread const core_moe_q4_K_block_unpacked &w,
        thread const float *yl,
        thread const float *yh,
        float4 sumy) {
    thread const uint8_t *sc8 = (thread const uint8_t *)w.sc16;
    float4 acc1 = {0.f, 0.f, 0.f, 0.f};
    float4 acc2 = {0.f, 0.f, 0.f, 0.f};
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        acc1[0] = fma(yl[2 * i + 0], (float)(w.q1[i] & 0x000F), acc1[0]);
        acc1[1] = fma(yl[2 * i + 1], (float)(w.q1[i] & 0x0F00), acc1[1]);
        acc1[2] = fma(yl[2 * i + 8], (float)(w.q1[i] & 0x00F0), acc1[2]);
        acc1[3] = fma(yl[2 * i + 9], (float)(w.q1[i] & 0xF000), acc1[3]);
        acc2[0] = fma(yh[2 * i + 0], (float)(w.q2[i] & 0x000F), acc2[0]);
        acc2[1] = fma(yh[2 * i + 1], (float)(w.q2[i] & 0x0F00), acc2[1]);
        acc2[2] = fma(yh[2 * i + 8], (float)(w.q2[i] & 0x00F0), acc2[2]);
        acc2[3] = fma(yh[2 * i + 9], (float)(w.q2[i] & 0xF000), acc2[3]);
    }
    const float p = fma(1.f / 256.f, acc1[1], acc1[0]) * sc8[0] +
                    fma(1.f / 256.f, acc1[3], acc1[2]) * sc8[1] * (1.f / 16.f) +
                    fma(1.f / 256.f, acc2[1], acc2[0]) * sc8[4] +
                    fma(1.f / 256.f, acc2[3], acc2[2]) * sc8[5] * (1.f / 16.f);
    const float n = sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7];
    sum += fma(-(float)w.d1, n, (float)w.d0 * p);
}

static inline float core_moe_q4_K_block_dot(device const block_q4_K *b, short iq, short ir,
                                            thread const float *yl, thread const float *yh, float4 sumy) {
    core_moe_q4_K_block_unpacked w;
    core_moe_q4_K_block_load(b, iq, ir, w);
    float s = 0.f;
    core_moe_q4_K_block_accum_unpacked(s, w, yl, yh, sumy);
    return s;
}

template <short N_R0, bool ApplyWeight = true>
static inline void core_moe_q4_K_pair_swiglu_simd_f32_impl(
        ds4_metal_args_core_moe_pair args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch,
        uint3 tgpig,
        uint slot,
        uint token,
        uint64_t selected_off,
        int expert,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = 2;

    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0;
    if (row0 >= args.mid_dim || slot >= args.n_expert_used || token >= args.n_tokens) return;

    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride +
                              (uint64_t)slot * args.mid_dim;
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0 && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int nb = args.in_dim / QK_K;
    const uint64_t expert_gate = (uint64_t)(uint)expert * args.gate_expert_bytes;
    const uint64_t expert_up = (uint64_t)(uint)expert * args.up_expert_bytes;
    device const block_q4_K *xg =
        (device const block_q4_K *)(gate + expert_gate +
            (uint64_t)row0 * args.gate_row_bytes);
    device const block_q4_K *xu =
        (device const block_q4_K *)(up + expert_up +
            (uint64_t)row0 * args.up_row_bytes);
    device const float *y = x + (uint64_t)token * args.in_dim;
    device const float *y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    if (N_R0 == 4 && (nb & 3) == 2) {
        const short rp = ix >> 1, bh = ix & 1;
        const int half_nb = nb / 2;
        float g2[2] = {0.f, 0.f}, u2[2] = {0.f, 0.f};
        for (int k = 0; k < half_nb; k++) {
            const int ib = bh * half_nb + k;
            device const float *yb = y + (uint64_t)ib * QK_K + 64 * iq + 8 * ir;
            float yl[16];
            float yh[16];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short i = 0; i < 8; ++i) {
                yl[i + 0] = yb[i +   0]; sumy[0] += yl[i + 0];
                yl[i + 8] = yb[i +  32]; sumy[1] += yl[i + 8];
                yh[i + 0] = yb[i + 128]; sumy[2] += yh[i + 0];
                yh[i + 8] = yb[i + 160]; sumy[3] += yh[i + 8];
            }
            FOR_UNROLL (short j = 0; j < 2; j++) {
                const uint row = (uint)(rp * 2 + j);
                if (row0 + row >= args.mid_dim) continue;
                device const block_q4_K *bg =
                    (device const block_q4_K *)((device const char *)xg + (uint64_t)row * args.gate_row_bytes) + ib;
                device const block_q4_K *bu =
                    (device const block_q4_K *)((device const char *)xu + (uint64_t)row * args.up_row_bytes) + ib;
                g2[j] += core_moe_q4_K_block_dot(bg, iq, ir, yl, yh, sumy);
                u2[j] += core_moe_q4_K_block_dot(bu, iq, ir, yl, yh, sumy);
            }
        }
        FOR_UNROLL (short j = 0; j < 2; j++) {
            float g = g2[j], u = u2[j];
            g += simd_shuffle_xor(g, 1); g += simd_shuffle_xor(g, 2); g += simd_shuffle_xor(g, 4);
            g += simd_shuffle_xor(g, 8);
            u += simd_shuffle_xor(u, 1); u += simd_shuffle_xor(u, 2); u += simd_shuffle_xor(u, 4);
            u += simd_shuffle_xor(u, 8);
            const uint row = (uint)(rp * 2 + j);
            if ((tiisg & 15u) == 0u && row0 + row < args.mid_dim)
                mid[mid_base + row0 + row] =
                    core_moe_pair_swiglu(g, u, args.swiglu_clamp) * (ApplyWeight ? weights[selected_off] : 1.0f);
        }
        (void)scratch;
        return;
    }

    float sumg[N_R0] = {0.f};
    float sumu[N_R0] = {0.f};

    for (int ib = ix; ib < nb; ib += 4) {
        float yl[16];
        float yh[16];
        float4 sumy;
        core_moe_q4_K_load_y(y4, yl, yh, sumy);

        for (short row = 0;
             row < N_R0 && row0 + (uint)row < args.mid_dim;
             row++) {
            device const block_q4_K *bg =
                (device const block_q4_K *)(gate + expert_gate + (uint64_t)(row0 + (uint)row) * args.gate_row_bytes) + ib;
            device const block_q4_K *bu =
                (device const block_q4_K *)(up + expert_up + (uint64_t)(row0 + (uint)row) * args.up_row_bytes) + ib;
            core_moe_q4_K_block_unpacked wg, wu;
            core_moe_q4_K_block_load(bg, iq, ir, wg);
            core_moe_q4_K_block_load(bu, iq, ir, wu);
            core_moe_q4_K_block_accum_unpacked(sumg[row], wg, yl, yh, sumy);
            core_moe_q4_K_block_accum_unpacked(sumu[row], wu, yl, yh, sumy);
        }

        y4 += 4 * QK_K;
    }

    for (int row = 0;
         row < N_R0 && row0 + (uint)row < args.mid_dim;
         ++row) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0u) {
            mid[mid_base + row0 + (uint)row] =
                core_moe_pair_swiglu(g, u, args.swiglu_clamp) * (ApplyWeight ? weights[selected_off] : 1.0f);
        }
    }

    (void)scratch;
}

kernel void kernel_core_moe_q4_K_pair_swiglu2_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) return;
    core_moe_q4_K_pair_swiglu_simd_f32_impl<N_R0_GLM_Q4_PAIR2_K>(
        args, gate, up, x, weights, mid, scratch,
        tgpig, slot, token, selected_off,
        expert - args.tp_expert_base, tiisg, sgitg);
}

kernel void kernel_core_moe_q4_K_addr_pair_swiglu_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *gate_addrs,
        device const uint64_t *up_addrs,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;

    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    const short NSG = 2;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_Q4_K;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride +
                              (uint64_t)slot * args.mid_dim;
    if (row0 >= args.mid_dim) return;

    if (expert < 0 || (uint)expert >= args.n_total_expert ||
        !ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0_Q4_K && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }
    const uint64_t gate_addr = gate_addrs[(uint)expert];
    const uint64_t up_addr = up_addrs[(uint)expert];
    if (gate_addr == 0 || up_addr == 0) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0_Q4_K && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }

    ds4_metal_args_core_moe_pair local = args;
    local.n_total_expert = 1;
    local.gate_expert_bytes = 0;
    local.up_expert_bytes = 0;
    core_moe_q4_K_pair_swiglu_simd_f32_impl<N_R0_Q4_K>(
        local,
        reinterpret_cast<device const char *>(gate_addr),
        reinterpret_cast<device const char *>(up_addr),
        x, weights, mid, scratch,
        tgpig, slot, token, selected_off, 0, tiisg, sgitg);
}

kernel void kernel_core_moe_q4_K_addr_pair_swiglu_f32_masked(
        constant ds4_metal_args_core_moe_pair &args,
        constant uint32_t &active_mask,
        device const uint64_t *gate_addrs,
        device const uint64_t *up_addrs,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    if ((active_mask & (1u << slot)) == 0u) return;

    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    const short NSG = 2;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_Q4_K;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride +
                              (uint64_t)slot * args.mid_dim;
    if (row0 >= args.mid_dim) return;

    if (expert < 0 || (uint)expert >= args.n_total_expert ||
        !ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0_Q4_K && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }
    const uint64_t gate_addr = gate_addrs[(uint)expert];
    const uint64_t up_addr = up_addrs[(uint)expert];
    if (gate_addr == 0 || up_addr == 0) {
        if (tiisg == 0u) {
            for (short row = 0;
                 row < N_R0_Q4_K && row0 + (uint)row < args.mid_dim;
                 row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }

    ds4_metal_args_core_moe_pair local = args;
    local.n_total_expert = 1;
    local.gate_expert_bytes = 0;
    local.up_expert_bytes = 0;
    core_moe_q4_K_pair_swiglu_simd_f32_impl<N_R0_Q4_K>(
        local,
        reinterpret_cast<device const char *>(gate_addr),
        reinterpret_cast<device const char *>(up_addr),
        x, weights, mid, scratch,
        tgpig, slot, token, selected_off, 0, tiisg, sgitg);
}

kernel void kernel_core_moe_q4_K_pair_swiglu4_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) return;
    core_moe_q4_K_pair_swiglu_simd_f32_impl<N_R0_GLM_Q4_PAIR_K>(
        args, gate, up, x, weights, mid, scratch,
        tgpig, slot, token, selected_off,
        expert - args.tp_expert_base, tiisg, sgitg);
}

template <short NR0>
kernel void kernel_core_moe_q4_K_pair_swiglu_tail_f32_impl(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        device const float *shared_gate [[buffer(7)]],
        device const float *shared_up [[buffer(8)]],
        device float *shared_mid [[buffer(9)]],
        constant ds4_core_args_moe_tail &tail [[buffer(10)]],
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    if (core_moe_pair_tail_swiglu(tail, shared_gate, shared_up, shared_mid, tgpig, tiisg, sgitg)) return;
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) return;
    core_moe_q4_K_pair_swiglu_simd_f32_impl<NR0>(
        args, gate, up, x, weights, mid, scratch,
        tgpig, slot, token, selected_off,
        expert - args.tp_expert_base, tiisg, sgitg);
}

typedef decltype(kernel_core_moe_q4_K_pair_swiglu_tail_f32_impl<N_R0_GLM_Q4_PAIR2_K>)
    kernel_core_moe_q4_K_pair_swiglu2_tail_f32_t;
template [[host_name("kernel_core_moe_q4_K_pair_swiglu2_tail_f32")]] kernel
    kernel_core_moe_q4_K_pair_swiglu2_tail_f32_t kernel_core_moe_q4_K_pair_swiglu_tail_f32_impl<N_R0_GLM_Q4_PAIR2_K>;
typedef decltype(kernel_core_moe_q4_K_pair_swiglu_tail_f32_impl<N_R0_GLM_Q4_PAIR_K>)
    kernel_core_moe_q4_K_pair_swiglu4_tail_f32_t;
template [[host_name("kernel_core_moe_q4_K_pair_swiglu4_tail_f32")]] kernel
    kernel_core_moe_q4_K_pair_swiglu4_tail_f32_t kernel_core_moe_q4_K_pair_swiglu_tail_f32_impl<N_R0_GLM_Q4_PAIR_K>;

kernel void kernel_core_moe_q4_K_pair_swiglu4_pairmajor_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint pair = tgpig.x;
    const uint token = pair / args.n_expert_used;
    const uint slot = pair - token * args.n_expert_used;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                            args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) return;
    core_moe_q4_K_pair_swiglu_simd_f32_impl<N_R0_GLM_Q4_PAIR_K>(
        args, gate, up, x, weights, mid, scratch,
        uint3(tgpig.y, slot, token), slot, token, selected_off,
        expert - args.tp_expert_base, tiisg, sgitg);
}

kernel void kernel_core_moe_q4_K_addr_pair_swiglu4_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *gate_addrs,
        device const uint64_t *up_addrs,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    core_moe_pair_addr a;
    if (!core_moe_pair_addr_take(args, gate_addrs, up_addrs, selected[selected_off], a)) return;
    core_moe_q4_K_pair_swiglu_simd_f32_impl<N_R0_GLM_Q4_PAIR_K>(
        core_moe_pair_addr_args(args), a.gate, a.up, x, weights, mid, scratch,
        tgpig, slot, token, selected_off, a.expert, tiisg, sgitg);
}

static inline void core_moe_q5_K_pair_swiglu_f32_impl(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch,
        uint3 tgpig,
        uint slot,
        uint token,
        uint64_t selected_off,
        int expert,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = 2;
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_Q5_PAIR_K;
    if (row0 >= args.mid_dim || slot >= args.n_expert_used || token >= args.n_tokens) return;

    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride +
                              (uint64_t)slot * args.mid_dim;
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0u) {
            for (short row = 0; row < N_R0_Q5_PAIR_K && row0 + (uint)row < args.mid_dim; row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const uint bit0 = 2u * (uint)iq;
    const uint bit1 = bit0 + 1u;
    const uint bit2 = bit0 + 4u;
    const uint bit3 = bit0 + 5u;
    const int nb = args.in_dim / QK_K;

    const uint64_t expert_gate = (uint64_t)(uint)expert * args.gate_expert_bytes;
    const uint64_t expert_up = (uint64_t)(uint)expert * args.up_expert_bytes;
    device const block_q5_K *gate_rows =
        (device const block_q5_K *)(gate +
            expert_gate + (uint64_t)row0 * args.gate_row_bytes);
    device const block_q5_K *up_rows =
        (device const block_q5_K *)(up +
            expert_up + (uint64_t)row0 * args.up_row_bytes);
    device const float *y = x + (uint64_t)token * args.in_dim;
    device const float *y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    float sumg[N_R0_Q5_PAIR_K] = {0.f};
    float sumu[N_R0_Q5_PAIR_K] = {0.f};
    uint16_t sc16[4];
    thread const uint8_t *sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float yl[16];
        float yh[16];
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }

        device const uint16_t *scg = (device const uint16_t *)gate_rows[ib].scales + iq;
        device const uint16_t *qg1 = (device const uint16_t *)gate_rows[ib].qs + 16 * iq + 4 * ir;
        device const uint16_t *qhg = (device const uint16_t *)gate_rows[ib].qh + 4 * ir;
        device const half *dhg = &gate_rows[ib].d;
        device const uint16_t *scu = (device const uint16_t *)up_rows[ib].scales + iq;
        device const uint16_t *qu1 = (device const uint16_t *)up_rows[ib].qs + 16 * iq + 4 * ir;
        device const uint16_t *qhu = (device const uint16_t *)up_rows[ib].qh + 4 * ir;
        device const half *dhu = &up_rows[ib].d;

        for (short row = 0; row < N_R0_Q5_PAIR_K && row0 + (uint)row < args.mid_dim; row++) {
            sc16[0] = scg[0] & kmask1;
            sc16[1] = scg[2] & kmask1;
            sc16[2] = ((scg[4] >> 0) & kmask2) | ((scg[0] & kmask3) >> 2);
            sc16[3] = ((scg[4] >> 4) & kmask2) | ((scg[2] & kmask3) >> 2);

            device const uint16_t *qg2 = qg1 + 32;
            float4 accg = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                const uint ql1 = (uint)qg1[i];
                const uint ql2 = (uint)qg2[i];
                const uint hb = (uint)qhg[i];
                accg[0] += yl[2 * i + 0] *
                               (float)((ql1 & 0x000Fu) + (((hb >> bit0) & 1u) << 4u)) +
                           yl[2 * i + 1] *
                               (float)(((ql1 >> 8u) & 0x000Fu) + (((hb >> (bit0 + 8u)) & 1u) << 4u));
                accg[1] += yl[2 * i + 8] *
                               (float)(((ql1 >> 4u) & 0x000Fu) + (((hb >> bit1) & 1u) << 4u)) +
                           yl[2 * i + 9] *
                               (float)(((ql1 >> 12u) & 0x000Fu) + (((hb >> (bit1 + 8u)) & 1u) << 4u));
                accg[2] += yh[2 * i + 0] *
                               (float)((ql2 & 0x000Fu) + (((hb >> bit2) & 1u) << 4u)) +
                           yh[2 * i + 1] *
                               (float)(((ql2 >> 8u) & 0x000Fu) + (((hb >> (bit2 + 8u)) & 1u) << 4u));
                accg[3] += yh[2 * i + 8] *
                               (float)(((ql2 >> 4u) & 0x000Fu) + (((hb >> bit3) & 1u) << 4u)) +
                           yh[2 * i + 9] *
                               (float)(((ql2 >> 12u) & 0x000Fu) + (((hb >> (bit3 + 8u)) & 1u) << 4u));
            }

            sumg[row] += dhg[0] * (accg[0] * sc8[0] + accg[1] * sc8[1] +
                                   accg[2] * sc8[4] + accg[3] * sc8[5]) -
                         dhg[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                   sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            sc16[0] = scu[0] & kmask1;
            sc16[1] = scu[2] & kmask1;
            sc16[2] = ((scu[4] >> 0) & kmask2) | ((scu[0] & kmask3) >> 2);
            sc16[3] = ((scu[4] >> 4) & kmask2) | ((scu[2] & kmask3) >> 2);

            device const uint16_t *qu2 = qu1 + 32;
            float4 accu = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                const uint ql1 = (uint)qu1[i];
                const uint ql2 = (uint)qu2[i];
                const uint hb = (uint)qhu[i];
                accu[0] += yl[2 * i + 0] *
                               (float)((ql1 & 0x000Fu) + (((hb >> bit0) & 1u) << 4u)) +
                           yl[2 * i + 1] *
                               (float)(((ql1 >> 8u) & 0x000Fu) + (((hb >> (bit0 + 8u)) & 1u) << 4u));
                accu[1] += yl[2 * i + 8] *
                               (float)(((ql1 >> 4u) & 0x000Fu) + (((hb >> bit1) & 1u) << 4u)) +
                           yl[2 * i + 9] *
                               (float)(((ql1 >> 12u) & 0x000Fu) + (((hb >> (bit1 + 8u)) & 1u) << 4u));
                accu[2] += yh[2 * i + 0] *
                               (float)((ql2 & 0x000Fu) + (((hb >> bit2) & 1u) << 4u)) +
                           yh[2 * i + 1] *
                               (float)(((ql2 >> 8u) & 0x000Fu) + (((hb >> (bit2 + 8u)) & 1u) << 4u));
                accu[3] += yh[2 * i + 8] *
                               (float)(((ql2 >> 4u) & 0x000Fu) + (((hb >> bit3) & 1u) << 4u)) +
                           yh[2 * i + 9] *
                               (float)(((ql2 >> 12u) & 0x000Fu) + (((hb >> (bit3 + 8u)) & 1u) << 4u));
            }

            sumu[row] += dhu[0] * (accu[0] * sc8[0] + accu[1] * sc8[1] +
                                   accu[2] * sc8[4] + accu[3] * sc8[5]) -
                         dhu[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                   sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            qg1 += args.gate_row_bytes / 2;
            qhg += args.gate_row_bytes / 2;
            scg += args.gate_row_bytes / 2;
            dhg += args.gate_row_bytes / 2;
            qu1 += args.up_row_bytes / 2;
            qhu += args.up_row_bytes / 2;
            scu += args.up_row_bytes / 2;
            dhu += args.up_row_bytes / 2;
        }

        y4 += 4 * QK_K;
    }

    for (short row = 0; row < N_R0_Q5_PAIR_K && row0 + (uint)row < args.mid_dim; row++) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0u) {
            mid[mid_base + row0 + (uint)row] =
                core_moe_pair_swiglu(g, u, args.swiglu_clamp) * weights[selected_off];
        }
    }

    (void)scratch;
}

kernel void kernel_core_moe_q5_K_pair_swiglu_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    core_moe_q5_K_pair_swiglu_f32_impl(
        args, gate, up, x, weights, mid, scratch,
        tgpig, slot, token, selected_off, expert, tiisg, sgitg);
}

template <short N_R0>
static inline void core_moe_q8_0_pair_swiglu_impl(
        ds4_metal_args_core_moe_pair args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch,
        uint3 tgpig,
        uint slot,
        uint token,
        uint64_t selected_off,
        int expert,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = 2;
    constexpr short NQ = 8;

    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0;
    if (row0 >= args.mid_dim || slot >= args.n_expert_used || token >= args.n_tokens) return;

    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride +
                              (uint64_t)slot * args.mid_dim;
    if (expert < 0) {
        if (tiisg == 0u) {
            for (short row = 0; row < N_R0 && row0 + (uint)row < args.mid_dim; row++) {
                mid[mid_base + row0 + (uint)row] = 0.0f;
            }
        }
        return;
    }

    const short ix = tiisg / (N_SIMDWIDTH / NQ);
    const short il = tiisg % (N_SIMDWIDTH / NQ);
    const int nb = args.in_dim / QK8_0;
    const uint64_t expert_gate = (uint64_t)(uint)expert * args.gate_expert_bytes;
    const uint64_t expert_up = (uint64_t)(uint)expert * args.up_expert_bytes;

    device const block_q8_0 *xg[N_R0];
    device const block_q8_0 *xu[N_R0];
    FOR_UNROLL (short row = 0; row < N_R0; ++row) {
        xg[row] = (device const block_q8_0 *)(gate + expert_gate +
            (uint64_t)(row0 + (uint)row) * args.gate_row_bytes);
        xu[row] = (device const block_q8_0 *)(up + expert_up +
            (uint64_t)(row0 + (uint)row) * args.up_row_bytes);
    }

    float sumg[N_R0] = {0.f};
    float sumu[N_R0] = {0.f};
    float yl[NQ];
    device const float *yb = x + (uint64_t)token * args.in_dim + ix * QK8_0 + il * NQ;

    for (int ib = ix; ib < nb; ib += NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < N_R0 && row0 + (uint)row < args.mid_dim; row++) {
            sumg[row] += core_q8_0_block_dot(&xg[row][ib], il, yl);
            sumu[row] += core_q8_0_block_dot(&xu[row][ib], il, yl);
        }

        yb += NQ * QK8_0;
    }

    for (short row = 0; row < N_R0 && row0 + (uint)row < args.mid_dim; row++) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0u) {
            mid[mid_base + row0 + (uint)row] =
                core_moe_pair_swiglu(g, u, args.swiglu_clamp) * weights[selected_off];
        }
    }

    (void)scratch;
}

kernel void kernel_core_moe_q8_0_pair_swiglu_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    const int expert = selected[selected_off];
    const bool valid = expert >= 0 && (uint)expert < args.n_total_expert;
    if (valid && !ds4_tp_owns_expert(expert, args.n_total_expert,
                                     args.tp_rank, args.tp_world,
                                     args.tp_own_first, args.tp_own_count)) return;
    core_moe_q8_0_pair_swiglu_impl<N_R0_Q8_0>(
        args, gate, up, x, weights, mid, scratch,
        tgpig, slot, token, selected_off,
        valid ? expert - args.tp_expert_base : -1, tiisg, sgitg);
}

kernel void kernel_core_moe_q5_K_down_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = 2;
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_Q5_K;
    const uint token = tgpig.y;
    if (row0 >= args.out_dim || token >= args.n_tokens) return;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const uint bit0 = 2u * (uint)iq;
    const uint bit1 = bit0 + 1u;
    const uint bit2 = bit0 + 4u;
    const uint bit3 = bit0 + 5u;
    const int nb = args.mid_dim / QK_K;

    float sumf[N_R0_Q5_K] = {0.f};
    uint16_t sc16[4];
    thread const uint8_t *sc8 = (thread const uint8_t *)sc16;
    const uint64_t selected_base = (uint64_t)token * args.n_expert_used;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride;
    for (uint slot = 0; slot < args.n_expert_used; slot++) {
        const int expert = selected[selected_base + slot];
        if (expert < 0 || (uint)expert >= args.n_total_expert) continue;
        device const block_q5_K *x =
            (device const block_q5_K *)(down +
                (uint64_t)(uint)expert * args.down_expert_bytes +
                (uint64_t)row0 * args.down_row_bytes);
        device const float *y = mid + mid_base + (uint64_t)slot * args.mid_dim;
        device const float *y4 = y + ix * QK_K + 64 * iq + 8 * ir;

        for (int ib = ix; ib < nb; ib += 4) {
            float yl[16];
            float yh[16];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};

            for (short i = 0; i < 8; ++i) {
                yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
                yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
                yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
                yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
            }

            device const uint16_t *sc = (device const uint16_t *)x[ib].scales + iq;
            device const uint16_t *q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
            device const uint16_t *qh = (device const uint16_t *)x[ib].qh + 4 * ir;
            device const half *dh = &x[ib].d;

            for (short row = 0; row < N_R0_Q5_K && row0 + (uint)row < args.out_dim; row++) {
                sc16[0] = sc[0] & kmask1;
                sc16[1] = sc[2] & kmask1;
                sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

                device const uint16_t *q2 = q1 + 32;
                float4 acc = {0.f, 0.f, 0.f, 0.f};

                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    const uint ql1 = (uint)q1[i];
                    const uint ql2 = (uint)q2[i];
                    const uint hb = (uint)qh[i];
                    acc[0] += yl[2 * i + 0] *
                                  (float)((ql1 & 0x000Fu) + (((hb >> bit0) & 1u) << 4u)) +
                              yl[2 * i + 1] *
                                  (float)(((ql1 >> 8u) & 0x000Fu) + (((hb >> (bit0 + 8u)) & 1u) << 4u));
                    acc[1] += yl[2 * i + 8] *
                                  (float)(((ql1 >> 4u) & 0x000Fu) + (((hb >> bit1) & 1u) << 4u)) +
                              yl[2 * i + 9] *
                                  (float)(((ql1 >> 12u) & 0x000Fu) + (((hb >> (bit1 + 8u)) & 1u) << 4u));
                    acc[2] += yh[2 * i + 0] *
                                  (float)((ql2 & 0x000Fu) + (((hb >> bit2) & 1u) << 4u)) +
                              yh[2 * i + 1] *
                                  (float)(((ql2 >> 8u) & 0x000Fu) + (((hb >> (bit2 + 8u)) & 1u) << 4u));
                    acc[3] += yh[2 * i + 8] *
                                  (float)(((ql2 >> 4u) & 0x000Fu) + (((hb >> bit3) & 1u) << 4u)) +
                              yh[2 * i + 9] *
                                  (float)(((ql2 >> 12u) & 0x000Fu) + (((hb >> (bit3 + 8u)) & 1u) << 4u));
                }

                sumf[row] += dh[0] * (acc[0] * sc8[0] + acc[1] * sc8[1] +
                                      acc[2] * sc8[4] + acc[3] * sc8[5]) -
                             dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                      sumy[2] * sc8[6] + sumy[3] * sc8[7]);

                q1 += args.down_row_bytes / 2;
                qh += args.down_row_bytes / 2;
                sc += args.down_row_bytes / 2;
                dh += args.down_row_bytes / 2;
            }

            y4 += 4 * QK_K;
        }
    }

    for (short row = 0; row < N_R0_Q5_K && row0 + (uint)row < args.out_dim; row++) {
        const float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0u) {
            out[(uint64_t)token * args.out_dim + row0 + (uint)row] = sum_all;
        }
    }
}

kernel void kernel_core_moe_q2_K_down_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = 2;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_Q2_K;
    const uint token = tgpig.y;
    if (row0 >= args.out_dim || token >= args.n_tokens) return;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const short is = (8 * ir) / 16;
    const int nb = args.mid_dim / QK_K;
    float sumf[N_R0_Q2_K] = {0.f};
    const uint64_t selected_base = (uint64_t)token * args.n_expert_used;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride;
    for (uint slot = 0; slot < args.n_expert_used; slot++) {
        const int expert = selected[selected_base + slot];
        if (expert < 0 || (uint)expert >= args.n_total_expert) continue;
        if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                                args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) continue;
        device const block_q2_K *x =
            (device const block_q2_K *)(down +
                (uint64_t)(uint)(expert - args.tp_expert_base) * args.down_expert_bytes +
                (uint64_t)row0 * args.down_row_bytes);
        device const float *y = mid + mid_base + (uint64_t)slot * args.mid_dim;
        device const float *y4 = y + ix * QK_K + 128 * iq + 8 * ir;

        for (int ib = ix; ib < nb; ib += 4) {
            float yl[32];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short i = 0; i < 8; ++i) {
                yl[i +  0] = y4[i +  0]; sumy[0] += yl[i +  0];
                yl[i +  8] = y4[i + 32]; sumy[1] += yl[i +  8];
                yl[i + 16] = y4[i + 64]; sumy[2] += yl[i + 16];
                yl[i + 24] = y4[i + 96]; sumy[3] += yl[i + 24];
            }

            device const uint8_t *sc = (device const uint8_t *)x[ib].scales + 8 * iq + is;
            device const uint16_t *qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
            device const half *dh = &x[ib].d;
            for (short row = 0; row < N_R0_Q2_K && row0 + (uint)row < args.out_dim; row++) {
                float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                float4 acc2 = {0.f, 0.f, 0.f, 0.f};

                for (int i = 0; i < 8; i += 2) {
                    acc1[0] += yl[i +  0] * (qs[i / 2] & 0x0003);
                    acc2[0] += yl[i +  1] * (qs[i / 2] & 0x0300);
                    acc1[1] += yl[i +  8] * (qs[i / 2] & 0x000c);
                    acc2[1] += yl[i +  9] * (qs[i / 2] & 0x0c00);
                    acc1[2] += yl[i + 16] * (qs[i / 2] & 0x0030);
                    acc2[2] += yl[i + 17] * (qs[i / 2] & 0x3000);
                    acc1[3] += yl[i + 24] * (qs[i / 2] & 0x00c0);
                    acc2[3] += yl[i + 25] * (qs[i / 2] & 0xc000);
                }

                const float d = dh[0];
                const float m = dh[1] * 1.f / 16.f;
                sumf[row] += d * ((acc1[0] + 1.f / 256.f * acc2[0]) * (sc[0] & 0xF) * 1.f /  1.f +
                                  (acc1[1] + 1.f / 256.f * acc2[1]) * (sc[2] & 0xF) * 1.f /  4.f +
                                  (acc1[2] + 1.f / 256.f * acc2[2]) * (sc[4] & 0xF) * 1.f / 16.f +
                                  (acc1[3] + 1.f / 256.f * acc2[3]) * (sc[6] & 0xF) * 1.f / 64.f) -
                             m * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) +
                                  sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

                qs += args.down_row_bytes / 2;
                sc += args.down_row_bytes;
                dh += args.down_row_bytes / 2;
            }

            y4 += 4 * QK_K;
        }
    }

    for (short row = 0; row < N_R0_Q2_K && row0 + (uint)row < args.out_dim; row++) {
        const float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0u) {
            out[(uint64_t)token * args.out_dim + row0 + (uint)row] = sum_all;
        }
    }

    (void)scratch;
}

kernel void kernel_core_moe_q2_K_addr_down_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = 2;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_Q2_K;
    const uint token = tgpig.y;
    if (row0 >= args.out_dim || token >= args.n_tokens) return;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const short is = (8 * ir) / 16;
    const int nb = args.mid_dim / QK_K;
    float sumf[N_R0_Q2_K] = {0.f};
    const uint64_t selected_base = (uint64_t)token * args.n_expert_used;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride;
    for (uint slot = 0; slot < args.n_expert_used; slot++) {
        const int expert = selected[selected_base + slot];
        if (expert < 0 || (uint)expert >= args.n_total_expert) continue;
        if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                                args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) continue;
        const uint64_t down_addr = down_addrs[(uint)expert];
        if (down_addr == 0) continue;
        device const block_q2_K *x =
            (device const block_q2_K *)(reinterpret_cast<device const char *>(down_addr) +
                (uint64_t)row0 * args.down_row_bytes);
        device const float *y = mid + mid_base + (uint64_t)slot * args.mid_dim;
        device const float *y4 = y + ix * QK_K + 128 * iq + 8 * ir;

        for (int ib = ix; ib < nb; ib += 4) {
            float yl[32];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short i = 0; i < 8; ++i) {
                yl[i +  0] = y4[i +  0]; sumy[0] += yl[i +  0];
                yl[i +  8] = y4[i + 32]; sumy[1] += yl[i +  8];
                yl[i + 16] = y4[i + 64]; sumy[2] += yl[i + 16];
                yl[i + 24] = y4[i + 96]; sumy[3] += yl[i + 24];
            }

            device const uint8_t *sc = (device const uint8_t *)x[ib].scales + 8 * iq + is;
            device const uint16_t *qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
            device const half *dh = &x[ib].d;
            for (short row = 0; row < N_R0_Q2_K && row0 + (uint)row < args.out_dim; row++) {
                float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                float4 acc2 = {0.f, 0.f, 0.f, 0.f};

                for (int i = 0; i < 8; i += 2) {
                    acc1[0] += yl[i +  0] * (qs[i / 2] & 0x0003);
                    acc2[0] += yl[i +  1] * (qs[i / 2] & 0x0300);
                    acc1[1] += yl[i +  8] * (qs[i / 2] & 0x000c);
                    acc2[1] += yl[i +  9] * (qs[i / 2] & 0x0c00);
                    acc1[2] += yl[i + 16] * (qs[i / 2] & 0x0030);
                    acc2[2] += yl[i + 17] * (qs[i / 2] & 0x3000);
                    acc1[3] += yl[i + 24] * (qs[i / 2] & 0x00c0);
                    acc2[3] += yl[i + 25] * (qs[i / 2] & 0xc000);
                }

                const float d = dh[0];
                const float m = dh[1] * 1.f / 16.f;
                sumf[row] += d * ((acc1[0] + 1.f / 256.f * acc2[0]) * (sc[0] & 0xF) * 1.f /  1.f +
                                  (acc1[1] + 1.f / 256.f * acc2[1]) * (sc[2] & 0xF) * 1.f /  4.f +
                                  (acc1[2] + 1.f / 256.f * acc2[2]) * (sc[4] & 0xF) * 1.f / 16.f +
                                  (acc1[3] + 1.f / 256.f * acc2[3]) * (sc[6] & 0xF) * 1.f / 64.f) -
                             m * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) +
                                  sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

                qs += args.down_row_bytes / 2;
                sc += args.down_row_bytes;
                dh += args.down_row_bytes / 2;
            }

            y4 += 4 * QK_K;
        }
    }

    for (short row = 0; row < N_R0_Q2_K && row0 + (uint)row < args.out_dim; row++) {
        const float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0u) {
            out[(uint64_t)token * args.out_dim + row0 + (uint)row] = sum_all;
        }
    }

    (void)scratch;
}

template <bool Exact, bool Addr>
static inline void core_moe_q4_K_down_simd_body(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        device long *out_i64,
        uint row_group,
        uint token,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = 2;
    const short nr0 = N_R0_Q4_K;
    const int nb = args.mid_dim / QK_K;
    const uint row0 = (row_group * (uint)NSG + (uint)sgitg) * (uint)nr0;
    if (row0 >= args.out_dim || token >= args.n_tokens) return;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;

    if (Exact && N_R0_Q4_K == 2 && (nb & 3) == 2) {
        const short j = ix >> 1, bh = ix & 1;
        const int half_nb = nb / 2;
        const uint row = row0 + (uint)j;
        core_moe_exact_value exact_row = {};
        const uint64_t sel_base = (uint64_t)token * args.n_expert_used;
        const uint64_t mbase = (uint64_t)token * args.mid_token_stride;
        for (uint slot = 0; slot < args.n_expert_used; slot++) {
            const int expert = selected[sel_base + slot];
            if (expert < 0 || (uint)expert >= args.n_total_expert) continue;
            if (!ds4_tp_owns_expert(expert, args.n_total_expert, args.tp_rank, args.tp_world,
                                    args.tp_own_first, args.tp_own_count)) continue;
            device const char *base = core_moe_down_expert_base<Addr>(args, down, down_addrs, expert);
            if (Addr && base == nullptr) continue;
            device const float *y = mid + mbase + (uint64_t)slot * args.mid_dim;
            float part = 0.f;
            if (row < args.out_dim) {
                device const block_q4_K *x = (device const block_q4_K *)(base + (uint64_t)row * args.down_row_bytes);
                for (int k = 0; k < half_nb; k++) {
                    const int ib = bh * half_nb + k;
                    device const float *yb = y + (uint64_t)ib * QK_K + 64 * iq + 8 * ir;
                    float yl[16];
                    float yh[16];
                    float4 sumy = {0.f, 0.f, 0.f, 0.f};
                    for (short i = 0; i < 8; ++i) {
                        yl[i + 0] = yb[i +   0]; sumy[0] += yl[i + 0];
                        yl[i + 8] = yb[i +  32]; sumy[1] += yl[i + 8];
                        yh[i + 0] = yb[i + 128]; sumy[2] += yh[i + 0];
                        yh[i + 8] = yb[i + 160]; sumy[3] += yh[i + 8];
                    }
                    part += core_moe_q4_K_block_dot(x + ib, iq, ir, yl, yh, sumy);
                }
            }
            part += simd_shuffle_xor(part, 1); part += simd_shuffle_xor(part, 2);
            part += simd_shuffle_xor(part, 4); part += simd_shuffle_xor(part, 8);
            exact_row = core_moe_exact_accumulate(exact_row, part, args.exact_row_bytes != 0ul);
        }
        if ((tiisg & 15u) == 0u && row < args.out_dim)
            core_moe_pair_exact_store(args, out_i64, out, token, row, exact_row);
        return;
    }

    float sumf[N_R0_Q4_K] = {0.f};
    float slot_total[N_R0_Q4_K] = {0.f};
    core_moe_exact_value exact_sum[N_R0_Q4_K] = {};

    const uint64_t selected_base = (uint64_t)token * args.n_expert_used;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride;
    for (uint slot = 0; slot < args.n_expert_used; slot++) {
        const int expert = selected[selected_base + slot];
        if (expert < 0 || (uint)expert >= args.n_total_expert) continue;
        if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                                args.tp_rank, args.tp_world,
                            args.tp_own_first, args.tp_own_count)) continue;

        device const char *base = core_moe_down_expert_base<Addr>(args, down, down_addrs, expert);
        if (Addr && base == nullptr) continue;
        device const float *y = mid + mid_base + (uint64_t)slot * args.mid_dim;
        device const float *y4 = y + ix * QK_K + 64 * iq + 8 * ir;

        for (int ib = ix; ib < nb; ib += 4) {
            float yl[16];
            float yh[16];
            float4 sumy;
            core_moe_q4_K_load_y(y4, yl, yh, sumy);

            for (short row = 0; row < nr0 && row0 + (uint)row < args.out_dim; row++) {
                device const block_q4_K *xr =
                    (device const block_q4_K *)(base + (uint64_t)(row0 + (uint)row) * args.down_row_bytes);
                core_moe_q4_K_block_unpacked w;
                core_moe_q4_K_block_load(xr + ib, iq, ir, w);
                core_moe_q4_K_block_accum_unpacked(sumf[row], w, yl, yh, sumy);
            }

            y4 += 4 * QK_K;
        }
        for (short row = 0; row < nr0 && row0 + (uint)row < args.out_dim; row++) {
            const float sv = simd_sum(sumf[row]);
            sumf[row] = 0.f;
            if (Exact) {
                exact_sum[row] = core_moe_exact_accumulate(exact_sum[row], sv, args.exact_row_bytes != 0ul);
            } else {
                slot_total[row] += sv;
            }
        }
    }

    for (short row = 0; row < nr0 && row0 + (uint)row < args.out_dim; row++) {
        if (Exact) {
            if (tiisg == 0u) core_moe_pair_exact_store(args, out_i64, out, token, row0 + (uint)row, exact_sum[row]);
            continue;
        }
        if (tiisg == 0u) {
            out[(uint64_t)token * args.out_dim + row0 + (uint)row] = slot_total[row];
        }
    }
}

kernel void kernel_core_moe_q4_K_down_simd_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q4_K_down_simd_body<false, false>(args, down, nullptr, selected, mid, out, nullptr, tgpig.x, tgpig.y, tiisg, sgitg);
}

kernel void kernel_core_moe_q4_K_down_simd_tokmajor_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q4_K_down_simd_body<false, false>(args, down, nullptr, selected, mid, out, nullptr, tgpig.y, tgpig.x, tiisg, sgitg);
}

kernel void kernel_core_moe_q4_K_down_simd_i64(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q4_K_down_simd_body<true, false>(args, down, nullptr, selected, mid, nullptr, out, tgpig.x, tgpig.y, tiisg, sgitg);
}

kernel void kernel_core_moe_q4_K_down_simd_i64_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        device float *out_f32 [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q4_K_down_simd_body<true, false>(args, down, nullptr, selected, mid, out_f32, out, tgpig.x, tgpig.y, tiisg,
                                              sgitg);
}

kernel void kernel_core_moe_q4_K_addr_down_simd_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q4_K_down_simd_body<false, true>(args, nullptr, down_addrs, selected, mid, out, nullptr, tgpig.x, tgpig.y, tiisg, sgitg);
}

kernel void kernel_core_moe_q4_K_addr_down_simd_i64(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q4_K_down_simd_body<true, true>(args, nullptr, down_addrs, selected, mid, nullptr, out, tgpig.x, tgpig.y, tiisg, sgitg);
}

constant constexpr short CORE_MOE_DOWN_SLOTS = 4;
constant constexpr uint CORE_MOE_DOWN_TG_ROWS = 4u;

static inline float core_moe_q6_K_unpacked_acc(
        float acc, float d, float sc0, float sc2, float sc4, float sc6,
        half4 w0, half4 w1, half4 w2, half4 w3,
        float4 y0, float4 y1, float4 y2, float4 y3) {
#pragma clang fp reassociate(off)
    float4 sums = {0.f, 0.f, 0.f, 0.f};
    FOR_UNROLL (short l = 0; l < 4; ++l) {
        sums[0] += y0[l] * float(w0[l]);
        sums[1] += y1[l] * float(w1[l]);
        sums[2] += y2[l] * float(w2[l]);
        sums[3] += y3[l] * float(w3[l]);
    }
    return fma(d, sums[0] * sc0 + sums[1] * sc2 + sums[2] * sc4 + sums[3] * sc6, acc);
}

static inline float core_moe_q6_K_unpacked_acc_ptr(
        float acc, float d, float sc0, float sc2, float sc4, float sc6,
        half4 w0, half4 w1, half4 w2, half4 w3,
        device const float *y) {
    float4 y0, y1, y2, y3;
    FOR_UNROLL (short l = 0; l < 4; ++l) {
        y0[l] = y[l + 0];
        y1[l] = y[l + 32];
        y2[l] = y[l + 64];
        y3[l] = y[l + 96];
    }
    return core_moe_q6_K_unpacked_acc(acc, d, sc0, sc2, sc4, sc6, w0, w1, w2, w3, y0, y1, y2, y3);
}

template <bool Exact, bool Addr, short SS = 1>
static inline void core_moe_q6_K_down_body(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        device long *out_i64,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg,
        threadgroup core_moe_exact_value *red = nullptr) {
    static_assert(SS == 1 || Exact, "only integer partials may split an expert sum over simdgroups");
    const short NSG = 2;
    static_assert(SS == 1 || NSG * N_R0_Q6_K == CORE_MOE_DOWN_TG_ROWS, "a slot split covers the threadgroup's rows");
    constexpr uint kmask1 = 0x03u;
    constexpr uint kmask2 = 0x0Cu;
    constexpr uint kmask3 = 0x30u;
    constexpr uint kmask4 = 0xC0u;

    const uint rsg = (uint)sgitg % (uint)NSG, s0 = (uint)sgitg / (uint)NSG;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + rsg) * N_R0_Q6_K;
    const uint token = tgpig.y;
    if (token >= args.n_tokens) return;
    if (SS == 1 && row0 >= args.out_dim) return;

    const int nb = args.mid_dim / QK_K;
    float sumf[N_R0_Q6_K] = {0.f};
    core_moe_exact_value exact_sum[N_R0_Q6_K] = {};
    const short tid = tiisg / 2;
    const short ix = tiisg % 2;
    const short ip = tid / 8;
    const short il = tid % 8;
    const short l0 = 4 * il;
    const short is = 8 * ip + l0 / 16;
    const short y_offset = 128 * ip + l0;
    const short q_offset_l = 64 * ip + l0;
    const short q_offset_h = 32 * ip + l0;

    const uint64_t selected_base = (uint64_t)token * args.n_expert_used;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride;
    for (uint slot = s0; slot < args.n_expert_used; slot += (uint)SS) {
        const int expert = selected[selected_base + slot];
        if (expert < 0 || (uint)expert >= args.n_total_expert) continue;
        if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                                args.tp_rank, args.tp_world,
                                args.tp_own_first, args.tp_own_count)) continue;
        device const char *base = core_moe_down_expert_base<Addr>(args, down, down_addrs, expert);
        if (Addr && base == nullptr) continue;
        device const block_q6_K *x =
            (device const block_q6_K *)(base + (uint64_t)row0 * args.down_row_bytes);
        device const float *yy = mid + mid_base + (uint64_t)slot * args.mid_dim;

        for (int ib = ix; ib < nb; ib += 2) {
            device const uchar *q1 = x[ib].ql + q_offset_l;
            device const uchar *q2 = q1 + 32;
            device const uchar *qh = x[ib].qh + q_offset_h;
            device const char *sc = x[ib].scales + is;
            device const half *dh = &x[ib].d;
            device const float *y = yy + (uint64_t)ib * QK_K + y_offset;
            float4 y0, y1, y2, y3;
            FOR_UNROLL (short l = 0; l < 4; ++l) {
                y0[l] = y[l + 0];
                y1[l] = y[l + 32];
                y2[l] = y[l + 64];
                y3[l] = y[l + 96];
            }

            for (short row = 0; row < N_R0_Q6_K && row0 + (uint)row < args.out_dim; row++) {
                half4 w0, w1, w2, w3;
                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    const uint h = (uint)qh[l];
                    w0[l] = (half)((int)((q1[l] & 0x0Fu) | ((h & kmask1) << 4u)) - 32);
                    w1[l] = (half)((int)((q2[l] & 0x0Fu) | ((h & kmask2) << 2u)) - 32);
                    w2[l] = (half)((int)((q1[l] >> 4u) | (h & kmask3)) - 32);
                    w3[l] = (half)((int)((q2[l] >> 4u) | ((h & kmask4) >> 2u)) - 32);
                }
                sumf[row] = core_moe_q6_K_unpacked_acc(sumf[row], (float)dh[0], (float)sc[0], (float)sc[2],
                                                       (float)sc[4], (float)sc[6], w0, w1, w2, w3, y0, y1, y2, y3);

                q1 += args.down_row_bytes;
                q2 += args.down_row_bytes;
                qh += args.down_row_bytes;
                sc += args.down_row_bytes;
                dh += args.down_row_bytes / 2;
            }
        }
        if (Exact) {
            for (short row = 0; row < N_R0_Q6_K && row0 + (uint)row < args.out_dim; row++) {
                exact_sum[row] = core_moe_exact_accumulate(exact_sum[row], simd_sum(sumf[row]), args.exact_row_bytes != 0ul);
                sumf[row] = 0.f;
            }
        }
    }

    if (SS > 1) {
        if (tiisg == 0u)
            for (short row = 0; row < N_R0_Q6_K; row++)
                red[s0 * CORE_MOE_DOWN_TG_ROWS + rsg * (uint)N_R0_Q6_K + (uint)row] = exact_sum[row];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s0 == 0u && tiisg == 0u)
            for (short row = 0; row < N_R0_Q6_K && row0 + (uint)row < args.out_dim; row++) {
                core_moe_exact_value t = {};
                for (short s = 0; s < SS; s++)
                    t = core_moe_exact_add(t, red[(uint)s * CORE_MOE_DOWN_TG_ROWS + rsg * (uint)N_R0_Q6_K + (uint)row]);
                core_moe_pair_exact_store(args, out_i64, out, token, row0 + (uint)row, t);
            }
        return;
    }
    for (short row = 0; row < N_R0_Q6_K && row0 + (uint)row < args.out_dim; row++) {
        if (Exact) {
            if (tiisg == 0u) core_moe_pair_exact_store(args, out_i64, out, token, row0 + (uint)row, exact_sum[row]);
            continue;
        }
        const float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0u) {
            out[(uint64_t)token * args.out_dim + row0 + (uint)row] = sum_all;
        }
    }
}

kernel void kernel_core_moe_q6_K_down_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q6_K_down_body<false, false>(args, down, nullptr, selected, mid, out, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_core_moe_q6_K_down_i64(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q6_K_down_body<true, false>(args, down, nullptr, selected, mid, nullptr, out, tgpig, tiisg, sgitg);
}

kernel void kernel_core_moe_q6_K_down_i64_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        device float *out_f32 [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q6_K_down_body<true, false>(args, down, nullptr, selected, mid, out_f32, out, tgpig, tiisg, sgitg);
}

kernel void kernel_core_moe_q6_K_addr_down_i64(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q6_K_down_body<true, true>(args, nullptr, down_addrs, selected, mid, nullptr, out, tgpig, tiisg, sgitg);
}

kernel void kernel_core_moe_q6_K_down_i64_slots(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup core_moe_exact_value red[CORE_MOE_DOWN_SLOTS * CORE_MOE_DOWN_TG_ROWS];
    core_moe_q6_K_down_body<true, false, CORE_MOE_DOWN_SLOTS>(args, down, nullptr, selected, mid, nullptr, out, tgpig,
                                                            tiisg, sgitg, red);
}

kernel void kernel_core_moe_q6_K_down_i64_slots_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        device float *out_f32 [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup core_moe_exact_value red[CORE_MOE_DOWN_SLOTS * CORE_MOE_DOWN_TG_ROWS];
    core_moe_q6_K_down_body<true, false, CORE_MOE_DOWN_SLOTS>(args, down, nullptr, selected, mid, out_f32, out, tgpig,
                                                            tiisg, sgitg, red);
}

kernel void kernel_core_moe_q6_K_addr_down_i64_slots(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup core_moe_exact_value red[CORE_MOE_DOWN_SLOTS * CORE_MOE_DOWN_TG_ROWS];
    core_moe_q6_K_down_body<true, true, CORE_MOE_DOWN_SLOTS>(args, nullptr, down_addrs, selected, mid, nullptr, out,
                                                           tgpig, tiisg, sgitg, red);
}

kernel void kernel_core_moe_q8_0_addr_pair_swiglu_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *gate_addrs,
        device const uint64_t *up_addrs,
        device const float *x,
        device const int32_t *selected,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint token = tgpig.z;
    if (slot >= args.n_expert_used || token >= args.n_tokens) return;
    const uint64_t selected_off = (uint64_t)token * args.n_expert_used + slot;
    core_moe_pair_addr a;
    if (!core_moe_pair_addr_take(args, gate_addrs, up_addrs, selected[selected_off], a)) return;
    core_moe_q8_0_pair_swiglu_impl<N_R0_Q8_0>(
        core_moe_pair_addr_args(args), a.gate, a.up, x, weights, mid, scratch,
        tgpig, slot, token, selected_off, a.expert, tiisg, sgitg);
}

template <bool Exact, bool Addr>
static inline void core_moe_q8_0_down_body(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        device long *out_i64,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = 2;
    constexpr short NQ = 8;

    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_Q8_0;
    const uint token = tgpig.y;
    if (row0 >= args.out_dim || token >= args.n_tokens) return;

    const short ix = tiisg / (N_SIMDWIDTH / NQ);
    const short il = tiisg % (N_SIMDWIDTH / NQ);
    const int nb = args.mid_dim / QK8_0;

    float sumf[N_R0_Q8_0] = {0.f};
    core_moe_exact_value exact_sum[N_R0_Q8_0] = {};
    float yl[NQ];
    const uint64_t selected_base = (uint64_t)token * args.n_expert_used;
    const uint64_t mid_base = (uint64_t)token * args.mid_token_stride;
    for (uint slot = 0; slot < args.n_expert_used; slot++) {
        const int expert = selected[selected_base + slot];
        if (expert < 0 || (uint)expert >= args.n_total_expert) continue;
        if (!ds4_tp_owns_expert(expert, args.n_total_expert,
                                args.tp_rank, args.tp_world,
                                args.tp_own_first, args.tp_own_count)) continue;
        const uint64_t down_addr = Addr ? down_addrs[(uint)expert] : 0;
        if (Addr && down_addr == 0) continue;
        device const char *base = Addr ?
            reinterpret_cast<device const char *>(down_addr) :
            down + (uint64_t)(uint)(expert - args.tp_expert_base) * args.down_expert_bytes;

        device const block_q8_0 *ax[N_R0_Q8_0];
        FOR_UNROLL (short row = 0; row < N_R0_Q8_0; ++row) {
            ax[row] = (device const block_q8_0 *)(base +
                (uint64_t)(row0 + (uint)row) * args.down_row_bytes);
        }
        device const float *yb = mid + mid_base + (uint64_t)slot * args.mid_dim + ix * QK8_0 + il * NQ;

        for (int ib = ix; ib < nb; ib += NQ) {
            for (short i = 0; i < NQ; ++i) {
                yl[i] = yb[i];
            }

            for (short row = 0; row < N_R0_Q8_0 && row0 + (uint)row < args.out_dim; row++) {
                sumf[row] += core_q8_0_block_dot(&ax[row][ib], il, yl);
            }

            yb += NQ * QK8_0;
        }
        if (Exact) {
            for (short row = 0; row < N_R0_Q8_0 && row0 + (uint)row < args.out_dim; row++) {
                exact_sum[row] = core_moe_exact_accumulate(exact_sum[row], simd_sum(sumf[row]), args.exact_row_bytes != 0ul);
                sumf[row] = 0.f;
            }
        }
    }

    for (short row = 0; row < N_R0_Q8_0 && row0 + (uint)row < args.out_dim; row++) {
        if (Exact) {
            if (tiisg == 0u) core_moe_pair_exact_store(args, out_i64, out, token, row0 + (uint)row, exact_sum[row]);
            continue;
        }
        const float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0u) {
            out[(uint64_t)token * args.out_dim + row0 + (uint)row] = sum_all;
        }
    }
}

kernel void kernel_core_moe_q8_0_down_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q8_0_down_body<false, false>(args, down, nullptr, selected, mid, out, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_core_moe_q8_0_down_i64(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q8_0_down_body<true, false>(args, down, nullptr, selected, mid, nullptr, out, tgpig, tiisg, sgitg);
}

kernel void kernel_core_moe_q8_0_down_i64_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        device float *out_f32 [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q8_0_down_body<true, false>(args, down, nullptr, selected, mid, out_f32, out, tgpig, tiisg, sgitg);
}

kernel void kernel_core_moe_q8_0_addr_down_i64(
        constant ds4_metal_args_core_moe_pair &args,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float *mid,
        device long *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    core_moe_q8_0_down_body<true, true>(args, nullptr, down_addrs, selected, mid, nullptr, out, tgpig, tiisg, sgitg);
}

struct ds4_metal_args_core_moe_few_group {
    uint32_t n_tokens;
    uint32_t n_expert_used;
    uint32_t n_total_expert;
    uint32_t pair_x_groups;
    uint32_t down_x_groups;
    int32_t  tp_rank;
    int32_t  tp_world;
    int32_t  tp_expert_base;
    int32_t  tp_own_first;
    int32_t  tp_own_count;
};

constant constexpr uint32_t CORE_MOE_FEW_MAX_M = 8u;

struct ds4_core_moe_few_group_entry {
    int32_t  expert;
    uint32_t count;
    uint16_t tok_slot[8];
};

struct ds4_core_moe_few_group_buf {
    uint32_t pair_indirect[3];
    uint32_t n_groups;
    uint32_t down_indirect[3];
    uint32_t pad;
    ds4_core_moe_few_group_entry entries[256];
};

kernel void kernel_core_moe_few_group(
        constant ds4_metal_args_core_moe_few_group &args,
        device const int32_t *selected,
        device ds4_core_moe_few_group_buf *out,
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup int16_t exp_to_grp[1024];
    for (uint i = tiisg; i < args.n_total_expert; i += 32u) exp_to_grp[i] = -1;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg != 0u) return;
    uint32_t n_groups = 0u;
    int32_t inv_grp = -1;
    const uint32_t n_pairs = args.n_tokens * args.n_expert_used;
    for (uint32_t p = 0u; p < n_pairs; p++) {
        const int32_t e = selected[p];
        if (!ds4_tp_owns_expert(e, (int)args.n_total_expert, args.tp_rank, args.tp_world,
                                args.tp_own_first, args.tp_own_count))
            continue;
        if (e < 0 || (uint32_t)e >= args.n_total_expert) {
            if (inv_grp >= 0 && out->entries[inv_grp].count < CORE_MOE_FEW_MAX_M) {
                const uint32_t c = out->entries[inv_grp].count;
                out->entries[inv_grp].tok_slot[c] = (uint16_t)p;
                out->entries[inv_grp].count = c + 1u;
            } else {
                inv_grp = (int32_t)n_groups++;
                out->entries[inv_grp].expert = -1;
                out->entries[inv_grp].count = 1u;
                out->entries[inv_grp].tok_slot[0] = (uint16_t)p;
            }
            continue;
        }
        int16_t g = exp_to_grp[e];
        if (g >= 0 && out->entries[g].count < CORE_MOE_FEW_MAX_M) {
            const uint32_t c = out->entries[g].count;
            out->entries[g].tok_slot[c] = (uint16_t)p;
            out->entries[g].count = c + 1u;
        } else {
            g = (int16_t)n_groups++;
            exp_to_grp[e] = g;
            out->entries[g].expert = e - args.tp_expert_base;
            out->entries[g].count = 1u;
            out->entries[g].tok_slot[0] = (uint16_t)p;
        }
    }
    const uint32_t gy = n_groups > 0u ? n_groups : 1u;
    out->pair_indirect[0] = args.pair_x_groups;
    out->pair_indirect[1] = gy;
    out->pair_indirect[2] = 1u;
    out->n_groups = n_groups;
    out->down_indirect[0] = args.down_x_groups;
    out->down_indirect[1] = gy;
    out->down_indirect[2] = 1u;
    out->pad = 0u;
}

kernel void kernel_core_moe_q6_K_down_grouped_part(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const ds4_core_moe_few_group_buf *grp_buf,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = 2;
    constexpr uint kmask1 = 0x03u;
    constexpr uint kmask2 = 0x0Cu;
    constexpr uint kmask3 = 0x30u;
    constexpr uint kmask4 = 0xC0u;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_Q6_K;
    const uint u = tgpig.y;
    if (row0 >= args.out_dim || u >= grp_buf->n_groups) return;

    device const ds4_core_moe_few_group_entry &entry = grp_buf->entries[u];
    const int expert = entry.expert;
    if (expert < 0) return;
    const uint count = entry.count;

    const int nb = args.mid_dim / QK_K;
    const short tid = tiisg / 2;
    const short ix = tiisg % 2;
    const short ip = tid / 8;
    const short il = tid % 8;
    const short l0 = 4 * il;
    const short is = 8 * ip + l0 / 16;
    const short y_offset = 128 * ip + l0;
    const short q_offset_l = 64 * ip + l0;
    const short q_offset_h = 32 * ip + l0;
    device const char *base = down + (uint64_t)(uint)expert * args.down_expert_bytes;

    for (uint m0 = 0u; m0 < count; m0 += 5u) {
        const uint mc = min(5u, count - m0);
        const uint p0 = (uint)entry.tok_slot[m0 + 0u];
        const uint p1 = mc > 1u ? (uint)entry.tok_slot[m0 + 1u] : p0;
        const uint p2 = mc > 2u ? (uint)entry.tok_slot[m0 + 2u] : p0;
        const uint p3 = mc > 3u ? (uint)entry.tok_slot[m0 + 3u] : p0;
        const uint p4 = mc > 4u ? (uint)entry.tok_slot[m0 + 4u] : p0;
        const uint t0 = p0 / args.n_expert_used, s0 = p0 - t0 * args.n_expert_used;
        const uint t1 = p1 / args.n_expert_used, s1 = p1 - t1 * args.n_expert_used;
        const uint t2 = p2 / args.n_expert_used, s2 = p2 - t2 * args.n_expert_used;
        const uint t3 = p3 / args.n_expert_used, s3 = p3 - t3 * args.n_expert_used;
        const uint t4 = p4 / args.n_expert_used, s4 = p4 - t4 * args.n_expert_used;
        device const float *yy0 = mid + (uint64_t)t0 * args.mid_token_stride + (uint64_t)s0 * args.mid_dim + y_offset;
        device const float *yy1 = mid + (uint64_t)t1 * args.mid_token_stride + (uint64_t)s1 * args.mid_dim + y_offset;
        device const float *yy2 = mid + (uint64_t)t2 * args.mid_token_stride + (uint64_t)s2 * args.mid_dim + y_offset;
        device const float *yy3 = mid + (uint64_t)t3 * args.mid_token_stride + (uint64_t)s3 * args.mid_dim + y_offset;
        device const float *yy4 = mid + (uint64_t)t4 * args.mid_token_stride + (uint64_t)s4 * args.mid_dim + y_offset;
        for (short row = 0; row < N_R0_Q6_K && row0 + (uint)row < args.out_dim; row++) {
            device const block_q6_K *xr =
                (device const block_q6_K *)(base + (uint64_t)(row0 + (uint)row) * args.down_row_bytes);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f;
            for (int ib = ix; ib < nb; ib += 2) {
                device const uchar *q1 = xr[ib].ql + q_offset_l;
                device const uchar *q2 = q1 + 32;
                device const uchar *qh = xr[ib].qh + q_offset_h;
                device const char *sc = xr[ib].scales + is;
                const float d = (float)xr[ib].d;
                const float sc0 = (float)sc[0], sc2 = (float)sc[2], sc4 = (float)sc[4], sc6 = (float)sc[6];
                half4 w0, w1, w2, w3;
                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    const uint h = (uint)qh[l];
                    w0[l] = (half)((int)((q1[l] & 0x0Fu) | ((h & kmask1) << 4u)) - 32);
                    w1[l] = (half)((int)((q2[l] & 0x0Fu) | ((h & kmask2) << 2u)) - 32);
                    w2[l] = (half)((int)((q1[l] >> 4u) | (h & kmask3)) - 32);
                    w3[l] = (half)((int)((q2[l] >> 4u) | ((h & kmask4) >> 2u)) - 32);
                }
                const uint64_t boff = (uint64_t)ib * QK_K;
                a0 = core_moe_q6_K_unpacked_acc_ptr(a0, d, sc0, sc2, sc4, sc6, w0, w1, w2, w3, yy0 + boff);
                if (mc > 1u) a1 = core_moe_q6_K_unpacked_acc_ptr(a1, d, sc0, sc2, sc4, sc6, w0, w1, w2, w3, yy1 + boff);
                if (mc > 2u) a2 = core_moe_q6_K_unpacked_acc_ptr(a2, d, sc0, sc2, sc4, sc6, w0, w1, w2, w3, yy2 + boff);
                if (mc > 3u) a3 = core_moe_q6_K_unpacked_acc_ptr(a3, d, sc0, sc2, sc4, sc6, w0, w1, w2, w3, yy3 + boff);
                if (mc > 4u) a4 = core_moe_q6_K_unpacked_acc_ptr(a4, d, sc0, sc2, sc4, sc6, w0, w1, w2, w3, yy4 + boff);
            }
            const float r0 = simd_sum(a0);
            if (tiisg == 0u) part[(uint64_t)p0 * args.out_dim + row0 + (uint)row] = r0;
            if (mc > 1u) {
                const float r1 = simd_sum(a1);
                if (tiisg == 0u) part[(uint64_t)p1 * args.out_dim + row0 + (uint)row] = r1;
            }
            if (mc > 2u) {
                const float r2 = simd_sum(a2);
                if (tiisg == 0u) part[(uint64_t)p2 * args.out_dim + row0 + (uint)row] = r2;
            }
            if (mc > 3u) {
                const float r3 = simd_sum(a3);
                if (tiisg == 0u) part[(uint64_t)p3 * args.out_dim + row0 + (uint)row] = r3;
            }
            if (mc > 4u) {
                const float r4 = simd_sum(a4);
                if (tiisg == 0u) part[(uint64_t)p4 * args.out_dim + row0 + (uint)row] = r4;
            }
        }
    }
}

kernel void kernel_core_moe_q4_K_pair_swiglu1_grouped_f32(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *gate,
        device const char *up,
        device const float *x,
        device const ds4_core_moe_few_group_buf *grp_buf,
        device const float *weights,
        device float *mid,
        threadgroup float *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = 2;
    const int nb = args.in_dim / QK_K;
    const bool half_nb_mode = (nb & 3) == 2;
    const uint rstep = half_nb_mode ? 2u : (uint)N_R0_GLM_Q4_PAIR2_K;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * rstep;
    const uint u = tgpig.y;
    if (row0 >= args.mid_dim || u >= grp_buf->n_groups) return;

    device const ds4_core_moe_few_group_entry &entry = grp_buf->entries[u];
    const int expert = entry.expert;
    const uint count = entry.count;
    if (expert < 0) {
        if (tiisg == 0u) {
            for (uint m = 0u; m < count; m++) {
                const uint p = (uint)entry.tok_slot[m];
                const uint tok = p / args.n_expert_used;
                const uint slot = p - tok * args.n_expert_used;
                const uint64_t mbase = (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim;
                for (uint row = 0u; row < rstep && row0 + row < args.mid_dim; row++) {
                    mid[mbase + row0 + row] = 0.0f;
                }
            }
        }
        return;
    }

    if (!half_nb_mode && count == 1u) {
        const uint p0 = (uint)entry.tok_slot[0];
        const uint tok0 = p0 / args.n_expert_used;
        const uint slot0 = p0 - tok0 * args.n_expert_used;
        core_moe_q4_K_pair_swiglu_simd_f32_impl<N_R0_GLM_Q4_PAIR2_K>(
            args, gate, up, x, weights, mid, scratch,
            uint3(tgpig.x, slot0, tok0), slot0, tok0, (uint64_t)p0, expert, tiisg, sgitg);
        return;
    }

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const uint64_t expert_gate = (uint64_t)(uint)expert * args.gate_expert_bytes;
    const uint64_t expert_up = (uint64_t)(uint)expert * args.up_expert_bytes;

    if (half_nb_mode) {
        const short j = ix >> 1, bh = ix & 1;
        const int half_nb = nb / 2;
        const uint row = row0 + (uint)j;
        for (uint m0 = 0u; m0 < count; m0 += 4u) {
            const uint mc = min(4u, count - m0);
            uint pm[4];
            uint64_t mbase[4];
            device const float *yb_base[4];
            FOR_UNROLL (short m = 0; m < 4; ++m) {
                const uint p = (uint)m < mc ? (uint)entry.tok_slot[m0 + (uint)m] : (uint)entry.tok_slot[m0];
                const uint tok = p / args.n_expert_used;
                const uint slot = p - tok * args.n_expert_used;
                pm[m] = p;
                mbase[m] = (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim;
                yb_base[m] = x + (uint64_t)tok * args.in_dim + 64 * iq + 8 * ir;
            }
            float g[4] = {0.f, 0.f, 0.f, 0.f};
            float ua[4] = {0.f, 0.f, 0.f, 0.f};
            if (row < args.mid_dim) {
                device const block_q4_K *xg =
                    (device const block_q4_K *)(gate + expert_gate + (uint64_t)row * args.gate_row_bytes);
                device const block_q4_K *xu =
                    (device const block_q4_K *)(up + expert_up + (uint64_t)row * args.up_row_bytes);
                for (int k = 0; k < half_nb; k++) {
                    const int ib = bh * half_nb + k;
                    core_moe_q4_K_block_unpacked wg, wu;
                    core_moe_q4_K_block_load(xg + ib, iq, ir, wg);
                    core_moe_q4_K_block_load(xu + ib, iq, ir, wu);
                    const uint64_t boff = (uint64_t)ib * QK_K;
                    FOR_UNROLL (short m = 0; m < 4; ++m) {
                        if ((uint)m < mc) {
                            float yl[16], yh[16];
                            float4 sumy;
                            core_moe_q4_K_load_y(yb_base[m] + boff, yl, yh, sumy);
                            core_moe_q4_K_block_accum_unpacked(g[m], wg, yl, yh, sumy);
                            core_moe_q4_K_block_accum_unpacked(ua[m], wu, yl, yh, sumy);
                        }
                    }
                }
            }
            FOR_UNROLL (short m = 0; m < 4; ++m) {
                if ((uint)m < mc) {
                    float gv = g[m], uv = ua[m];
                    gv += simd_shuffle_xor(gv, 1); gv += simd_shuffle_xor(gv, 2);
                    gv += simd_shuffle_xor(gv, 4); gv += simd_shuffle_xor(gv, 8);
                    uv += simd_shuffle_xor(uv, 1); uv += simd_shuffle_xor(uv, 2);
                    uv += simd_shuffle_xor(uv, 4); uv += simd_shuffle_xor(uv, 8);
                    if ((tiisg & 15u) == 0u && row < args.mid_dim) {
                        mid[mbase[m] + row] =
                            core_moe_pair_swiglu(gv, uv, args.swiglu_clamp) * weights[pm[m]];
                    }
                }
            }
        }
        (void)scratch;
        return;
    }

    for (uint m0 = 0u; m0 < count; m0 += 4u) {
        const uint mc = min(4u, count - m0);
        uint pm[4];
        uint64_t mbase[4];
        device const float *yb_base[4];
        FOR_UNROLL (short m = 0; m < 4; ++m) {
            const uint p = (uint)m < mc ? (uint)entry.tok_slot[m0 + (uint)m] : (uint)entry.tok_slot[m0];
            const uint tok = p / args.n_expert_used;
            const uint slot = p - tok * args.n_expert_used;
            pm[m] = p;
            mbase[m] = (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim;
            yb_base[m] = x + (uint64_t)tok * args.in_dim + 64 * iq + 8 * ir;
        }
        for (short r = 0; r < N_R0_GLM_Q4_PAIR2_K && row0 + (uint)r < args.mid_dim; r++) {
            const uint row = row0 + (uint)r;
            device const block_q4_K *xg =
                (device const block_q4_K *)(gate + expert_gate + (uint64_t)row * args.gate_row_bytes);
            device const block_q4_K *xu =
                (device const block_q4_K *)(up + expert_up + (uint64_t)row * args.up_row_bytes);
            float g[4] = {0.f, 0.f, 0.f, 0.f};
            float ua[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ib = ix; ib < nb; ib += 4) {
                core_moe_q4_K_block_unpacked wg, wu;
                core_moe_q4_K_block_load(xg + ib, iq, ir, wg);
                core_moe_q4_K_block_load(xu + ib, iq, ir, wu);
                const uint64_t boff = (uint64_t)ib * QK_K;
                FOR_UNROLL (short m = 0; m < 4; ++m) {
                    if ((uint)m < mc) {
                        float yl[16], yh[16];
                        float4 sumy;
                        core_moe_q4_K_load_y(yb_base[m] + boff, yl, yh, sumy);
                        core_moe_q4_K_block_accum_unpacked(g[m], wg, yl, yh, sumy);
                        core_moe_q4_K_block_accum_unpacked(ua[m], wu, yl, yh, sumy);
                    }
                }
            }
            FOR_UNROLL (short m = 0; m < 4; ++m) {
                if ((uint)m < mc) {
                    const float gv = simd_sum(g[m]);
                    const float uv = simd_sum(ua[m]);
                    if (tiisg == 0u) {
                        mid[mbase[m] + row] =
                            core_moe_pair_swiglu(gv, uv, args.swiglu_clamp) * weights[pm[m]];
                    }
                }
            }
        }
    }
    (void)scratch;
}

kernel void kernel_core_moe_q4_K_down_grouped_part(
        constant ds4_metal_args_core_moe_pair &args,
        device const char *down,
        device const ds4_core_moe_few_group_buf *grp_buf,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = 2;
    const uint row0 = ((uint)tgpig.x * (uint)NSG + (uint)sgitg) * N_R0_Q4_K;
    const uint u = tgpig.y;
    if (row0 >= args.out_dim || u >= grp_buf->n_groups) return;

    device const ds4_core_moe_few_group_entry &entry = grp_buf->entries[u];
    const int expert = entry.expert;
    if (expert < 0) return;
    const uint count = entry.count;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int nb = args.mid_dim / QK_K;
    device const char *base = down + (uint64_t)(uint)expert * args.down_expert_bytes;

    if (N_R0_Q4_K == 2 && (nb & 3) == 2) {
        const short j = ix >> 1, bh = ix & 1;
        const int half_nb = nb / 2;
        const uint row = row0 + (uint)j;
        for (uint m0 = 0u; m0 < count; m0 += 4u) {
            const uint mc = min(4u, count - m0);
            uint pm[4];
            device const float *yb_base[4];
            FOR_UNROLL (short m = 0; m < 4; ++m) {
                const uint p = (uint)m < mc ? (uint)entry.tok_slot[m0 + (uint)m] : (uint)entry.tok_slot[m0];
                const uint tok = p / args.n_expert_used;
                const uint slot = p - tok * args.n_expert_used;
                pm[m] = p;
                yb_base[m] = mid + (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim + 64 * iq + 8 * ir;
            }
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            if (row < args.out_dim) {
                device const block_q4_K *xd =
                    (device const block_q4_K *)(base + (uint64_t)row * args.down_row_bytes);
                for (int k = 0; k < half_nb; k++) {
                    const int ib = bh * half_nb + k;
                    core_moe_q4_K_block_unpacked w;
                    core_moe_q4_K_block_load(xd + ib, iq, ir, w);
                    const uint64_t boff = (uint64_t)ib * QK_K;
                    FOR_UNROLL (short m = 0; m < 4; ++m) {
                        if ((uint)m < mc) {
                            float yl[16], yh[16];
                            float4 sumy;
                            core_moe_q4_K_load_y(yb_base[m] + boff, yl, yh, sumy);
                            core_moe_q4_K_block_accum_unpacked(acc[m], w, yl, yh, sumy);
                        }
                    }
                }
            }
            FOR_UNROLL (short m = 0; m < 4; ++m) {
                if ((uint)m < mc) {
                    float rv = acc[m];
                    rv += simd_shuffle_xor(rv, 1); rv += simd_shuffle_xor(rv, 2);
                    rv += simd_shuffle_xor(rv, 4); rv += simd_shuffle_xor(rv, 8);
                    if ((tiisg & 15u) == 0u && row < args.out_dim)
                        part[(uint64_t)pm[m] * args.out_dim + row] = rv;
                }
            }
        }
        return;
    }

    for (uint m0 = 0u; m0 < count; m0 += 4u) {
        const uint mc = min(4u, count - m0);
        uint pm[4];
        device const float *yb_base[4];
        FOR_UNROLL (short m = 0; m < 4; ++m) {
            const uint p = (uint)m < mc ? (uint)entry.tok_slot[m0 + (uint)m] : (uint)entry.tok_slot[m0];
            const uint tok = p / args.n_expert_used;
            const uint slot = p - tok * args.n_expert_used;
            pm[m] = p;
            yb_base[m] = mid + (uint64_t)tok * args.mid_token_stride + (uint64_t)slot * args.mid_dim + 64 * iq + 8 * ir;
        }
        for (short r = 0; r < N_R0_Q4_K && row0 + (uint)r < args.out_dim; r++) {
            const uint row = row0 + (uint)r;
            device const block_q4_K *xd =
                (device const block_q4_K *)(base + (uint64_t)row * args.down_row_bytes);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ib = ix; ib < nb; ib += 4) {
                core_moe_q4_K_block_unpacked w;
                core_moe_q4_K_block_load(xd + ib, iq, ir, w);
                const uint64_t boff = (uint64_t)ib * QK_K;
                FOR_UNROLL (short m = 0; m < 4; ++m) {
                    if ((uint)m < mc) {
                        float yl[16], yh[16];
                        float4 sumy;
                        core_moe_q4_K_load_y(yb_base[m] + boff, yl, yh, sumy);
                        core_moe_q4_K_block_accum_unpacked(acc[m], w, yl, yh, sumy);
                    }
                }
            }
            FOR_UNROLL (short m = 0; m < 4; ++m) {
                if ((uint)m < mc) {
                    const float rv = simd_sum(acc[m]);
                    if (tiisg == 0u) part[(uint64_t)pm[m] * args.out_dim + row] = rv;
                }
            }
        }
    }
}
