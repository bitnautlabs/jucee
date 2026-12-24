#define CORE_MOE_HC_CHUNKS 8
#define CORE_MOE_ROUTER_MAX_EXPERT 512

template [[host_name("kernel_mul_mm_q2_K_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q2_K, 16, dequantize_q2_K, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_iq2_xxs, 16, dequantize_iq2_xxs, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_mxfp4_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_mxfp4, 2, dequantize_mxfp4, float, float4x4, float, float2x4>;

#ifdef DS4_METAL_HAS_TENSOR
typedef ds4_core_stage_deq<block_q2_K,    dequantize_q2_K>    ds4_core_stage_q2_K;
typedef ds4_core_stage_deq<block_iq2_xxs, dequantize_iq2_xxs> ds4_core_stage_iq2_xxs;
typedef ds4_core_stage_deq<block_mxfp4,   dequantize_mxfp4>   ds4_core_stage_mxfp4;

DS4_CORE_MM("q2_K",    block_q2_K,    16, dequantize_q2_K,    ds4_core_stage_q2_K)
DS4_CORE_MM("iq2_xxs", block_iq2_xxs, 16, dequantize_iq2_xxs, ds4_core_stage_iq2_xxs)
DS4_CORE_MM("mxfp4",   block_mxfp4,   2,  dequantize_mxfp4,   ds4_core_stage_mxfp4)
#endif

static inline float core_moe_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

static inline float core_moe_silu(float x) {
    return x * core_moe_sigmoid(x);
}

static inline float core_moe_hc_inject_weight(device const float *inj_part, uint hc, uint s) {
    float a = 0.0f;
#ifndef DS4_METAL_DISABLE_HC_PRELOAD
    const uint n = hc * CORE_MOE_HC_CHUNKS;
    for (uint src0 = 0; src0 < n; src0 += 16u) {
        float v[16];
        for (uint k = 0; k < 16u; k++) v[k] = inj_part[min(src0 + k, n - 1u) * hc + s];
        for (uint k = 0; k < 16u && src0 + k < n; k++) a += v[k];
    }
#else
    for (uint src = 0; src < hc * CORE_MOE_HC_CHUNKS; src++) a += inj_part[src * hc + s];
#endif
    return 2.0f * core_moe_sigmoid(a / (float)hc);
}

struct ds4_core_args_moe_tp_owner_mask {
    uint32_t n;
    uint32_t first;
    uint32_t count;
    uint32_t pad;
};

kernel void kernel_core_moe_tp_owner_mask(
        constant ds4_core_args_moe_tp_owner_mask & args,
        device int32_t *selected,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    const int32_t e = selected[gid];
    if (e < (int32_t)args.first || e >= (int32_t)(args.first + args.count)) selected[gid] = -1;
}

struct ds4_core_args_moe_reduce {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t dim;
    uint32_t shared_src;
    uint32_t n_hc;
    uint32_t part_stride;
    uint32_t owned_only;
    uint32_t preweighted;
};

template <typename S, typename PART_T = float>
kernel void kernel_core_moe_reduce_impl(
        constant ds4_core_args_moe_reduce & args,
        device const PART_T *part,
        device const float *weights,
        device const float *shared_gate,
        device float       *out,
        device S           *R,
        device const float *inj,
        device const float *shared,
        device const int32_t *selected,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint d = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    threadgroup float wgt[8];
    threadgroup float sw[32];
    threadgroup int32_t sel_tg[32];
    threadgroup float sh_g;
    if (args.n_hc && tid < args.n_hc) {
        wgt[tid] = core_moe_hc_inject_weight(inj + (uint64_t)tok * args.n_hc * CORE_MOE_HC_CHUNKS * args.n_hc, args.n_hc, tid);
    }
    const bool owned_only = (args.owned_only & 1u) != 0u;
    const bool vec4 = (args.owned_only & 2u) != 0u;
    const bool use_tg_slots = args.n_slots <= 32u;
    if (use_tg_slots && tid < args.n_slots) {
        if (!args.preweighted) sw[tid] = weights[(uint64_t)tok * args.n_slots + tid];
        if (owned_only) sel_tg[tid] = selected[(uint64_t)tok * args.n_slots + tid];
    }
    if (tid == 0u) sh_g = args.shared_src ? core_moe_sigmoid(shared_gate[tok]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (vec4) {
        const uint dim4 = args.dim >> 2;
        if (d >= dim4) return;
        float4 acc = 0.0f;
        bool any = false;
        const uint64_t pbase4 = (uint64_t)tok * args.part_stride * dim4 + d;
        for (uint s = 0; s < args.n_slots; s++) {
            const int32_t se = owned_only ? (use_tg_slots ? sel_tg[s] : selected[(uint64_t)tok * args.n_slots + s]) : 0;
            if (owned_only && se < 0) continue;
            float4 p;
            if constexpr (metal::is_same_v<PART_T, float>) {
                p = ((device const float4 *)part)[pbase4 + (uint64_t)s * dim4];
            } else {
                p = float4(((device const bfloat4 *)part)[pbase4 + (uint64_t)s * dim4]);
            }
            if (args.preweighted) {
                acc = any ? acc + p : p;
                any = true;
            } else {
                const float w = use_tg_slots ? sw[s] : weights[(uint64_t)tok * args.n_slots + s];
                acc = fma(float4(w), p, acc);
            }
        }
        if (args.shared_src == 1u) {
            float4 sp;
            if constexpr (metal::is_same_v<PART_T, float>) {
                sp = ((device const float4 *)part)[pbase4 + (uint64_t)args.n_slots * dim4];
            } else {
                sp = float4(((device const bfloat4 *)part)[pbase4 + (uint64_t)args.n_slots * dim4]);
            }
            acc = fma(float4(sh_g), sp, acc);
        } else if (args.shared_src == 2u) {
            acc = fma(float4(sh_g), ((device const float4 *)shared)[(uint64_t)tok * dim4 + d], acc);
        }
        ((device float4 *)out)[(uint64_t)tok * dim4 + d] = acc;
        if (args.n_hc) {
            device S *r = R + (uint64_t)tok * args.dim * args.n_hc;
            for (uint s = 0; s < args.n_hc; s++) {
                device S *rs = r + s * args.dim + (d << 2);
                if constexpr (metal::is_same_v<S, float>) {
                    *(device float4 *)rs = fma(float4(wgt[s]), acc, *(device float4 *)rs);
                } else {
                    const float4 rv = fma(float4(wgt[s]), acc, float4(*(device bfloat4 *)rs));
                    *(device bfloat4 *)rs = bfloat4(rv);
                }
            }
        }
        return;
    }
    if (d >= args.dim) return;
    float acc = 0.0f;
    bool any = false;
    for (uint s = 0; s < args.n_slots; s++) {
        const int32_t se = owned_only ? (use_tg_slots ? sel_tg[s] : selected[(uint64_t)tok * args.n_slots + s]) : 0;
        if (owned_only && se < 0) continue;
        const float p = (float)part[((uint64_t)tok * args.part_stride + s) * args.dim + d];
        if (args.preweighted) {
            acc = any ? acc + p : p;
            any = true;
        } else {
            const float w = use_tg_slots ? sw[s] : weights[(uint64_t)tok * args.n_slots + s];
            acc += w * p;
        }
    }
    if (args.shared_src == 1u) {
        acc += sh_g * (float)part[((uint64_t)tok * args.part_stride + args.n_slots) * args.dim + d];
    } else if (args.shared_src == 2u) {
        acc += sh_g * shared[(uint64_t)tok * args.dim + d];
    }
    out[(uint64_t)tok * args.dim + d] = acc;
    if (args.n_hc) {
        device S *r = R + (uint64_t)tok * args.dim * args.n_hc;
        for (uint s = 0; s < args.n_hc; s++) r[s * args.dim + d] = (S)((float)r[s * args.dim + d] + wgt[s] * acc);
    }
}

#define CORE_MOE_REDUCE_INSTANCE(NAME, S, PART_T) \
template [[host_name(NAME)]] kernel void kernel_core_moe_reduce_impl<S, PART_T>( \
        constant ds4_core_args_moe_reduce &, device const PART_T *, device const float *, device const float *, \
        device float *, device S *, device const float *, device const float *, device const int32_t *, \
        uint3, ushort, ushort3);
CORE_MOE_REDUCE_INSTANCE("kernel_core_moe_reduce", float, float)
CORE_MOE_REDUCE_INSTANCE("kernel_core_moe_reduce_sbf16", bfloat, float)
CORE_MOE_REDUCE_INSTANCE("kernel_core_moe_reduce_pbf16", float, bfloat)
CORE_MOE_REDUCE_INSTANCE("kernel_core_moe_reduce_pbf16_sbf16", bfloat, bfloat)

struct ds4_core_args_moe_mm {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t n_out;
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t weight_type;
    uint32_t row_bytes;
    uint32_t list_cap;
    uint64_t expert_bytes;
    uint32_t n_expert;
    uint32_t tiles_per_launch;
    uint32_t tail_base;
    uint32_t expert_major;
    uint32_t expert_first;
    uint32_t pad;
    float clamp_scale;
};

static inline uint2 core_moe_mm_block(constant ds4_core_args_moe_mm & args, uint3 tgpig) {
    if (!args.expert_major) return uint2(tgpig.x, tgpig.z);
    const uint n_rb = (args.out_rows + 31u) / 32u;
    return uint2(tgpig.x % n_rb, tgpig.x / n_rb);
}

constant uint core_moe_weight_type [[function_constant(900)]];
constant uint core_moe_tail_base [[function_constant(905)]];

#define CORE_MOE_MM_ROWS 32
#define CORE_MOE_MM_TOKS 8

kernel void kernel_core_moe_build_lists(
        constant ds4_core_args_moe_mm & args,
        device const int32_t *selected,
        device int32_t       *lists,
        device int32_t       *counts,
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    threadgroup atomic_int cnt[CORE_MOE_ROUTER_MAX_EXPERT];
    const uint nth = ntg.x;
    for (uint e = tid; e < args.n_expert; e += nth) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_pairs = args.n_tokens * args.n_slots;
    for (uint p = tid; p < n_pairs; p += nth) {
        const uint e = (uint)selected[p];
        if (e >= args.n_expert) continue;
        const int slot = atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
        if ((uint)slot < args.list_cap) lists[(uint64_t)e * args.list_cap + (uint)slot] = (int32_t)p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < args.n_expert; e += nth) {
        int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
        c = c < (int)args.list_cap ? c : (int)args.list_cap;
        counts[e] = c;
        device int32_t *list = lists + (uint64_t)e * args.list_cap;
        for (int i = 1; i < c; i++) {
            const int32_t v = list[i];
            int j = i - 1;
            while (j >= 0 && list[j] > v) { list[j + 1] = list[j]; j--; }
            list[j + 1] = v;
        }
    }
}

#define CORE_MOE_LIST_BLOCK 256

kernel void kernel_core_moe_list_block_counts(
        constant ds4_core_args_moe_mm & args,
        device const int32_t *selected,
        device int32_t       *block_counts,
        uint   tg  [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int cnt[CORE_MOE_ROUTER_MAX_EXPERT];
    for (uint e = tid; e < args.n_expert; e += CORE_MOE_LIST_BLOCK)
        atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p = tg * CORE_MOE_LIST_BLOCK + tid;
    if (p < args.n_tokens * args.n_slots) {
        const uint e = (uint)selected[p];
        if (e < args.n_expert) atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < args.n_expert; e += CORE_MOE_LIST_BLOCK)
        block_counts[(uint64_t)tg * args.n_expert + e] = atomic_load_explicit(&cnt[e], memory_order_relaxed);
}

kernel void kernel_core_moe_list_offsets(
        constant ds4_core_args_moe_mm & args,
        device int32_t *block_counts,
        device int32_t *counts,
        uint e [[thread_position_in_grid]]) {
    if (e >= args.n_expert) return;
    const uint n_blocks = (args.n_tokens * args.n_slots + CORE_MOE_LIST_BLOCK - 1u) / CORE_MOE_LIST_BLOCK;
    int run = 0;
    for (uint b = 0; b < n_blocks; b++) {
        device int32_t *c = block_counts + (uint64_t)b * args.n_expert + e;
        const int n = *c;
        *c = run;
        run += n;
    }
    counts[e] = run < (int)args.list_cap ? run : (int)args.list_cap;
}

kernel void kernel_core_moe_list_scatter(
        constant ds4_core_args_moe_mm & args,
        device const int32_t *selected,
        device const int32_t *block_offsets,
        device int32_t       *lists,
        uint   tg  [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint ex[CORE_MOE_LIST_BLOCK];
    const uint p = tg * CORE_MOE_LIST_BLOCK + tid;
    const uint e = p < args.n_tokens * args.n_slots ? (uint)selected[p] : 0xffffffffu;
    ex[tid] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e >= args.n_expert) return;
    uint rank = 0;
    for (uint j = 0; j < tid; j++) rank += ex[j] == e;
    const uint slot = (uint)block_offsets[(uint64_t)tg * args.n_expert + e] + rank;
    if (slot < args.list_cap) lists[(uint64_t)e * args.list_cap + slot] = (int32_t)p;
}

template <typename D>
static inline void core_moe_mm_stage8(device const char *row, uint b, uint q, uint type, threadgroup D *dst) {
    if (type == 2) {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 18);
        const float d = (float)(*(device const half *)blk);
        device const uchar *qs = blk + 2 + (q & 1u) * 8;
        const bool hi = q >= 2;
        for (uint i = 0; i < 8; i++) {
            const uint nib = hi ? (qs[i] >> 4) : (qs[i] & 0xFu);
            dst[i] = (D)(d * ((float)nib - 8.0f));
        }
        return;
    }
    if (type == 12) {
        const uint sb = b / 8, group = b % 8, l = q * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        const float d = (float)(*(device const half *)blk);
        const float dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
        else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        device const uchar *qs = blk + 16 + (group >> 1) * 32 + l;
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 8; i++) dst[i] = (D)(ds * (float)((qs[i] >> shift) & 0xFu) - dm);
        return;
    }
    if (type == 10) {
        const uint sb = b / 8, group = (b % 8) * 2 + q / 2, l = (q % 2) * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        const float d = (float)(*(device const half *)(blk + 80));
        const float dmin = (float)(*(device const half *)(blk + 82));
        const uint sc = blk[group];
        const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
        device const uchar *qs = blk + 16 + 32u * (group / 8u) + 16u * (group & 1u) + l;
        const uint shift = ((group / 2u) & 3u) * 2u;
        for (uint i = 0; i < 8; i++) dst[i] = (D)(ds * (float)((qs[i] >> shift) & 3u) - dm);
        return;
    }
    if (type == 16) {
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 66);
        const float d = (float)(*(device const half *)blk);
        device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
        const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
        const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
        const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
        constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xxs_grid + ((aux_g >> (8 * q)) & 0xFFu));
        const uint signs = ds4_metal_ksigns_iq2xs[(aux_s >> (7 * q)) & 127u];
        for (uint i = 0; i < 8; i++) dst[i] = (D)(dl * (float)grid[i] * ((signs >> i) & 1u ? -1.0f : 1.0f));
        return;
    }
    if (type == 8) {
        device const char *blk = row + (uint64_t)b * 34;
        const float d = (float)(*(device const half *)blk);
        const packed_char4 q0 = *(device const packed_char4 *)(blk + 2 + q * 8);
        const packed_char4 q1 = *(device const packed_char4 *)(blk + 6 + q * 8);
        dst[0] = (D)(d * (float)q0.x); dst[1] = (D)(d * (float)q0.y); dst[2] = (D)(d * (float)q0.z); dst[3] = (D)(d * (float)q0.w);
        dst[4] = (D)(d * (float)q1.x); dst[5] = (D)(d * (float)q1.y); dst[6] = (D)(d * (float)q1.z); dst[7] = (D)(d * (float)q1.w);
    } else {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 17);
        const float d = ds4_metal_e8m0_to_f32(blk[0]);
        const uint base = (q & 1u) * 8;
        const bool hi = q >= 2;
        for (uint i = 0; i < 8; i++) {
            const uint byte = blk[1 + base + i];
            dst[i] = (D)(d * ds4_metal_mxfp4_values[hi ? (byte >> 4) : (byte & 0xfu)]);
        }
    }
}

template <typename D>
static inline void core_moe_mm_stage16(device const char *row, uint b, uint q0, uint type, threadgroup D *dst) {
    if (type == 12) {
        const uint sb = b / 8, group = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        const float d = (float)(*(device const half *)blk);
        const float dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
        else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        const uint4 v = *(device const uint4 *)(blk + 16 + (group >> 1) * 32 + q0 * 8);
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 16; i++) dst[i] = (D)(ds * (float)((v[i >> 2] >> (8u * (i & 3u) + shift)) & 0xFu) - dm);
        return;
    }
    if (type == 10) {
        const uint sb = b / 8, group = (b % 8) * 2 + q0 / 2;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        const float d = (float)(*(device const half *)(blk + 80));
        const float dmin = (float)(*(device const half *)(blk + 82));
        const uint sc = blk[group];
        const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
        device const uint *qs = (device const uint *)(blk + 16 + 32u * (group / 8u) + 16u * (group & 1u));
        const uint shift = ((group / 2u) & 3u) * 2u;
        for (uint i = 0; i < 16; i++) dst[i] = (D)(ds * (float)((qs[i >> 2] >> (8u * (i & 3u) + shift)) & 3u) - dm);
        return;
    }
    core_moe_mm_stage8(row, b, q0, type, dst);
    core_moe_mm_stage8(row, b, q0 + 1, type, dst + 8);
}

struct core_moe_raw16 { uint4 h; uint4 q; uchar m[17]; };
static inline core_moe_raw16 core_moe_load_raw16(device const char *row, uint b, uint q0, uint type) {
    core_moe_raw16 r;
    if (type == 12) {
        const uint sb = b / 8, group = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        r.h = *(device const uint4 *)blk;
        r.q = *(device const uint4 *)(blk + 16 + (group >> 1) * 32 + q0 * 8);
    } else if (type == 10) {
        const uint sb = b / 8, g = (b % 8) * 2 + q0 / 2;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        r.h.x = *(device const uint *)(blk + 80);
        r.h.y = blk[g];
        device const uint *qs = (device const uint *)(blk + 16 + 32u * (g / 8u) + 16u * (g & 1u));
        r.q.x = qs[0]; r.q.y = qs[1]; r.q.z = qs[2]; r.q.w = qs[3];
    } else if (type == 16) {
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 66);
        device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
        const uint ag = (uint)q2[0] | ((uint)q2[1] << 16);
        const uint auxs = (uint)q2[2] | ((uint)q2[3] << 16);
        r.h.x = ((uint)*(device const ushort *)blk) | (ag << 16);
        r.h.y = (ag >> 16) | (auxs << 16);
        r.h.z = auxs >> 16;
    } else if (type == 14) {
        const uint sb = b / 8, il = (b % 8) * 2 + q0 / 2, n128 = il / 8, il128 = il & 7u, quarter = il128 / 2;
        const uint l0 = (il128 & 1u) * 16u;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 210);
        device const uchar *ql = blk + n128 * 64u + (quarter & 1u) * 32u + l0;
        device const uchar *qh = blk + 128u + n128 * 32u + l0;
        r.q = uint4(0u);
        r.h = uint4(0u);
        for (uint i = 0; i < 16; i++) {
            r.q[i >> 2] |= (uint)ql[i] << (8u * (i & 3u));
            r.h[i >> 2] |= (uint)qh[i] << (8u * (i & 3u));
        }
        r.m[0] = blk[192u + n128 * 8u + quarter * 2u + (il128 & 1u)];
        r.m[1] = blk[208];
        r.m[2] = blk[209];
    } else if (type == 8) {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 34);
        r.h.x = (uint)blk[0] | ((uint)blk[1] << 8);
        for (uint i = 0; i < 16; i++) r.m[i] = blk[2 + q0 * 8u + i];
    } else {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 17);
#pragma unroll
        for (uint i = 0; i < 17; i++) r.m[i] = blk[i];
    }
    return r;
}
static inline void core_moe_dequant_raw16(core_moe_raw16 r, uint b, uint q0, uint type, threadgroup half *dst) {
    if (type == 12) {
        const uint group = b % 8;
        const float d = (float)as_type<half>((ushort)(r.h.x & 0xFFFFu));
        const float dmin = (float)as_type<half>((ushort)(r.h.x >> 16));
        const uint scw[3] = { r.h.y, r.h.z, r.h.w };
#define CORE_MOE_SCB(i) ((scw[(i) >> 2] >> (8u * ((i) & 3u))) & 0xFFu)
        uint sN, mn;
        if (group < 4) { sN = CORE_MOE_SCB(group) & 63u; mn = CORE_MOE_SCB(group + 4) & 63u; }
        else { sN = (CORE_MOE_SCB(group + 4) & 0xFu) | ((CORE_MOE_SCB(group - 4) & 0xC0u) >> 2); mn = (CORE_MOE_SCB(group + 4) >> 4) | ((CORE_MOE_SCB(group) & 0xC0u) >> 2); }
#undef CORE_MOE_SCB
        const float ds = d * (float)sN, dm = dmin * (float)mn;
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 16; i++) dst[i] = (half)(ds * (float)((r.q[i >> 2] >> (8u * (i & 3u) + shift)) & 0xFu) - dm);
        return;
    }
    if (type == 10) {
        const uint g = (b % 8) * 2 + q0 / 2;
        const float d = (float)as_type<half>((ushort)(r.h.x & 0xFFFFu));
        const float dmin = (float)as_type<half>((ushort)(r.h.x >> 16));
        const float ds = d * (float)(r.h.y & 0xFu), dm = dmin * (float)(r.h.y >> 4);
        const uint shift = ((g / 2u) & 3u) * 2u;
        for (uint i = 0; i < 16; i++) {
            const uint byte = (r.q[i >> 2] >> (8u * (i & 3u))) & 0xFFu;
            dst[i] = (half)(ds * (float)((byte >> shift) & 3u) - dm);
        }
        return;
    }
    if (type == 16) {
        const uint ag = (r.h.x >> 16) | (r.h.y << 16);
        const uint auxs = (r.h.y >> 16) | (r.h.z << 16);
        const float d = (float)as_type<half>((ushort)(r.h.x & 0xFFFFu));
        const float dl = d * (0.5f + (float)(auxs >> 28)) * 0.25f;
        for (uint h = 0; h < 2; h++) {
            const uint qq = q0 + h;
            constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xxs_grid + ((ag >> (8u * qq)) & 0xFFu));
            const uint signs = ds4_metal_ksigns_iq2xs[(auxs >> (7u * qq)) & 127u];
            for (uint i = 0; i < 8; i++) dst[h * 8 + i] = (half)(dl * (float)grid[i] * ((signs >> i) & 1u ? -1.0f : 1.0f));
        }
        return;
    }
    if (type == 14) {
        const uint il128 = ((b % 8) * 2 + q0 / 2) & 7u, quarter = il128 / 2;
        const uint lshift = (quarter >> 1) * 4u, hshift = quarter * 2u;
        const float d = (float)as_type<half>((ushort)((uint)r.m[1] | ((uint)r.m[2] << 8))) *
                        (float)((int)as_type<char>(r.m[0]));
        for (uint i = 0; i < 16; i++) {
            const uint lo = (r.q[i >> 2] >> (8u * (i & 3u))) & 0xFFu;
            const uint hi = (r.h[i >> 2] >> (8u * (i & 3u))) & 0xFFu;
            const uint v = ((lo >> lshift) & 0x0Fu) | (((hi >> hshift) & 3u) << 4u);
            dst[i] = (half)(d * (float)((int)v - 32));
        }
        return;
    }
    if (type == 8) {
        const float d = (float)as_type<half>((ushort)(r.h.x & 0xFFFFu));
        for (uint i = 0; i < 16; i++) dst[i] = (half)((float)as_type<char>(r.m[i]) * d);
        return;
    }
    const float d = ds4_metal_e8m0_to_f32(r.m[0]);
    const bool hi = q0 >= 2;
    for (uint i = 0; i < 16; i++) {
        const uint byte = r.m[1 + i];
        dst[i] = (half)(d * ds4_metal_mxfp4_values[hi ? (byte >> 4) : (byte & 0xfu)]);
    }
}

static inline void core_moe_stage_q4k_step(device const char *row, uint ks, uint aq, thread uint4 &hdr,
                                         threadgroup half *dst) {
    const uint j = ks & 3u;
    device const uchar *blk = (device const uchar *)(row + (uint64_t)(ks >> 2) * 144);
    if (j == 0u) hdr = *(device const uint4 *)blk;
    const uint4 q = *(device const uint4 *)(blk + 16 + j * 32 + aq * 16);
    const float d = (float)as_type<half>((ushort)(hdr.x & 0xFFFFu));
    const float dmin = (float)as_type<half>((ushort)(hdr.x >> 16));
    const uint scw[3] = { hdr.y, hdr.z, hdr.w };
#define CORE_MOE_SCB(i) ((scw[(i) >> 2] >> (8u * ((i) & 3u))) & 0xFFu)
    const uint g0 = 2u * j, g1 = g0 + 1u;
    uint s0, m0, s1, m1;
    if (j < 2u) {
        s0 = CORE_MOE_SCB(g0) & 63u; m0 = CORE_MOE_SCB(g0 + 4) & 63u;
        s1 = CORE_MOE_SCB(g1) & 63u; m1 = CORE_MOE_SCB(g1 + 4) & 63u;
    } else {
        s0 = (CORE_MOE_SCB(g0 + 4) & 0xFu) | ((CORE_MOE_SCB(g0 - 4) & 0xC0u) >> 2);
        m0 = (CORE_MOE_SCB(g0 + 4) >> 4) | ((CORE_MOE_SCB(g0) & 0xC0u) >> 2);
        s1 = (CORE_MOE_SCB(g1 + 4) & 0xFu) | ((CORE_MOE_SCB(g1 - 4) & 0xC0u) >> 2);
        m1 = (CORE_MOE_SCB(g1 + 4) >> 4) | ((CORE_MOE_SCB(g1) & 0xC0u) >> 2);
    }
#undef CORE_MOE_SCB
    const float ds0 = d * (float)s0, dm0 = dmin * (float)m0;
    const float ds1 = d * (float)s1, dm1 = dmin * (float)m1;
    threadgroup half4 *lo = (threadgroup half4 *)dst;
    threadgroup half4 *hi = (threadgroup half4 *)(dst + 32);
    for (uint w = 0; w < 4; w++) {
        const uint v = q[w];
        lo[w] = half4((half)(ds0 * (float)(v & 0xFu) - dm0),
                      (half)(ds0 * (float)((v >> 8) & 0xFu) - dm0),
                      (half)(ds0 * (float)((v >> 16) & 0xFu) - dm0),
                      (half)(ds0 * (float)((v >> 24) & 0xFu) - dm0));
        hi[w] = half4((half)(ds1 * (float)((v >> 4) & 0xFu) - dm1),
                      (half)(ds1 * (float)((v >> 12) & 0xFu) - dm1),
                      (half)(ds1 * (float)((v >> 20) & 0xFu) - dm1),
                      (half)(ds1 * (float)((v >> 28) & 0xFu) - dm1));
    }
}

static inline void core_moe_q4k_fetch(device const char *row, uint ks, uint aq, thread uint4 &hdr, thread uint4 &q) {
    device const uchar *blk = (device const uchar *)(row + (uint64_t)(ks >> 2) * 144);
    if ((ks & 3u) == 0u) hdr = *(device const uint4 *)blk;
    q = *(device const uint4 *)(blk + 16 + (ks & 3u) * 32 + aq * 16);
}

static inline void core_moe_q4k_store16(uint ks, uint4 hdr, uint4 q, threadgroup half *dst) {
    const uint j = ks & 3u;
    const float d = (float)as_type<half>((ushort)(hdr.x & 0xFFFFu));
    const float dmin = (float)as_type<half>((ushort)(hdr.x >> 16));
    const uint scw[3] = { hdr.y, hdr.z, hdr.w };
#define CORE_MOE_SCB(i) ((scw[(i) >> 2] >> (8u * ((i) & 3u))) & 0xFFu)
    const uint g0 = 2u * j, g1 = g0 + 1u;
    uint s0, m0, s1, m1;
    if (j < 2u) {
        s0 = CORE_MOE_SCB(g0) & 63u; m0 = CORE_MOE_SCB(g0 + 4) & 63u;
        s1 = CORE_MOE_SCB(g1) & 63u; m1 = CORE_MOE_SCB(g1 + 4) & 63u;
    } else {
        s0 = (CORE_MOE_SCB(g0 + 4) & 0xFu) | ((CORE_MOE_SCB(g0 - 4) & 0xC0u) >> 2);
        m0 = (CORE_MOE_SCB(g0 + 4) >> 4) | ((CORE_MOE_SCB(g0) & 0xC0u) >> 2);
        s1 = (CORE_MOE_SCB(g1 + 4) & 0xFu) | ((CORE_MOE_SCB(g1 - 4) & 0xC0u) >> 2);
        m1 = (CORE_MOE_SCB(g1 + 4) >> 4) | ((CORE_MOE_SCB(g1) & 0xC0u) >> 2);
    }
#undef CORE_MOE_SCB
    const float ds0 = d * (float)s0, dm0 = dmin * (float)m0;
    const float ds1 = d * (float)s1, dm1 = dmin * (float)m1;
    threadgroup uint4 *lo = (threadgroup uint4 *)dst;
    threadgroup uint4 *hi = (threadgroup uint4 *)(dst + 32);
    for (uint p = 0; p < 2; p++) {
        const uint v0 = q[2 * p], v1 = q[2 * p + 1];
#define CORE_MOE_LO(v, b) ((half)(ds0 * (float)(((v) >> (8u * (b))) & 0xFu) - dm0))
#define CORE_MOE_HI(v, b) ((half)(ds1 * (float)(((v) >> (8u * (b) + 4u)) & 0xFu) - dm1))
        lo[p] = uint4(as_type<uint>(half2(CORE_MOE_LO(v0, 0), CORE_MOE_LO(v0, 1))), as_type<uint>(half2(CORE_MOE_LO(v0, 2), CORE_MOE_LO(v0, 3))),
                      as_type<uint>(half2(CORE_MOE_LO(v1, 0), CORE_MOE_LO(v1, 1))), as_type<uint>(half2(CORE_MOE_LO(v1, 2), CORE_MOE_LO(v1, 3))));
        hi[p] = uint4(as_type<uint>(half2(CORE_MOE_HI(v0, 0), CORE_MOE_HI(v0, 1))), as_type<uint>(half2(CORE_MOE_HI(v0, 2), CORE_MOE_HI(v0, 3))),
                      as_type<uint>(half2(CORE_MOE_HI(v1, 0), CORE_MOE_HI(v1, 1))), as_type<uint>(half2(CORE_MOE_HI(v1, 2), CORE_MOE_HI(v1, 3))));
#undef CORE_MOE_LO
#undef CORE_MOE_HI
    }
}

#define CORE_MOE_MM_KS 64

template <uint NT>
kernel void kernel_core_moe_mm_mid(
        constant ds4_core_args_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *x,
        device float         *mid,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TT = CORE_MOE_MM_TOKS * NT;
    const uint2 block = core_moe_mm_block(args, tgpig);
    const uint rb = block.x, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (count == 0u) return;
    uint work_count = count, work_start = 0;
    if (core_moe_tail_base) {
        const uint remainder = count % core_moe_tail_base;
        const uint tail_tt = remainder <= 8u ? 8u : remainder <= 16u ? 16u : remainder <= 32u ? 32u : 64u;
        if (TT < core_moe_tail_base) {
            if (!remainder || tail_tt != TT) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < TT) {
            work_count = count - remainder;
        }
    }
    threadgroup half Ag[CORE_MOE_MM_ROWS * CORE_MOE_MM_KS];
    threadgroup half Au[CORE_MOE_MM_ROWS * CORE_MOE_MM_KS];
    threadgroup half Bs[CORE_MOE_MM_KS * TT];
    threadgroup float Cs[4][2][64];
    device const char *gbase = gate_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const char *ubase = up_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * CORE_MOE_MM_ROWS;
    const uint nk = args.in_dim / CORE_MOE_MM_KS;
    for (uint tile = block.y; tile * TT < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * TT;
        const uint n_tile = min((uint)TT, work_count - tile * TT);
        simdgroup_float8x8 Cg[NT], Cu[NT];
        for (uint nt = 0; nt < NT; nt++) {
            Cg[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        const uint my_tok = tid % TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint my_t = my_pair >= 0 ? (uint)my_pair / args.n_slots : 0;
        for (uint kb = 0; kb < nk; kb++) {
            {
                const uint r = tid / 4, q = tid % 4;
                threadgroup half *dg = Ag + r * CORE_MOE_MM_KS + q * 16;
                threadgroup half *du = Au + r * CORE_MOE_MM_KS + q * 16;
                if (row0 + r < args.out_rows) {
                    device const char *grow = gbase + (uint64_t)(row0 + r) * args.row_bytes;
                    device const char *urow = ubase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * 2 + (q >> 1), quarter0 = (q & 1) * 2;
                    const uint type = core_moe_weight_type ? core_moe_weight_type : args.weight_type;
                    core_moe_mm_stage16(grow, b, quarter0, type, dg);
                    core_moe_mm_stage16(urow, b, quarter0, type, du);
                } else {
                    for (uint i = 0; i < 16; i++) { dg[i] = 0.0h; du[i] = 0.0h; }
                }
            }
            {
                const uint tok = tid % TT, kq = tid / TT;
                constexpr uint K_PER_THREAD = CORE_MOE_MM_KS * TT / 128;
                device const float *xr = x + (uint64_t)my_t * args.in_dim + kb * CORE_MOE_MM_KS + kq * K_PER_THREAD;
                for (uint j = 0; j < K_PER_THREAD; j += 4) {
                    const float4 v = my_pair >= 0 ? *(device const float4 *)(xr + j) : float4(0.0f);
                    Bs[(kq * K_PER_THREAD + j + 0) * TT + tok] = (half)v.x;
                    Bs[(kq * K_PER_THREAD + j + 1) * TT + tok] = (half)v.y;
                    Bs[(kq * K_PER_THREAD + j + 2) * TT + tok] = (half)v.z;
                    Bs[(kq * K_PER_THREAD + j + 3) * TT + tok] = (half)v.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < CORE_MOE_MM_KS / 8; sub++) {
                simdgroup_half8x8 ag, au, b;
                simdgroup_load(ag, Ag + (sgitg * 8) * CORE_MOE_MM_KS + sub * 8, CORE_MOE_MM_KS, 0, false);
                simdgroup_load(au, Au + (sgitg * 8) * CORE_MOE_MM_KS + sub * 8, CORE_MOE_MM_KS, 0, false);
                for (uint nt = 0; nt < NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * TT + nt * 8, TT, 0, false);
                    simdgroup_multiply_accumulate(Cg[nt], ag, b, Cg[nt]);
                    simdgroup_multiply_accumulate(Cu[nt], au, b, Cu[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < NT; nt++) {
            simdgroup_store(Cg[nt], Cs[sgitg][0], 8, 0, false);
            simdgroup_store(Cu[nt], Cs[sgitg][1], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                const float g = Cs[sg][0][el], u = Cs[sg][1][el];
                mid[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = core_moe_silu(g) * u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("kernel_core_moe_mm_mid_nt1")]]
kernel void kernel_core_moe_mm_mid<1>(constant ds4_core_args_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_core_moe_mm_mid_nt2")]]
kernel void kernel_core_moe_mm_mid<2>(constant ds4_core_args_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_core_moe_mm_mid")]]
kernel void kernel_core_moe_mm_mid<4>(constant ds4_core_args_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_core_moe_mm_mid_nt8")]]
kernel void kernel_core_moe_mm_mid<8>(constant ds4_core_args_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template <uint NT>
kernel void kernel_core_moe_mm_down(
        constant ds4_core_args_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *midv,
        device float         *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TT = CORE_MOE_MM_TOKS * NT;
    const uint2 block = core_moe_mm_block(args, tgpig);
    const uint rb = block.x, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (count == 0u) return;
    uint work_count = count, work_start = 0;
    if (core_moe_tail_base) {
        const uint remainder = count % core_moe_tail_base;
        const uint tail_tt = remainder <= 8u ? 8u : remainder <= 16u ? 16u : remainder <= 32u ? 32u : 64u;
        if (TT < core_moe_tail_base) {
            if (!remainder || tail_tt != TT) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < TT) {
            work_count = count - remainder;
        }
    }
    threadgroup half As[CORE_MOE_MM_ROWS * CORE_MOE_MM_KS];
    threadgroup half Bs[CORE_MOE_MM_KS * TT];
    threadgroup float Cs[4][64];
    device const char *dbase = down_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * CORE_MOE_MM_ROWS;
    const uint nk = args.in_dim / CORE_MOE_MM_KS;
    for (uint tile = block.y; tile * TT < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * TT;
        const uint n_tile = min((uint)TT, work_count - tile * TT);
        simdgroup_float8x8 C[NT];
        for (uint nt = 0; nt < NT; nt++) C[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint my_tok = tid % TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint64_t my_row = my_pair >= 0 ?
            ((uint64_t)((uint)my_pair / args.n_slots) * args.n_out + (uint)my_pair % args.n_slots) : 0;
        for (uint kb = 0; kb < nk; kb++) {
            {
                const uint r = tid / 4, q = tid % 4;
                threadgroup half *dd = As + r * CORE_MOE_MM_KS + q * 16;
                if (row0 + r < args.out_rows) {
                    device const char *drow = dbase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * 2 + (q >> 1), quarter0 = (q & 1) * 2;
                    const uint type = core_moe_weight_type ? core_moe_weight_type : args.weight_type;
                    core_moe_mm_stage16(drow, b, quarter0, type, dd);
                } else {
                    for (uint i = 0; i < 16; i++) dd[i] = 0.0h;
                }
            }
            {
                const uint tok = tid % TT, kq = tid / TT;
                constexpr uint K_PER_THREAD = CORE_MOE_MM_KS * TT / 128;
                device const float *mr = midv + my_row * args.in_dim + kb * CORE_MOE_MM_KS + kq * K_PER_THREAD;
                for (uint j = 0; j < K_PER_THREAD; j += 4) {
                    const float4 v = my_pair >= 0 ? *(device const float4 *)(mr + j) : float4(0.0f);
                    Bs[(kq * K_PER_THREAD + j + 0) * TT + tok] = (half)v.x;
                    Bs[(kq * K_PER_THREAD + j + 1) * TT + tok] = (half)v.y;
                    Bs[(kq * K_PER_THREAD + j + 2) * TT + tok] = (half)v.z;
                    Bs[(kq * K_PER_THREAD + j + 3) * TT + tok] = (half)v.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < CORE_MOE_MM_KS / 8; sub++) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, As + (sgitg * 8) * CORE_MOE_MM_KS + sub * 8, CORE_MOE_MM_KS, 0, false);
                for (uint nt = 0; nt < NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * TT + nt * 8, TT, 0, false);
                    simdgroup_multiply_accumulate(C[nt], a, b, C[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < NT; nt++) {
            simdgroup_store(C[nt], Cs[sgitg], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                part[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = Cs[sg][el];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("kernel_core_moe_mm_down_nt1")]]
kernel void kernel_core_moe_mm_down<1>(constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_core_moe_mm_down_nt2")]]
kernel void kernel_core_moe_mm_down<2>(constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_core_moe_mm_down")]]
kernel void kernel_core_moe_mm_down<4>(constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_core_moe_mm_down_nt8")]]
kernel void kernel_core_moe_mm_down<8>(constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

struct ds4_core_args_moe_rows_f16 { uint32_t n4; };
kernel void kernel_core_moe_rows_f32_to_f16(
        constant ds4_core_args_moe_rows_f16 & args,
        device const float4 *src,
        device half4         *dst,
        uint gid [[thread_position_in_grid]]) {
    const uint i0 = gid * 4;
    if (i0 + 4 <= args.n4) {
        const float4 a = src[i0], b = src[i0 + 1], c = src[i0 + 2], d = src[i0 + 3];
        dst[i0] = half4(a); dst[i0 + 1] = half4(b); dst[i0 + 2] = half4(c); dst[i0 + 3] = half4(d);
    } else {
        for (uint i = i0; i < args.n4; i++) dst[i] = half4(src[i]);
    }
}

kernel void kernel_core_moe_gather_sorted_bf16(
        constant ds4_core_args_moe_mm & args,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *x,
        device bfloat        *xs,
        device uint32_t      *offs,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint e = args.expert_first + tgpig.y, tile = tgpig.x;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    const uint t0 = tile * 64u;
    if (t0 >= count) return;
    threadgroup uint red[8];
    threadgroup uint tok_ids[64];
    uint p = 0u;
    for (uint i = args.expert_first + tid; i < e; i += 256u) p += (uint)counts[i];
    p = simd_sum(p);
    if (lane == 0u) red[sg] = p;
    const uint n_tile = min(64u, count - t0);
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    if (tid < n_tile) tok_ids[tid] = (uint)list[t0 + tid] / args.n_slots;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    for (uint s = 0u; s < 8u; s++) base += red[s];
    if (tile == 0u && tid == 0u) offs[e] = base;
    const uint n8 = args.in_dim / 8u;
    for (uint idx = tid; idx < n_tile * n8; idx += 256u) {
        const uint r = idx / n8, c = idx % n8, i = t0 + r;
        device const float4 *sp = (device const float4 *)(x + (uint64_t)tok_ids[r] * args.in_dim + c * 8u);
        const bfloat4 lo = bfloat4(sp[0]), hi = bfloat4(sp[1]);
        ((device uint4 *)(xs + (uint64_t)(base + i) * args.in_dim))[c] =
            uint4(as_type<uint>(lo.xy), as_type<uint>(lo.zw), as_type<uint>(hi.xy), as_type<uint>(hi.zw));
    }
}

static inline void core_moe_mxfp4_fetch(device const char *row, uint ks, thread uchar (&m)[34]) {
    device const uchar *blk = (device const uchar *)(row + (uint64_t)ks * 34);
#pragma unroll
    for (uint i = 0; i < 34; i++) m[i] = blk[i];
}

template <typename DT>
static inline void core_moe_mxfp4_store16(thread const uchar (&m)[34], uint aq, threadgroup DT *dst) {
#pragma unroll
    for (uint h = 0; h < 2; h++) {
        const float d = ds4_metal_e8m0_to_f32(m[h * 17]);
        threadgroup uint4 *o = (threadgroup uint4 *)(dst + h * 32);
#pragma unroll
        for (uint p = 0; p < 2; p++) {
            DT v[8];
#pragma unroll
            for (uint i = 0; i < 8; i++) {
                const uint byte = m[h * 17 + 1 + p * 8 + i];
                v[i] = (DT)(d * ds4_metal_mxfp4_values[aq ? (byte >> 4) : (byte & 0xfu)]);
            }
            o[p] = uint4(as_type<uint>(vec<DT, 2>(v[0], v[1])), as_type<uint>(vec<DT, 2>(v[2], v[3])),
                         as_type<uint>(vec<DT, 2>(v[4], v[5])), as_type<uint>(vec<DT, 2>(v[6], v[7])));
        }
    }
}

static inline void core_moe_iq2_fetch(device const char *row, uint ks, thread ushort &d_bits, thread uint4 &q) {
    const uint j = ks & 3u;
    device const uchar *blk = (device const uchar *)(row + (uint64_t)(ks >> 2) * 66);
    if (j == 0u) d_bits = *(device const ushort *)blk;
    device const ushort *q2 = (device const ushort *)(blk + 2 + j * 16u);
    q = uint4((uint)q2[0] | ((uint)q2[1] << 16),
              (uint)q2[2] | ((uint)q2[3] << 16),
              (uint)q2[4] | ((uint)q2[5] << 16),
              (uint)q2[6] | ((uint)q2[7] << 16));
}

template <typename DT>
static inline void core_moe_iq2_store16(ushort d_bits, uint4 q, uint aq, threadgroup DT *dst) {
    const float d = (float)as_type<half>(d_bits);
    const uint q0 = aq * 2u;
#pragma unroll
    for (uint h = 0; h < 2; h++) {
        const uint ag = h == 0 ? q.x : q.z;
        const uint auxs = h == 0 ? q.y : q.w;
        const float dl = d * (0.5f + (float)(auxs >> 28)) * 0.25f;
        threadgroup uint4 *o = (threadgroup uint4 *)(dst + h * 32);
#pragma unroll
        for (uint p = 0; p < 2; p++) {
            const uint qq = q0 + p;
            const ulong g = ds4_metal_iq2xxs_grid[(ag >> (8u * qq)) & 0xFFu];
            const uint signs = ds4_metal_ksigns_iq2xs[(auxs >> (7u * qq)) & 127u];
            DT v[8];
#pragma unroll
            for (uint i = 0; i < 8; i++) {
                v[i] = (DT)(dl * (float)((g >> (8u * i)) & 0xFFu) * ((signs >> i) & 1u ? -1.0f : 1.0f));
            }
            o[p] = uint4(as_type<uint>(vec<DT, 2>(v[0], v[1])), as_type<uint>(vec<DT, 2>(v[2], v[3])),
                         as_type<uint>(vec<DT, 2>(v[4], v[5])), as_type<uint>(vec<DT, 2>(v[6], v[7])));
        }
    }
}

static inline void core_moe_iq2_store16_f32_half(ushort d_bits, uint4 q, uint aq, uint half_k, threadgroup float *dst) {
    const float d = (float)as_type<half>(d_bits);
    const uint ag = half_k == 0u ? q.x : q.z;
    const uint auxs = half_k == 0u ? q.y : q.w;
    const float dl = d * (0.5f + (float)(auxs >> 28)) * 0.25f;
    const uint q0 = aq * 2u;
    threadgroup float4 *o = (threadgroup float4 *)dst;
#pragma unroll
    for (uint p = 0; p < 2u; p++) {
        const uint qq = q0 + p;
        const ulong g = ds4_metal_iq2xxs_grid[(ag >> (8u * qq)) & 0xFFu];
        const uint signs = ds4_metal_ksigns_iq2xs[(auxs >> (7u * qq)) & 127u];
        float4 v0, v1;
#pragma unroll
        for (uint i = 0; i < 4u; i++) {
            v0[i] = dl * (float)((g >> (8u * i)) & 0xFFu) * ((signs >> i) & 1u ? -1.0f : 1.0f);
            v1[i] = dl * (float)((g >> (8u * (i + 4u))) & 0xFFu) * ((signs >> (i + 4u)) & 1u ? -1.0f : 1.0f);
        }
        o[2u * p] = float4(bfloat4(v0));
        o[2u * p + 1u] = float4(bfloat4(v1));
    }
}

static inline void core_moe_q2k_fetch(device const char *row, uint ks, uint aq,
                                      thread uint4 &sc, thread uint &dm_bits, thread uint4 &q) {
    const uint j = ks & 3u;
    device const uchar *blk = (device const uchar *)(row + (uint64_t)(ks >> 2) * 84);
    if (j == 0u) {
        device const uint *sp = (device const uint *)blk;
        sc = uint4(sp[0], sp[1], sp[2], sp[3]);
        dm_bits = *(device const uint *)(blk + 80);
    }
    if ((j & 1u) == 0u) {
        device const uint *qp = (device const uint *)(blk + 16u + 32u * (j >> 1) + 16u * aq);
        q = uint4(qp[0], qp[1], qp[2], qp[3]);
    }
}

template <typename DT>
static inline void core_moe_q2k_store16(uint ks, uint aq, uint4 sc, uint dm_bits, uint4 q, threadgroup DT *dst) {
    const uint j = ks & 3u;
    const float d = (float)as_type<half>((ushort)(dm_bits & 0xFFFFu));
    const float dmin = (float)as_type<half>((ushort)(dm_bits >> 16));
    const uint scw = sc[j];
    const uint s0 = (scw >> (8u * aq)) & 0xFFu;
    const uint s1 = (scw >> (8u * (2u + aq))) & 0xFFu;
    const float ds0 = d * (float)(s0 & 0xFu), dm0 = dmin * (float)(s0 >> 4);
    const float ds1 = d * (float)(s1 & 0xFu), dm1 = dmin * (float)(s1 >> 4);
    const uint sh0 = (j & 1u) * 4u, sh1 = sh0 + 2u;
    threadgroup uint4 *lo = (threadgroup uint4 *)dst;
    threadgroup uint4 *hi = (threadgroup uint4 *)(dst + 32);
#pragma unroll
    for (uint p = 0; p < 2; p++) {
        const uint v0 = q[2 * p], v1 = q[2 * p + 1];
#define CORE_MOE_Q2_LO(v, b) ((DT)(ds0 * (float)(((v) >> (8u * (b) + sh0)) & 3u) - dm0))
#define CORE_MOE_Q2_HI(v, b) ((DT)(ds1 * (float)(((v) >> (8u * (b) + sh1)) & 3u) - dm1))
        lo[p] = uint4(as_type<uint>(vec<DT, 2>(CORE_MOE_Q2_LO(v0, 0), CORE_MOE_Q2_LO(v0, 1))),
                      as_type<uint>(vec<DT, 2>(CORE_MOE_Q2_LO(v0, 2), CORE_MOE_Q2_LO(v0, 3))),
                      as_type<uint>(vec<DT, 2>(CORE_MOE_Q2_LO(v1, 0), CORE_MOE_Q2_LO(v1, 1))),
                      as_type<uint>(vec<DT, 2>(CORE_MOE_Q2_LO(v1, 2), CORE_MOE_Q2_LO(v1, 3))));
        hi[p] = uint4(as_type<uint>(vec<DT, 2>(CORE_MOE_Q2_HI(v0, 0), CORE_MOE_Q2_HI(v0, 1))),
                      as_type<uint>(vec<DT, 2>(CORE_MOE_Q2_HI(v0, 2), CORE_MOE_Q2_HI(v0, 3))),
                      as_type<uint>(vec<DT, 2>(CORE_MOE_Q2_HI(v1, 0), CORE_MOE_Q2_HI(v1, 1))),
                      as_type<uint>(vec<DT, 2>(CORE_MOE_Q2_HI(v1, 2), CORE_MOE_Q2_HI(v1, 3))));
#undef CORE_MOE_Q2_LO
#undef CORE_MOE_Q2_HI
    }
}

static inline void core_moe_q2k_store16_f32_half(uint ks, uint aq, uint4 sc, uint dm_bits, uint4 q, uint half_k, threadgroup float *dst) {
    const uint j = ks & 3u;
    const float d = (float)as_type<half>((ushort)(dm_bits & 0xFFFFu));
    const float dmin = (float)as_type<half>((ushort)(dm_bits >> 16));
    const uint scw = sc[j];
    const uint s = (scw >> (8u * (half_k * 2u + aq))) & 0xFFu;
    const float ds = d * (float)(s & 0xFu), dm = dmin * (float)(s >> 4);
    const uint sh = (j & 1u) * 4u + half_k * 2u;
    threadgroup float4 *o = (threadgroup float4 *)dst;
#pragma unroll
    for (uint p = 0; p < 2u; p++) {
        const uint v0 = q[2u * p], v1 = q[2u * p + 1u];
        o[2u * p] = float4(bfloat4(float4(
            ds * (float)((v0 >> (0u + sh)) & 3u) - dm,
            ds * (float)((v0 >> (8u + sh)) & 3u) - dm,
            ds * (float)((v0 >> (16u + sh)) & 3u) - dm,
            ds * (float)((v0 >> (24u + sh)) & 3u) - dm)));
        o[2u * p + 1u] = float4(bfloat4(float4(
            ds * (float)((v1 >> (0u + sh)) & 3u) - dm,
            ds * (float)((v1 >> (8u + sh)) & 3u) - dm,
            ds * (float)((v1 >> (16u + sh)) & 3u) - dm,
            ds * (float)((v1 >> (24u + sh)) & 3u) - dm)));
    }
}

#ifdef DS4_METAL_HAS_TENSOR
template <typename XT>
inline void core_moe_nax_stage8(threadgroup XT *dst, device const XT *src) {
    if (src) {
        if constexpr (is_same<XT, half>::value) {
            *(threadgroup uint4 *)dst = *(device const uint4 *)src;
        } else {
            *(threadgroup float4 *)dst = *(device const float4 *)src;
            *(threadgroup float4 *)(dst + 4) = *(device const float4 *)(src + 4);
        }
    } else {
        if constexpr (is_same<XT, half>::value) {
            *(threadgroup uint4 *)dst = uint4(0u);
        } else {
            *(threadgroup float4 *)dst = float4(0.0f);
            *(threadgroup float4 *)(dst + 4) = float4(0.0f);
        }
    }
}

template <bool COMP, typename XT> struct core_moe_nax_btype { using type = XT; };
template <typename XT> struct core_moe_nax_btype<true, XT> { using type = half; };

template <int NR1, typename XT, bool COMP>
kernel void kernel_core_moe_mm_mid_nax_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const XT      *x,
        device float         *mid,
        device half          *midh,
        device half          *midr,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NK = 32;
    constexpr int NB = NR1 * 4 / 128;
    using BT = typename core_moe_nax_btype<COMP, XT>::type;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + NR0 - 1u) / NR0; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (count == 0u) return;
    uint work_count = count, work_start = 0;
    if (core_moe_tail_base) {
        const uint remainder = count % core_moe_tail_base;
        const uint tail_tt = remainder <= 32u ? 32u : 64u;
        if ((uint)NR1 < core_moe_tail_base) {
            if (!remainder || tail_tt != (uint)NR1) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < (uint)NR1) {
            work_count = count - remainder;
        }
    }
    threadgroup half *Ag = (threadgroup half *)shmem;
    threadgroup half *Au = (threadgroup half *)(shmem + 4096);
    threadgroup BT *Bs = (threadgroup BT *)(shmem + 8192);
    threadgroup half *Br = (threadgroup half *)(shmem + 8192 + NR1 * 64);
    threadgroup float *Cs = (threadgroup float *)shmem;
    device const char *gbase = gate_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const char *ubase = up_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * NR0;
    const uint nk = args.in_dim / NK;
    const uint type = core_moe_weight_type ? core_moe_weight_type : args.weight_type;
    auto tA_g = tensor(Ag, dextents<int32_t, 2>(NK, NR0));
    auto tA_u = tensor(Au, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor(Bs, dextents<int32_t, 2>(NK, NR1));
    auto tBr = tensor(Br, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    const uint ar = tid / 2, aq = tid % 2;
    for (uint tile = tile0; tile * NR1 < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * NR1;
        const uint n_tile = min((uint)NR1, work_count - tile * NR1);
        auto cG = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA_g), float>();
        auto cU = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA_u), float>();
#pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) { if (cG.is_valid_element(i)) cG[i] = 0.0f; }
#pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) { if (cU.is_valid_element(i)) cU[i] = 0.0f; }
        device const XT *xr[NB];
        threadgroup BT *bdst[NB];
        threadgroup half *rdst[NB];
#pragma unroll
        for (int b = 0; b < NB; b++) {
            const uint item = (uint)tid + (uint)b * 128u, tok = item / 4u, kq = item % 4u;
            const int pair = tok < n_tile ? list[t0 + tok] : -1;
            xr[b] = pair >= 0 ? x + (uint64_t)((uint)pair / args.n_slots) * args.in_dim + kq * 8u : (device const XT *)0;
            bdst[b] = Bs + tok * NK + kq * 8u;
            if constexpr (COMP) rdst[b] = Br + tok * NK + kq * 8u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool a_row = row0 + ar < args.out_rows;
        device const char *grow = gbase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
        device const char *urow = ubase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
        core_moe_raw16 rg = core_moe_load_raw16(grow, 0, aq * 2, type), ru = core_moe_load_raw16(urow, 0, aq * 2, type);
        for (uint kb = 0; kb < nk; kb++) {
            {
                threadgroup half *dg = Ag + ar * NK + aq * 16;
                threadgroup half *du = Au + ar * NK + aq * 16;
                if (a_row) {
                    core_moe_dequant_raw16(rg, kb, aq * 2, type, dg);
                    core_moe_dequant_raw16(ru, kb, aq * 2, type, du);
                } else {
                    for (uint i = 0; i < 16; i++) { dg[i] = 0.0h; du[i] = 0.0h; }
                }
                if (kb + 1 < nk) { rg = core_moe_load_raw16(grow, kb + 1, aq * 2, type); ru = core_moe_load_raw16(urow, kb + 1, aq * 2, type); }
            }
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if constexpr (COMP) {
                    if (xr[b]) {
                        const float4 v0 = *(device const float4 *)(xr[b] + kb * NK);
                        const float4 v1 = *(device const float4 *)(xr[b] + kb * NK + 4);
                        const half4 h0 = half4(v0), h1 = half4(v1);
                        *(threadgroup uint2 *)bdst[b] = as_type<uint2>(h0);
                        *(threadgroup uint2 *)(bdst[b] + 4) = as_type<uint2>(h1);
                        *(threadgroup uint2 *)rdst[b] = as_type<uint2>(half4(v0 - float4(h0)));
                        *(threadgroup uint2 *)(rdst[b] + 4) = as_type<uint2>(half4(v1 - float4(h1)));
                    } else {
                        *(threadgroup uint2 *)bdst[b] = uint2(0u);
                        *(threadgroup uint2 *)(bdst[b] + 4) = uint2(0u);
                        *(threadgroup uint2 *)rdst[b] = uint2(0u);
                        *(threadgroup uint2 *)(rdst[b] + 4) = uint2(0u);
                    }
                } else {
                    core_moe_nax_stage8(bdst[b], xr[b] ? xr[b] + kb * NK : (device const XT *)0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto mB = tB.slice(0, 0);
                auto mAg = tA_g.slice(0, 0);
                auto mAu = tA_u.slice(0, 0);
                mm.run(mB, mAg, cG);
                mm.run(mB, mAu, cU);
                if constexpr (COMP) {
                    auto mBr = tBr.slice(0, 0);
                    mm.run(mBr, mAg, cG);
                    mm.run(mBr, mAu, cU);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float swiglu_limit = as_type<float>(args.pad);
        if (swiglu_limit > 1.0e-6f) {
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    cG[i] = core_moe_silu(min(cG[i], swiglu_limit)) * clamp(cU[i], -swiglu_limit, swiglu_limit);
                }
            }
        } else {
#pragma unroll
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) { if (cG.is_valid_element(i)) cG[i] = core_moe_silu(cG[i]) * cU[i]; }
        }
        {
            auto tC = tensor(Cs, dextents<int32_t, 2>(NR0, NR1));
            auto mC = tC.slice(0, 0);
            cG.store(mC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device float *out = mid + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            device half *outh = nullptr, *outr = nullptr;
            for (uint i = tiisg; i < NR0 && row0 + i < args.out_rows; i += 32) {
                const float v = Cs[j * NR0 + i];
                out[i] = v;
                if constexpr (is_same<XT, half>::value || COMP) {
                    outh = midh + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
                    if constexpr (COMP) outr = midr + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
                }
                if (outh) {
                    const half h = (half)v;
                    outh[i] = h;
                    if constexpr (COMP) outr[i] = (half)(v - (float)h);
                }
            }
        }
    }
}

template <int NR1, typename XT, bool COMP>
kernel void kernel_core_moe_mm_down_nax_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const XT      *midv,
        device float         *part,
        device const half    *midr,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NK = 32;
    constexpr int NB = NR1 * 4 / 128;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + NR0 - 1u) / NR0; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (count == 0u) return;
    uint work_count = count, work_start = 0;
    if (core_moe_tail_base) {
        const uint remainder = count % core_moe_tail_base;
        const uint tail_tt = remainder <= 32u ? 32u : 64u;
        if ((uint)NR1 < core_moe_tail_base) {
            if (!remainder || tail_tt != (uint)NR1) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < (uint)NR1) {
            work_count = count - remainder;
        }
    }
    threadgroup half *As = (threadgroup half *)shmem;
    threadgroup XT *Bs = (threadgroup XT *)(shmem + 4096);
    threadgroup half *Br = (threadgroup half *)(shmem + 4096 + NR1 * 64);
    threadgroup float *Cs = (threadgroup float *)shmem;
    device const char *dbase = down_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * NR0;
    const uint nk = args.in_dim / NK;
    const uint type = core_moe_weight_type ? core_moe_weight_type : args.weight_type;
    auto tA = tensor(As, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor(Bs, dextents<int32_t, 2>(NK, NR1));
    auto tBr = tensor(Br, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    const uint ar = tid / 2, aq = tid % 2;
    for (uint tile = tile0; tile * NR1 < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * NR1;
        const uint n_tile = min((uint)NR1, work_count - tile * NR1);
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
#pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
        device const XT *mr[NB];
        device const half *rr[NB];
        threadgroup XT *bdst[NB];
        threadgroup half *rdst[NB];
#pragma unroll
        for (int b = 0; b < NB; b++) {
            const uint item = (uint)tid + (uint)b * 128u, tok = item / 4u, kq = item % 4u;
            const int pair = tok < n_tile ? list[t0 + tok] : -1;
            mr[b] = pair >= 0 ? midv + ((uint64_t)((uint)pair / args.n_slots) * args.n_out + (uint)pair % args.n_slots) * args.in_dim + kq * 8u
                              : (device const XT *)0;
            rr[b] = pair >= 0 ? midr + ((uint64_t)((uint)pair / args.n_slots) * args.n_out + (uint)pair % args.n_slots) * args.in_dim + kq * 8u
                              : (device const half *)0;
            bdst[b] = Bs + tok * NK + kq * 8u;
            if constexpr (COMP) rdst[b] = Br + tok * NK + kq * 8u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool a_row = row0 + ar < args.out_rows;
        device const char *drow = dbase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
        core_moe_raw16 rd = core_moe_load_raw16(drow, 0, aq * 2, type);
        for (uint kb = 0; kb < nk; kb++) {
            {
                threadgroup half *dd = As + ar * NK + aq * 16;
                if (a_row) core_moe_dequant_raw16(rd, kb, aq * 2, type, dd);
                else for (uint i = 0; i < 16; i++) dd[i] = 0.0h;
                if (kb + 1 < nk) rd = core_moe_load_raw16(drow, kb + 1, aq * 2, type);
            }
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if constexpr (COMP) {
                    *(threadgroup uint4 *)bdst[b] = mr[b] ? *(device const uint4 *)(mr[b] + kb * NK) : uint4(0u);
                    *(threadgroup uint4 *)rdst[b] = rr[b] ? *(device const uint4 *)(rr[b] + kb * NK) : uint4(0u);
                } else {
                    core_moe_nax_stage8(bdst[b], mr[b] ? mr[b] + kb * NK : (device const XT *)0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto mB = tB.slice(0, 0);
                auto mA = tA.slice(0, 0);
                mm.run(mB, mA, cT);
                if constexpr (COMP) {
                    auto mBr = tBr.slice(0, 0);
                    mm.run(mBr, mA, cT);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            auto tC = tensor(Cs, dextents<int32_t, 2>(NR0, NR1));
            auto mC = tC.slice(0, 0);
            cT.store(mC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device float *out = part + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            for (uint i = tiisg; i < NR0 && row0 + i < args.out_rows; i += 32) out[i] = Cs[j * NR0 + i];
        }
    }
}

kernel void kernel_core_moe_gather_sorted(
        constant ds4_core_args_moe_mm & args,
        device const int32_t *lists,
        device const int32_t *counts,
        device const half    *xh,
        device half          *xs,
        device uint32_t      *offs,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint e = tgpig.y, tile = tgpig.x;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    const uint t0 = tile * 64u;
    if (t0 >= count) return;
    threadgroup uint red[8];
    threadgroup uint tok_ids[64];
    uint p = 0u;
    for (uint i = tid; i < e; i += 256u) p += ((uint)counts[i] + 63u) & ~63u;
    p = simd_sum(p);
    if (lane == 0u) red[sg] = p;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    if (tid < 64u) tok_ids[tid] = (t0 + tid < count) ? ((uint)list[t0 + tid] / args.n_slots) : 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    for (uint s = 0u; s < 8u; s++) base += red[s];
    if (tile == 0u && tid == 0u) offs[e] = base;
    const uint n8 = args.in_dim / 8u;
    for (uint idx = tid; idx < 64u * n8; idx += 256u) {
        const uint r = idx / n8, c = idx % n8, i = t0 + r;
        const uint tr = tok_ids[r];
        uint4 v = uint4(0u);
        if (tr != 0xffffffffu) v = ((device const uint4 *)(xh + (uint64_t)tr * args.in_dim))[c];
        ((device uint4 *)(xs + (uint64_t)(base + i) * args.in_dim))[c] = v;
    }
}

template <bool Q4KV>
kernel void kernel_core_moe_mm_mid_naxsg_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device half          *xs,
        device float         *mid,
        device half          *midh,
        device const uint32_t *offs,
        device half          *mids,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 32, BK = 64, SK = 32, NSG = 2;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + BN - 1u) / BN; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (count == 0u) return;
    threadgroup half *Wg = (threadgroup half *)shmem;
    threadgroup half *Wu = (threadgroup half *)(shmem + BN * BK * 2);
    threadgroup float *Cs = (threadgroup float *)shmem;
    device const char *gbase = gate_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const char *ubase = up_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * BN;
    const uint nks = args.in_dim / BK;
    const uint type = core_moe_weight_type ? core_moe_weight_type : args.weight_type;
    const uint ar = tid / 2, aq = tid % 2;
    const uint tm = (uint)sgitg * 32u, tn = 0u;
    auto tWg = tensor(Wg, dextents<int32_t, 2>(BK, BN));
    auto tWu = tensor(Wu, dextents<int32_t, 2>(BK, BN));
    auto tC = tensor(Cs, dextents<int32_t, 2>(BN, BM));
    matmul2d<matmul2d_descriptor(32, 32, SK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> mm;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *grow = gbase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
    device const char *urow = ubase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
    const uint xoff = offs[e];
    uint4 hdr_g = uint4(0u), hdr_u = uint4(0u);
    for (uint tile = tile0; tile * BM < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * BM;
        const uint n_tile = min((uint)BM, count - t0);
        const bool sg_on = tm < n_tile;
        auto tX = tensor(xs + (uint64_t)(xoff + t0 + tm) * args.in_dim, dextents<int32_t, 2>((int32_t)args.in_dim, 32));
        auto cG = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>();
        auto cU = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tWu), float>();
#pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) { if (cG.is_valid_element(i)) cG[i] = 0.0f; }
#pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) { if (cU.is_valid_element(i)) cU[i] = 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < nks; ks++) {
            threadgroup half *dg = Wg + ar * BK + aq * 16;
            threadgroup half *du = Wu + ar * BK + aq * 16;
            if (Q4KV && type == 12u && a_row) {
                core_moe_stage_q4k_step(grow, ks, aq, hdr_g, dg);
                core_moe_stage_q4k_step(urow, ks, aq, hdr_u, du);
            } else {
                for (uint h = 0; h < 2; h++) {
                    const uint b = ks * 2u + h;
                    if (a_row) {
                        core_moe_dequant_raw16(core_moe_load_raw16(grow, b, aq * 2, type), b, aq * 2, type, dg + h * 32);
                        core_moe_dequant_raw16(core_moe_load_raw16(urow, b, aq * 2, type), b, aq * 2, type, du + h * 32);
                    } else {
                        for (uint i = 0; i < 16; i++) { dg[h * 32 + i] = 0.0h; du[h * 32 + i] = 0.0h; }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_on) {
                for (uint kk = 0; kk < (uint)BK; kk += SK) {
                    auto mX = tX.slice(ks * BK + kk, 0);
                    auto mG = tWg.slice(kk, tn);
                    auto mU = tWu.slice(kk, tn);
                    mm.run(mX, mG, cG);
                    mm.run(mX, mU, cU);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float swiglu_limit = as_type<float>(args.pad);
        if (swiglu_limit > 1.0e-6f) {
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    cG[i] = core_moe_silu(min(cG[i], swiglu_limit)) * clamp(cU[i], -swiglu_limit, swiglu_limit);
                }
            }
        } else {
#pragma unroll
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) { if (cG.is_valid_element(i)) cG[i] = core_moe_silu(cG[i]) * cU[i]; }
        }
        if (sg_on) {
            auto mC = tC.slice(tn, tm);
            cG.store(mC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += NSG) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device float *out = mid + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            device half *outh = midh + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            device half *outs = mids + (uint64_t)(xoff + t0 + j) * args.out_rows + row0;
            for (uint i = tiisg; i < (uint)BN && row0 + i < args.out_rows; i += 32) {
                const float v = Cs[j * BN + i];
                out[i] = v;
                outh[i] = (half)v;
                outs[i] = (half)v;
            }
        }
    }
}

template <bool Q4KV>
kernel void kernel_core_moe_mm_down_naxsg_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device half          *mids,
        device float         *part,
        device const uint32_t *offs,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64, SK = 32;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + BN - 1u) / BN; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (count == 0u) return;
    threadgroup half *Wd = (threadgroup half *)shmem;
    threadgroup float *Cs = (threadgroup float *)shmem;
    device const char *dbase = down_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * BN;
    const uint nks = args.in_dim / BK;
    const uint type = core_moe_weight_type ? core_moe_weight_type : args.weight_type;
    const uint ar = tid / 2, aq = tid % 2;
    const uint tm = (uint)(sgitg >> 1) * 32u, tn = (uint)(sgitg & 1) * 32u;
    auto tW = tensor(Wd, dextents<int32_t, 2>(BK, BN));
    auto tC = tensor(Cs, dextents<int32_t, 2>(BN, BM));
    matmul2d<matmul2d_descriptor(32, 32, SK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> mm;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *drow = dbase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
    const uint xoff = offs[e];
    uint4 hdr_d = uint4(0u);
    for (uint tile = tile0; tile * BM < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * BM;
        const uint n_tile = min((uint)BM, count - t0);
        const bool sg_on = tm < n_tile;
        auto tX = tensor(mids + (uint64_t)(xoff + t0 + tm) * args.in_dim, dextents<int32_t, 2>((int32_t)args.in_dim, 32));
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < nks; ks++) {
            threadgroup half *dd = Wd + ar * BK + aq * 16;
            if (Q4KV && type == 12u && a_row) {
                core_moe_stage_q4k_step(drow, ks, aq, hdr_d, dd);
            } else {
                for (uint h = 0; h < 2; h++) {
                    const uint b = ks * 2u + h;
                    if (a_row) core_moe_dequant_raw16(core_moe_load_raw16(drow, b, aq * 2, type), b, aq * 2, type, dd + h * 32);
                    else for (uint i = 0; i < 16; i++) dd[h * 32 + i] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_on) {
                static_assert(BK == 2 * SK, "two K steps a stage");
                auto a0 = mm.template get_left_input_cooperative_tensor<half, half, float>();
                auto b0 = mm.template get_right_input_cooperative_tensor<half, half, float>();
                auto a1 = mm.template get_left_input_cooperative_tensor<half, half, float>();
                auto b1 = mm.template get_right_input_cooperative_tensor<half, half, float>();
                a0.load(tX.slice(ks * BK, 0));
                b0.load(tW.slice(0, tn));
                a1.load(tX.slice(ks * BK + SK, 0));
                b1.load(tW.slice(SK, tn));
                mm.run(a0, b0, cT);
                mm.run(a1, b1, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg_on) {
            auto mC = tC.slice(tn, tm);
            cT.store(mC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device float *out = part + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            for (uint i = tiisg; i < (uint)BN && row0 + i < args.out_rows; i += 32) out[i] = Cs[j * BN + i];
        }
    }
}

template <uint WT, typename DT = half, bool LAUNCH_WINDOW = false>
kernel void kernel_core_moe_mm_down_naxsg_db_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device DT            *mids,
        device float         *part,
        device const uint32_t *offs,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64, SK = 32, BKP = BK + 8, TILE = BN * BKP;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + BN - 1u) / BN; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = LAUNCH_WINDOW ? args.expert_first + tgpig.y : tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (tile0 * BM >= count) return;
    threadgroup DT *Wd = (threadgroup DT *)shmem;
    device const char *dbase = down_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * BN;
    const uint nks = args.in_dim / BK;
    const uint ar = (uint)tid / 2u, aq = (uint)tid & 1u;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *drow = dbase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
    const uint doff = ar * BKP + aq * 16u;
    const uint tm = ((uint)sgitg >> 1) * 32u, tn = ((uint)sgitg & 1u) * 32u;
    const uint lq = (uint)tiisg >> 2;
    const uint lr = (lq & 4u) | (((uint)tiisg >> 1) & 3u);
    const uint lc = ((lq & 2u) | ((uint)tiisg & 1u)) * 4u;
    const uint woff = (tn + lr) * BKP + lc;
    auto tW = tensor(Wd, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BKP}));
    matmul2d<matmul2d_descriptor(32, 32, SK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> mm;
    const uint xoff = offs[e];
    for (uint tile = tile0; tile * BM < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * BM;
        const uint n_tile = min((uint)BM, count - t0);
        const bool sg_on = tm < n_tile;
        auto tX = tensor(mids + (uint64_t)(xoff + t0) * args.in_dim, dextents<int32_t, 2>((int32_t)args.in_dim, 32));
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
        device const DT *xl[4];
        {
            const uint last = n_tile > tm ? n_tile - 1u - tm : 0u;
            for (uint r = 0; r < 4; r++) xl[r] = mids + (uint64_t)(xoff + t0 + tm + min(lr + r * 8u, last)) * args.in_dim + lc;
        }
        uint4 hdr = uint4(0u), q = uint4(0u);
        uint dm_bits = 0u;
        ushort d_bits = 0u;
        uchar mx[34];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (a_row) {
            if constexpr (WT == 12u && is_same<DT, half>::value) { core_moe_q4k_fetch(drow, 0u, aq, hdr, q); core_moe_q4k_store16(0u, hdr, q, Wd + doff); }
            else if constexpr (WT == 16u) { core_moe_iq2_fetch(drow, 0u, d_bits, q); core_moe_iq2_store16(d_bits, q, aq, Wd + doff); }
            else if constexpr (WT == 10u) { core_moe_q2k_fetch(drow, 0u, aq, hdr, dm_bits, q); core_moe_q2k_store16(0u, aq, hdr, dm_bits, q, Wd + doff); }
            else { core_moe_mxfp4_fetch(drow, 0u, mx); core_moe_mxfp4_store16(mx, aq, Wd + doff); }
        }
        else for (uint i = 0; i < 16; i++) { Wd[doff + i] = DT(0); Wd[doff + 32 + i] = DT(0); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < nks; ks++) {
            const bool more = ks + 1u < nks;
            if (more && a_row) {
                if constexpr (WT == 12u && is_same<DT, half>::value) core_moe_q4k_fetch(drow, ks + 1u, aq, hdr, q);
                else if constexpr (WT == 16u) core_moe_iq2_fetch(drow, ks + 1u, d_bits, q);
                else if constexpr (WT == 10u) core_moe_q2k_fetch(drow, ks + 1u, aq, hdr, dm_bits, q);
                else core_moe_mxfp4_fetch(drow, ks + 1u, mx);
            }
            if (sg_on) {
                threadgroup const DT *wl = Wd + (ks & 1u) * TILE + woff;
                auto a0 = mm.template get_left_input_cooperative_tensor<DT, DT, float>();
                auto b0 = mm.template get_right_input_cooperative_tensor<DT, DT, float>();
#pragma unroll
                for (uint kk = 0; kk < (uint)BK; kk += SK) {
#pragma unroll
                    for (uint g = 0; g < 8; g++) {
                        const vec<DT, 4> v = *(device const vec<DT, 4> *)(xl[(g & 1u) + ((g >> 2) & 1u) * 2u] + ks * BK + kk + ((g >> 1) & 1u) * 16u);
                        a0[g * 4 + 0] = v[0]; a0[g * 4 + 1] = v[1]; a0[g * 4 + 2] = v[2]; a0[g * 4 + 3] = v[3];
                        const vec<DT, 4> w = *(threadgroup const vec<DT, 4> *)(wl + (g & 3u) * 8u * BKP + kk + (g >> 2) * 16u);
                        b0[g * 4 + 0] = w[0]; b0[g * 4 + 1] = w[1]; b0[g * 4 + 2] = w[2]; b0[g * 4 + 3] = w[3];
                    }
                    mm.run(a0, b0, cT);
                }
            }
            if (more) {
                threadgroup DT *dn = Wd + ((ks + 1u) & 1u) * TILE + doff;
                if (a_row) {
                    if constexpr (WT == 12u && is_same<DT, half>::value) core_moe_q4k_store16(ks + 1u, hdr, q, dn);
                    else if constexpr (WT == 16u) core_moe_iq2_store16(d_bits, q, aq, dn);
                    else if constexpr (WT == 10u) core_moe_q2k_store16(ks + 1u, aq, hdr, dm_bits, q, dn);
                    else core_moe_mxfp4_store16(mx, aq, dn);
                }
                else for (uint i = 0; i < 16; i++) { dn[i] = DT(0); dn[32 + i] = DT(0); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg_on) {
#pragma unroll
            for (uint r = 0; r < 4; r++) {
                const uint j = tm + lr + (r & 1u) * 8u + (r >> 1) * 16u;
                if (j >= n_tile) continue;
                const int pair = list[t0 + j];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                device float *out = part + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0 + tn + lc;
#pragma unroll
                for (uint ch = 0; ch < 2; ch++) {
                    const uint eb = (r & 1u) * 4u + (r >> 1) * 16u + ch * 8u;
                    if (row0 + tn + lc + ch * 16u < args.out_rows)
                        *(device float4 *)(out + ch * 16u) = float4(cT[eb], cT[eb + 1], cT[eb + 2], cT[eb + 3]);
                }
            }
        }
    }
}

template <uint WT>
kernel void kernel_core_moe_mm_up_relu2_naxsg_db_bf16_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *up_base,
        device const int32_t *counts,
        device bfloat        *xs,
        device bfloat        *mids,
        device const uint32_t *offs,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64, SK = 32, BKP = BK + 8, TILE = BN * BKP;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + BN - 1u) / BN; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = args.expert_first + tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (tile0 * BM >= count) return;
    threadgroup bfloat *Wu = (threadgroup bfloat *)shmem;
    device const char *ubase = up_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    const uint row0 = rb * BN;
    const uint nks = args.in_dim / BK;
    const uint ar = (uint)tid / 2u, aq = (uint)tid & 1u;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *urow = ubase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
    const uint doff = ar * BKP + aq * 16u;
    const uint tm = ((uint)sgitg >> 1) * 32u, tn = ((uint)sgitg & 1u) * 32u;
    const uint lq = (uint)tiisg >> 2;
    const uint lr = (lq & 4u) | (((uint)tiisg >> 1) & 3u);
    const uint lc = ((lq & 2u) | ((uint)tiisg & 1u)) * 4u;
    const uint woff = (tn + lr) * BKP + lc;
    auto tW = tensor(Wu, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BKP}));
    matmul2d<matmul2d_descriptor(32, 32, SK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> mm;
    const uint xoff = offs[e];
    for (uint tile = tile0; tile * BM < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * BM;
        const uint n_tile = min((uint)BM, count - t0);
        const bool sg_on = tm < n_tile;
        auto tX = tensor(xs + (uint64_t)(xoff + t0) * args.in_dim, dextents<int32_t, 2>((int32_t)args.in_dim, 32));
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
        device const bfloat *xl[4];
        {
            const uint last = n_tile > tm ? n_tile - 1u - tm : 0u;
            for (uint r = 0; r < 4; r++) xl[r] = xs + (uint64_t)(xoff + t0 + tm + min(lr + r * 8u, last)) * args.in_dim + lc;
        }
        uint4 hdr = uint4(0u), q = uint4(0u);
        uint dm_bits = 0u;
        ushort d_bits = 0u;
        uchar mx[34];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (a_row) {
            if constexpr (WT == 16u) { core_moe_iq2_fetch(urow, 0u, d_bits, q); core_moe_iq2_store16(d_bits, q, aq, Wu + doff); }
            else if constexpr (WT == 10u) { core_moe_q2k_fetch(urow, 0u, aq, hdr, dm_bits, q); core_moe_q2k_store16(0u, aq, hdr, dm_bits, q, Wu + doff); }
            else { core_moe_mxfp4_fetch(urow, 0u, mx); core_moe_mxfp4_store16(mx, aq, Wu + doff); }
        }
        else for (uint i = 0; i < 16; i++) { Wu[doff + i] = bfloat(0); Wu[doff + 32 + i] = bfloat(0); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < nks; ks++) {
            const bool more = ks + 1u < nks;
            if (more && a_row) {
                if constexpr (WT == 16u) core_moe_iq2_fetch(urow, ks + 1u, d_bits, q);
                else if constexpr (WT == 10u) core_moe_q2k_fetch(urow, ks + 1u, aq, hdr, dm_bits, q);
                else core_moe_mxfp4_fetch(urow, ks + 1u, mx);
            }
            if (sg_on) {
                threadgroup const bfloat *wl = Wu + (ks & 1u) * TILE + woff;
                auto a0 = mm.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                auto b0 = mm.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
#pragma unroll
                for (uint kk = 0; kk < (uint)BK; kk += SK) {
#pragma unroll
                    for (uint g = 0; g < 8; g++) {
                        const bfloat4 v = *(device const bfloat4 *)(xl[(g & 1u) + ((g >> 2) & 1u) * 2u] + ks * BK + kk + ((g >> 1) & 1u) * 16u);
                        a0[g * 4 + 0] = v[0]; a0[g * 4 + 1] = v[1]; a0[g * 4 + 2] = v[2]; a0[g * 4 + 3] = v[3];
                        const bfloat4 w = *(threadgroup const bfloat4 *)(wl + (g & 3u) * 8u * BKP + kk + (g >> 2) * 16u);
                        b0[g * 4 + 0] = w[0]; b0[g * 4 + 1] = w[1]; b0[g * 4 + 2] = w[2]; b0[g * 4 + 3] = w[3];
                    }
                    mm.run(a0, b0, cT);
                }
            }
            if (more) {
                threadgroup bfloat *dn = Wu + ((ks + 1u) & 1u) * TILE + doff;
                if (a_row) {
                    if constexpr (WT == 16u) core_moe_iq2_store16(d_bits, q, aq, dn);
                    else if constexpr (WT == 10u) core_moe_q2k_store16(ks + 1u, aq, hdr, dm_bits, q, dn);
                    else core_moe_mxfp4_store16(mx, aq, dn);
                }
                else for (uint i = 0; i < 16; i++) { dn[i] = bfloat(0); dn[32 + i] = bfloat(0); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg_on) {
#pragma unroll
            for (uint r = 0; r < 4; r++) {
                const uint j = tm + lr + (r & 1u) * 8u + (r >> 1) * 16u;
                if (j >= n_tile) continue;
                device bfloat *out = mids + (uint64_t)(xoff + t0 + j) * args.out_rows + row0 + tn + lc;
#pragma unroll
                for (uint ch = 0; ch < 2; ch++) {
                    const uint eb = (r & 1u) * 4u + (r >> 1) * 16u + ch * 8u;
                    if (row0 + tn + lc + ch * 16u < args.out_rows) {
                        bfloat4 v;
#pragma unroll
                        for (uint c = 0; c < 4; c++) {
                            float af = (float)bfloat(cT[eb + c]);
                            if (args.clamp_scale > 1.0e-6f) af = args.clamp_scale * tanh(af / args.clamp_scale);
                            const float a = fmax(af, 0.0f);
                            v[c] = bfloat(a * a);
                        }
                        *(device bfloat4 *)(out + ch * 16u) = v;
                    }
                }
            }
        }
    }
}

template <uint WT>
kernel void kernel_core_quant_mm_bf16_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *w_base,
        device bfloat        *x_bf,
        device float         *out_buf,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64, SK = 32, BKP = BK + 8, TILE = BN * BKP;
    const uint row0 = tgpig.x * BN;
    const uint t0 = tgpig.y * BM;
    if (row0 >= args.out_rows || t0 >= args.n_tokens) return;
    const uint n_tile = min((uint)BM, args.n_tokens - t0);
    threadgroup bfloat *Wd = (threadgroup bfloat *)shmem;
    const uint nks = args.in_dim / BK;
    const uint ar = (uint)tid / 2u, aq = (uint)tid & 1u;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *drow = w_base + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
    const uint doff = ar * BKP + aq * 16u;
    const uint tm = ((uint)sgitg >> 1) * 32u, tn = ((uint)sgitg & 1u) * 32u;
    const bool sg_on = tm < n_tile;
    const uint lq = (uint)tiisg >> 2;
    const uint lr = (lq & 4u) | (((uint)tiisg >> 1) & 3u);
    const uint lc = ((lq & 2u) | ((uint)tiisg & 1u)) * 4u;
    const uint woff = (tn + lr) * BKP + lc;
    auto tW = tensor(Wd, dextents<int32_t, 2>(BK, BN), array<int, 2>({1, BKP}));
    auto tX = tensor(x_bf + (uint64_t)t0 * args.in_dim, dextents<int32_t, 2>((int32_t)args.in_dim, 32));
    matmul2d<matmul2d_descriptor(32, 32, SK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
    device const bfloat *xl[4];
    {
        const uint last = n_tile > tm ? n_tile - 1u - tm : 0u;
        for (uint r = 0; r < 4; r++) xl[r] = x_bf + (uint64_t)(t0 + tm + min(lr + r * 8u, last)) * args.in_dim + lc;
    }
    uint4 hdr = uint4(0u), q = uint4(0u);
    uint dm_bits = 0u;
    ushort d_bits = 0u;
    uchar mx[34];
    if (a_row) {
        if constexpr (WT == 16u) { core_moe_iq2_fetch(drow, 0u, d_bits, q); core_moe_iq2_store16(d_bits, q, aq, Wd + doff); }
        else if constexpr (WT == 10u) { core_moe_q2k_fetch(drow, 0u, aq, hdr, dm_bits, q); core_moe_q2k_store16(0u, aq, hdr, dm_bits, q, Wd + doff); }
        else { core_moe_mxfp4_fetch(drow, 0u, mx); core_moe_mxfp4_store16(mx, aq, Wd + doff); }
    }
    else for (uint i = 0; i < 16; i++) { Wd[doff + i] = bfloat(0); Wd[doff + 32 + i] = bfloat(0); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ks = 0; ks < nks; ks++) {
        const bool more = ks + 1u < nks;
        if (more && a_row) {
            if constexpr (WT == 16u) core_moe_iq2_fetch(drow, ks + 1u, d_bits, q);
            else if constexpr (WT == 10u) core_moe_q2k_fetch(drow, ks + 1u, aq, hdr, dm_bits, q);
            else core_moe_mxfp4_fetch(drow, ks + 1u, mx);
        }
        if (sg_on) {
            threadgroup const bfloat *wl = Wd + (ks & 1u) * TILE + woff;
            auto a0 = mm.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto b0 = mm.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
#pragma unroll
            for (uint kk = 0; kk < (uint)BK; kk += SK) {
#pragma unroll
                for (uint g = 0; g < 8; g++) {
                    const bfloat4 v = *(device const bfloat4 *)(xl[(g & 1u) + ((g >> 2) & 1u) * 2u] + ks * BK + kk + ((g >> 1) & 1u) * 16u);
                    a0[g * 4 + 0] = v[0]; a0[g * 4 + 1] = v[1]; a0[g * 4 + 2] = v[2]; a0[g * 4 + 3] = v[3];
                    const bfloat4 w = *(threadgroup const bfloat4 *)(wl + (g & 3u) * 8u * BKP + kk + (g >> 2) * 16u);
                    b0[g * 4 + 0] = w[0]; b0[g * 4 + 1] = w[1]; b0[g * 4 + 2] = w[2]; b0[g * 4 + 3] = w[3];
                }
                mm.run(a0, b0, cT);
            }
        }
        if (more) {
            threadgroup bfloat *dn = Wd + ((ks + 1u) & 1u) * TILE + doff;
            if (a_row) {
                if constexpr (WT == 16u) core_moe_iq2_store16(d_bits, q, aq, dn);
                else if constexpr (WT == 10u) core_moe_q2k_store16(ks + 1u, aq, hdr, dm_bits, q, dn);
                else core_moe_mxfp4_store16(mx, aq, dn);
            }
            else for (uint i = 0; i < 16; i++) { dn[i] = bfloat(0); dn[32 + i] = bfloat(0); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_on) {
        const uint out_stride = args.n_out;
        const uint out_col0 = args.n_slots;
#pragma unroll
        for (uint r = 0; r < 4; r++) {
            const uint j = tm + lr + (r & 1u) * 8u + (r >> 1) * 16u;
            if (j >= n_tile) continue;
            device float *out = out_buf + (uint64_t)(t0 + j) * out_stride + out_col0 + row0 + tn + lc;
#pragma unroll
            for (uint ch = 0; ch < 2; ch++) {
                const uint eb = (r & 1u) * 4u + (r >> 1) * 16u + ch * 8u;
                if (row0 + tn + lc + ch * 16u < args.out_rows)
                    *(device float4 *)(out + ch * 16u) = float4(cT[eb], cT[eb + 1], cT[eb + 2], cT[eb + 3]);
            }
        }
    }
}

template <bool ALL, uint WT = 12u>
kernel void kernel_core_moe_mm_mid_naxsg_pair_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device half          *xs,
        device float         *mid,
        device half          *midh,
        device const uint32_t *offs,
        device half          *mids,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BO = 32, BK = 64, SK = 32, BKP = BK + 8, TILE = 64 * BKP;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + BO - 1u) / BO; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (count == 0u) return;
    threadgroup half *W = (threadgroup half *)shmem;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * BO;
    const uint nks = args.in_dim / BK;
    const uint pr = (uint)tid / 2u, aq = (uint)tid & 1u;
    const bool is_up = ((pr >> 4) & 1u) != 0u;
    const uint wrow = row0 + ((pr >> 5) << 4) + (pr & 15u);
    const bool a_row = wrow < args.out_rows;
    device const char *wb = (is_up ? up_base : gate_base) + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const char *lrow = wb + (uint64_t)min(wrow, args.out_rows - 1u) * args.row_bytes;
    const uint doff = pr * BKP + aq * 16u;
    const uint tm = ((uint)sgitg >> 1) * 32u, tn = ((uint)sgitg & 1u) * 32u;
    const uint lq = (uint)tiisg >> 2;
    const uint lr = (lq & 4u) | (((uint)tiisg >> 1) & 3u);
    const uint lc = ((lq & 2u) | ((uint)tiisg & 1u)) * 4u;
    const uint woff = (tn + lr) * BKP + lc;
    auto tW = tensor(W, dextents<int32_t, 2>(BK, 64), array<int, 2>({1, BKP}));
    matmul2d<matmul2d_descriptor(32, 32, SK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> mm;
    const uint xoff = offs[e];
    const float swiglu_limit = as_type<float>(args.pad);
    for (uint tile = tile0; tile * BM < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * BM;
        const uint n_tile = min((uint)BM, count - t0);
        const bool sg_on = tm < n_tile;
        auto tX = tensor(xs + (uint64_t)(xoff + t0) * args.in_dim, dextents<int32_t, 2>((int32_t)args.in_dim, 32));
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
        device const half *xl[4];
        {
            const uint last = n_tile > tm ? n_tile - 1u - tm : 0u;
            for (uint r = 0; r < 4; r++) xl[r] = xs + (uint64_t)(xoff + t0 + tm + min(lr + r * 8u, last)) * args.in_dim + lc;
        }
        uint4 hdr = uint4(0u), q = uint4(0u);
        uint dm_bits = 0u;
        ushort d_bits = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (a_row) {
            if constexpr (WT == 12u) { core_moe_q4k_fetch(lrow, 0u, aq, hdr, q); core_moe_q4k_store16(0u, hdr, q, W + doff); }
            else if constexpr (WT == 16u) { core_moe_iq2_fetch(lrow, 0u, d_bits, q); core_moe_iq2_store16(d_bits, q, aq, W + doff); }
            else { core_moe_q2k_fetch(lrow, 0u, aq, hdr, dm_bits, q); core_moe_q2k_store16(0u, aq, hdr, dm_bits, q, W + doff); }
        }
        else for (uint i = 0; i < 16; i++) { W[doff + i] = 0.0h; W[doff + 32 + i] = 0.0h; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < nks; ks++) {
            const bool more = ks + 1u < nks;
            if (more && a_row) {
                if constexpr (WT == 12u) core_moe_q4k_fetch(lrow, ks + 1u, aq, hdr, q);
                else if constexpr (WT == 16u) core_moe_iq2_fetch(lrow, ks + 1u, d_bits, q);
                else core_moe_q2k_fetch(lrow, ks + 1u, aq, hdr, dm_bits, q);
            }
            if (sg_on) {
                threadgroup const half *wl = W + (ks & 1u) * TILE + woff;
                auto a0 = mm.template get_left_input_cooperative_tensor<half, half, float>();
                auto b0 = mm.template get_right_input_cooperative_tensor<half, half, float>();
#pragma unroll
                for (uint kk = 0; kk < (uint)BK; kk += SK) {
#pragma unroll
                    for (uint g = 0; g < 8; g++) {
                        const half4 v = *(device const half4 *)(xl[(g & 1u) + ((g >> 2) & 1u) * 2u] + ks * BK + kk + ((g >> 1) & 1u) * 16u);
                        a0[g * 4 + 0] = v[0]; a0[g * 4 + 1] = v[1]; a0[g * 4 + 2] = v[2]; a0[g * 4 + 3] = v[3];
                        const half4 w = *(threadgroup const half4 *)(wl + (g & 3u) * 8u * BKP + kk + (g >> 2) * 16u);
                        b0[g * 4 + 0] = w[0]; b0[g * 4 + 1] = w[1]; b0[g * 4 + 2] = w[2]; b0[g * 4 + 3] = w[3];
                    }
                    mm.run(a0, b0, cT);
                }
            }
            if (more) {
                threadgroup half *dn = W + ((ks + 1u) & 1u) * TILE + doff;
                if (a_row) {
                    if constexpr (WT == 12u) core_moe_q4k_store16(ks + 1u, hdr, q, dn);
                    else if constexpr (WT == 16u) core_moe_iq2_store16(d_bits, q, aq, dn);
                    else core_moe_q2k_store16(ks + 1u, aq, hdr, dm_bits, q, dn);
                }
                else for (uint i = 0; i < 16; i++) { dn[i] = 0.0h; dn[32 + i] = 0.0h; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg_on) {
            const uint o0 = row0 + tn / 2u + lc;
#pragma unroll
            for (uint r = 0; r < 4; r++) {
                const uint j = tm + lr + (r & 1u) * 8u + (r >> 1) * 16u;
                if (j >= n_tile || o0 >= args.out_rows) continue;
                const uint eb = (r & 1u) * 4u + (r >> 1) * 16u;
                float4 v;
                for (uint c = 0; c < 4; c++) {
                    const float gv = cT[eb + c], uv = cT[eb + 8u + c];
                    v[c] = swiglu_limit > 1.0e-6f ? core_moe_silu(min(gv, swiglu_limit)) * clamp(uv, -swiglu_limit, swiglu_limit)
                                                  : core_moe_silu(gv) * uv;
                }
                *(device half4 *)(mids + (uint64_t)(xoff + t0 + j) * args.out_rows + o0) = half4(v);
                if (ALL) {
                    const int pair = list[t0 + j];
                    const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                    *(device float4 *)(mid + ((uint64_t)t * args.n_out + slot) * args.out_rows + o0) = v;
                    *(device half4 *)(midh + ((uint64_t)t * args.n_out + slot) * args.out_rows + o0) = half4(v);
                }
            }
        }
    }
}

#define CORE_MOE_NAX_MID_SIG_HALF constant ds4_core_args_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const half *, device float *, device half *, device half *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_NAX_MID_SIG_FLOAT constant ds4_core_args_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, device half *, device half *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_NAX_DOWN_SIG_HALF constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const half *, device float *, device const half *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_NAX_DOWN_SIG_FLOAT constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, device const half *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_NAXSG_MID_SIG constant ds4_core_args_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device half *, device float *, device half *, device const uint32_t *, device half *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_NAXSG_DOWN_SIG constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device half *, device float *, device const uint32_t *, threadgroup char *, uint3, ushort, ushort, ushort
template [[host_name("kernel_core_moe_mm_mid_naxsg")]] kernel void kernel_core_moe_mm_mid_naxsg_t<false>(CORE_MOE_NAXSG_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_naxsg_q4kv")]] kernel void kernel_core_moe_mm_mid_naxsg_t<true>(CORE_MOE_NAXSG_MID_SIG);
template [[host_name("kernel_core_moe_mm_down_naxsg")]] kernel void kernel_core_moe_mm_down_naxsg_t<false>(CORE_MOE_NAXSG_DOWN_SIG);
template [[host_name("kernel_core_moe_mm_down_naxsg_q4kv")]] kernel void kernel_core_moe_mm_down_naxsg_t<true>(CORE_MOE_NAXSG_DOWN_SIG);
template [[host_name("kernel_core_moe_mm_down_naxsg_db")]] kernel void kernel_core_moe_mm_down_naxsg_db_t<12>(CORE_MOE_NAXSG_DOWN_SIG);
template [[host_name("kernel_core_moe_mm_down_naxsg_db_mxfp4")]] kernel void kernel_core_moe_mm_down_naxsg_db_t<39>(CORE_MOE_NAXSG_DOWN_SIG);
template [[host_name("kernel_core_moe_mm_down_naxsg_db_iq2")]] kernel void kernel_core_moe_mm_down_naxsg_db_t<16>(CORE_MOE_NAXSG_DOWN_SIG);
template [[host_name("kernel_core_moe_mm_down_naxsg_db_q2k")]] kernel void kernel_core_moe_mm_down_naxsg_db_t<10>(CORE_MOE_NAXSG_DOWN_SIG);
template [[host_name("kernel_core_moe_mm_mid_naxsg_pair")]] kernel void kernel_core_moe_mm_mid_naxsg_pair_t<false, 12>(CORE_MOE_NAXSG_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_naxsg_pair_all")]] kernel void kernel_core_moe_mm_mid_naxsg_pair_t<true, 12>(CORE_MOE_NAXSG_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_naxsg_pair_all_iq2")]] kernel void kernel_core_moe_mm_mid_naxsg_pair_t<true, 16>(CORE_MOE_NAXSG_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_naxsg_pair_all_q2k")]] kernel void kernel_core_moe_mm_mid_naxsg_pair_t<true, 10>(CORE_MOE_NAXSG_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_nax")]] kernel void kernel_core_moe_mm_mid_nax_t<32, half, false>(CORE_MOE_NAX_MID_SIG_HALF);
template [[host_name("kernel_core_moe_mm_mid_nax64")]] kernel void kernel_core_moe_mm_mid_nax_t<64, half, false>(CORE_MOE_NAX_MID_SIG_HALF);
template [[host_name("kernel_core_moe_mm_down_nax")]] kernel void kernel_core_moe_mm_down_nax_t<32, half, false>(CORE_MOE_NAX_DOWN_SIG_HALF);
template [[host_name("kernel_core_moe_mm_down_nax64")]] kernel void kernel_core_moe_mm_down_nax_t<64, half, false>(CORE_MOE_NAX_DOWN_SIG_HALF);
template [[host_name("kernel_core_moe_mm_mid_naxf")]] kernel void kernel_core_moe_mm_mid_nax_t<32, float, false>(CORE_MOE_NAX_MID_SIG_FLOAT);
template [[host_name("kernel_core_moe_mm_mid_naxf64")]] kernel void kernel_core_moe_mm_mid_nax_t<64, float, false>(CORE_MOE_NAX_MID_SIG_FLOAT);
template [[host_name("kernel_core_moe_mm_down_naxf")]] kernel void kernel_core_moe_mm_down_nax_t<32, float, false>(CORE_MOE_NAX_DOWN_SIG_FLOAT);
template [[host_name("kernel_core_moe_mm_down_naxf64")]] kernel void kernel_core_moe_mm_down_nax_t<64, float, false>(CORE_MOE_NAX_DOWN_SIG_FLOAT);
template [[host_name("kernel_core_moe_mm_mid_naxc")]] kernel void kernel_core_moe_mm_mid_nax_t<32, float, true>(CORE_MOE_NAX_MID_SIG_FLOAT);
template [[host_name("kernel_core_moe_mm_mid_naxc64")]] kernel void kernel_core_moe_mm_mid_nax_t<64, float, true>(CORE_MOE_NAX_MID_SIG_FLOAT);
template [[host_name("kernel_core_moe_mm_down_naxc")]] kernel void kernel_core_moe_mm_down_nax_t<32, half, true>(CORE_MOE_NAX_DOWN_SIG_HALF);
template [[host_name("kernel_core_moe_mm_down_naxc64")]] kernel void kernel_core_moe_mm_down_nax_t<64, half, true>(CORE_MOE_NAX_DOWN_SIG_HALF);
#define CORE_MOE_NAXSG_DOWN_BF16_SIG constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device bfloat *, device float *, device const uint32_t *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_NAXSG_UP_RELU2_BF16_SIG constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device bfloat *, device bfloat *, device const uint32_t *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_QUANT_MM_BF16_SIG constant ds4_core_args_moe_mm &, device const char *, device bfloat *, device float *, threadgroup char *, uint2, ushort, ushort, ushort
template [[host_name("kernel_core_moe_mm_down_naxsg_db_bf16_iq2")]] kernel void kernel_core_moe_mm_down_naxsg_db_t<16, bfloat, true>(CORE_MOE_NAXSG_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_naxsg_db_bf16_q2k")]] kernel void kernel_core_moe_mm_down_naxsg_db_t<10, bfloat, true>(CORE_MOE_NAXSG_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_naxsg_db_bf16_mxfp4")]] kernel void kernel_core_moe_mm_down_naxsg_db_t<39, bfloat, true>(CORE_MOE_NAXSG_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_naxsg_db_bf16_iq2")]] kernel void kernel_core_moe_mm_up_relu2_naxsg_db_bf16_t<16>(CORE_MOE_NAXSG_UP_RELU2_BF16_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_naxsg_db_bf16_q2k")]] kernel void kernel_core_moe_mm_up_relu2_naxsg_db_bf16_t<10>(CORE_MOE_NAXSG_UP_RELU2_BF16_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_naxsg_db_bf16_mxfp4")]] kernel void kernel_core_moe_mm_up_relu2_naxsg_db_bf16_t<39>(CORE_MOE_NAXSG_UP_RELU2_BF16_SIG);
template [[host_name("kernel_core_quant_mm_bf16_iq2")]] kernel void kernel_core_quant_mm_bf16_t<16>(CORE_QUANT_MM_BF16_SIG);
template [[host_name("kernel_core_quant_mm_bf16_q2k")]] kernel void kernel_core_quant_mm_bf16_t<10>(CORE_QUANT_MM_BF16_SIG);
template [[host_name("kernel_core_quant_mm_bf16_mxfp4")]] kernel void kernel_core_quant_mm_bf16_t<39>(CORE_QUANT_MM_BF16_SIG);

template <uint WT, typename DT> struct core_moe_nax16_stage;

template <> struct core_moe_nax16_stage<12u, half> {
    uint4 hdr, q;
    inline void fetch(device const char *row, uint ks, uint aq) thread {
        core_moe_q4k_fetch(row, ks, aq, hdr, q);
    }
    inline void store(uint ks, uint aq, threadgroup half *dst) const thread {
        (void)aq;
        core_moe_q4k_store16(ks, hdr, q, dst);
    }
};

template <typename DT> struct core_moe_nax16_stage<16u, DT> {
    ushort d_bits;
    uint4 q;
    inline void fetch(device const char *row, uint ks, uint aq) thread {
        (void)aq;
        core_moe_iq2_fetch(row, ks, d_bits, q);
    }
    inline void store(uint ks, uint aq, threadgroup DT *dst) const thread {
        (void)ks;
        core_moe_iq2_store16(d_bits, q, aq, dst);
    }
};

template <typename DT> struct core_moe_nax16_stage<10u, DT> {
    uint4 hdr, q;
    uint dm_bits;
    inline void fetch(device const char *row, uint ks, uint aq) thread {
        core_moe_q2k_fetch(row, ks, aq, hdr, dm_bits, q);
    }
    inline void store(uint ks, uint aq, threadgroup DT *dst) const thread {
        core_moe_q2k_store16(ks, aq, hdr, dm_bits, q, dst);
    }
};

template <typename DT> struct core_moe_nax16_stage<39u, DT> {
    uchar mx[34];
    inline void fetch(device const char *row, uint ks, uint aq) thread {
        (void)aq;
        core_moe_mxfp4_fetch(row, ks, mx);
    }
    inline void store(uint ks, uint aq, threadgroup DT *dst) const thread {
        (void)ks;
        core_moe_mxfp4_store16(mx, aq, dst);
    }
};

template <typename DT> struct core_moe_nax16_stage<8u, DT> {
    ushort d0, d1;
    uchar q0[16], q1[16];
    inline void fetch(device const char *row, uint ks, uint aq) thread {
        device const uchar *b0 = (device const uchar *)(row + (uint64_t)(ks * 2u) * 34u);
        device const uchar *b1 = b0 + 34u;
        d0 = *(device const ushort *)b0;
        d1 = *(device const ushort *)b1;
#pragma unroll
        for (uint i = 0; i < 16u; i++) {
            q0[i] = b0[2u + aq * 16u + i];
            q1[i] = b1[2u + aq * 16u + i];
        }
    }
    inline void store(uint ks, uint aq, threadgroup DT *dst) const thread {
        (void)ks;
        (void)aq;
        const float s0 = (float)as_type<half>(d0), s1 = (float)as_type<half>(d1);
#pragma unroll
        for (uint i = 0; i < 16u; i++) {
            dst[i] = (DT)((float)as_type<char>(q0[i]) * s0);
            dst[32u + i] = (DT)((float)as_type<char>(q1[i]) * s1);
        }
    }
};

template <uint WT>
kernel void kernel_core_quant_mm_bf16_bm16_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *w_base,
        device bfloat        *x_bf,
        device float         *out_buf,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 16u, BN = 64u, BK = 64u, BKP = BK + 8u, TILE = BN * BKP;
    const uint row0 = tgpig.x * BN;
    const uint t0 = tgpig.y * BM;
    if (row0 >= args.out_rows || t0 >= args.n_tokens) return;
    const uint n_tile = min(BM, args.n_tokens - t0);
    threadgroup bfloat *Wd = (threadgroup bfloat *)shmem;
    const uint nks = args.in_dim / BK;
    const uint ar0 = (uint)tid >> 1u, ar1 = ar0 + 32u, aq = (uint)tid & 1u;
    const bool a_row0 = row0 + ar0 < args.out_rows;
    const bool a_row1 = row0 + ar1 < args.out_rows;
    device const char *drow0 = w_base + (uint64_t)min(row0 + ar0, args.out_rows - 1u) * args.row_bytes;
    device const char *drow1 = w_base + (uint64_t)min(row0 + ar1, args.out_rows - 1u) * args.row_bytes;
    const uint doff0 = ar0 * BKP + aq * 16u;
    const uint doff1 = ar1 * BKP + aq * 16u;
    core_moe_nax16_stage<WT, bfloat> st0, st1;

    const uint tn = (uint)sgitg * 32u;
    const short2 fc = ds4_core_frag_coord(tiisg);
    const uint r0 = min((uint)fc.y, n_tile - 1u);
    const uint r1 = min((uint)fc.y + 8u, n_tile - 1u);
    device const bfloat *x0 = x_bf + (uint64_t)(t0 + r0) * args.in_dim + fc.x;
    device const bfloat *x1 = x_bf + (uint64_t)(t0 + r1) * args.in_dim + fc.x;
    vec<float, 8> acc0 = 0.0f, acc1 = 0.0f;

    if (a_row0) { st0.fetch(drow0, 0u, aq); st0.store(0u, aq, Wd + doff0); }
    else for (uint i = 0; i < 16u; i++) { Wd[doff0 + i] = bfloat(0); Wd[doff0 + 32u + i] = bfloat(0); }
    if (a_row1) { st1.fetch(drow1, 0u, aq); st1.store(0u, aq, Wd + doff1); }
    else for (uint i = 0; i < 16u; i++) { Wd[doff1 + i] = bfloat(0); Wd[doff1 + 32u + i] = bfloat(0); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0; ks < nks; ks++) {
        const bool more = ks + 1u < nks;
        if (more) {
            if (a_row0) st0.fetch(drow0, ks + 1u, aq);
            if (a_row1) st1.fetch(drow1, ks + 1u, aq);
        }
        threadgroup const bfloat *ws = Wd + (ks & 1u) * TILE + (tn + (uint)fc.y) * BKP + (uint)fc.x;
        FOR_UNROLL (uint s = 0; s < 4u; s++) {
            const bfloat4 v0 = *(device const bfloat4 *)(x0 + ks * BK + s * 16u);
            const bfloat4 v1 = *(device const bfloat4 *)(x1 + ks * BK + s * 16u);
            vec<bfloat, 8> a;
            FOR_UNROLL (short c = 0; c < 4; c++) { a[c] = v0[c]; a[4 + c] = v1[c]; }
            threadgroup const bfloat *p0 = ws + s * 16u;
            threadgroup const bfloat *p1 = p0 + 16u * BKP;
            vec<bfloat, 8> b0, b1;
            FOR_UNROLL (short c = 0; c < 4; c++) {
                b0[c] = p0[c]; b0[4 + c] = p0[8u * BKP + c];
                b1[c] = p1[c]; b1[4 + c] = p1[8u * BKP + c];
            }
            ds4_core_frag_mma(acc0, acc1, a, b0, b1);
        }
        if (more) {
            threadgroup bfloat *wn = Wd + ((ks + 1u) & 1u) * TILE;
            if (a_row0) st0.store(ks + 1u, aq, wn + doff0);
            else for (uint i = 0; i < 16u; i++) { wn[doff0 + i] = bfloat(0); wn[doff0 + 32u + i] = bfloat(0); }
            if (a_row1) st1.store(ks + 1u, aq, wn + doff1);
            else for (uint i = 0; i < 16u; i++) { wn[doff1 + i] = bfloat(0); wn[doff1 + 32u + i] = bfloat(0); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_stride = args.n_out;
    const uint out_col0 = args.n_slots;
    const uint c0 = row0 + tn + (uint)fc.x;
    const uint c1 = c0 + 16u;
    FOR_UNROLL (uint rp = 0; rp < 2u; rp++) {
        const uint j = (uint)fc.y + rp * 8u;
        if (j < n_tile) {
            device float *out = out_buf + (uint64_t)(t0 + j) * out_stride + out_col0;
            const uint base = rp * 4u;
            if (c0 < args.out_rows)
                *(device float4 *)(out + c0) = float4(acc0[base], acc0[base + 1], acc0[base + 2], acc0[base + 3]);
            if (c1 < args.out_rows)
                *(device float4 *)(out + c1) = float4(acc1[base], acc1[base + 1], acc1[base + 2], acc1[base + 3]);
        }
    }
}

template [[host_name("kernel_core_quant_mm_bf16_bm16_iq2")]] kernel void kernel_core_quant_mm_bf16_bm16_t<16>(CORE_QUANT_MM_BF16_SIG);
template [[host_name("kernel_core_quant_mm_bf16_bm16_q2k")]] kernel void kernel_core_quant_mm_bf16_bm16_t<10>(CORE_QUANT_MM_BF16_SIG);
template [[host_name("kernel_core_quant_mm_bf16_bm16_mxfp4")]] kernel void kernel_core_quant_mm_bf16_bm16_t<39>(CORE_QUANT_MM_BF16_SIG);

struct ds4_core_args_moe_nax16_tiles {
    uint32_t n_expert;
    uint32_t expert_first;
    uint32_t expert_count;
    uint32_t gather_x;
    uint32_t mid_cols;
    uint32_t down_cols;
    uint32_t max_tiles;
    uint32_t update_down_only;
};

kernel void kernel_core_moe_nax16_tiles(
        constant ds4_core_args_moe_nax16_tiles & args,
        device const int32_t *counts,
        device uint32_t      *offs,
        device uint4         *tiles,
        device uint32_t      *indirect,
        ushort tid   [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    if (args.update_down_only != 0u) {
        if (tid == 0u) {
            const uint tot = indirect[4];
            indirect[6] = tot ? args.down_cols : 0u;
            indirect[7] = tot;
            indirect[8] = 1u;
        }
        return;
    }
    threadgroup uint sh_rows[16];
    threadgroup uint sh_tiles[16];
    const uint e = (uint)tid;
    const bool active = e >= args.expert_first && e < args.expert_first + args.expert_count && e < args.n_expert;
    const uint c = active ? (uint)max(counts[e], 0) : 0u;
    const uint nt = (c + 15u) >> 4u;
    const uint sg_row_ex = simd_prefix_exclusive_sum(c);
    const uint sg_tile_ex = simd_prefix_exclusive_sum(nt);
    if (lane == 31u) {
        sh_rows[sgitg] = sg_row_ex + c;
        sh_tiles[sgitg] = sg_tile_ex + nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        const uint r = lane < 16u ? sh_rows[lane] : 0u;
        const uint t = lane < 16u ? sh_tiles[lane] : 0u;
        const uint r_ex = simd_prefix_exclusive_sum(r);
        const uint t_ex = simd_prefix_exclusive_sum(t);
        if (lane < 16u) {
            sh_rows[lane] = r_ex;
            sh_tiles[lane] = t_ex;
        }
        if (lane == 15u) {
            const uint tot = t_ex + t;
            indirect[0] = tot ? args.gather_x : 0u;
            indirect[1] = tot;
            indirect[2] = 1u;
            indirect[3] = tot ? args.mid_cols : 0u;
            indirect[4] = tot;
            indirect[5] = 1u;
            indirect[6] = tot ? args.down_cols : 0u;
            indirect[7] = tot;
            indirect[8] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_off = sh_rows[sgitg] + sg_row_ex;
    const uint tile_off = sh_tiles[sgitg] + sg_tile_ex;
    if (e < args.n_expert) offs[e] = row_off;
    for (uint k = 0; k < nt; k++) {
        const uint t0 = k * 16u;
        if (tile_off + k < args.max_tiles) {
            tiles[tile_off + k] = uint4(row_off + t0, e, min(16u, c - t0), t0);
        }
    }
}

template <typename SRC_T, typename DST_T>
kernel void kernel_core_moe_nax16_gather_t(
        constant ds4_core_args_moe_mm & args,
        device const int32_t *lists,
        device const SRC_T   *x,
        device DST_T         *xs,
        device const uint4   *tiles,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]]) {
    const uint4 tile = tiles[tgpig.y];
    const uint xoff_t0 = tile.x, e = tile.y, n_tile = tile.z, t0 = tile.w;
    if (n_tile == 0u || e >= args.n_expert) return;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint n8 = args.in_dim / 8u;
    for (uint idx = tid; idx < n_tile * n8; idx += 128u) {
        const uint r = idx / n8, c = idx % n8;
        const uint tok = (uint)list[t0 + r] / args.n_slots;
        if constexpr (is_same<SRC_T, half>::value && is_same<DST_T, half>::value) {
            ((device uint4 *)(xs + (uint64_t)(xoff_t0 + r) * args.in_dim))[c] =
                ((device const uint4 *)(x + (uint64_t)tok * args.in_dim))[c];
        } else {
            device const float4 *sp = (device const float4 *)(x + (uint64_t)tok * args.in_dim + c * 8u);
            const vec<DST_T, 4> lo = vec<DST_T, 4>(sp[0]);
            const vec<DST_T, 4> hi = vec<DST_T, 4>(sp[1]);
            ((device uint4 *)(xs + (uint64_t)(xoff_t0 + r) * args.in_dim))[c] =
                uint4(as_type<uint>(lo.xy), as_type<uint>(lo.zw), as_type<uint>(hi.xy), as_type<uint>(hi.zw));
        }
    }
}

template [[host_name("kernel_core_moe_nax16_gather_h16")]] kernel void kernel_core_moe_nax16_gather_t<half, half>(
        constant ds4_core_args_moe_mm &, device const int32_t *, device const half *, device half *, device const uint4 *, uint3, ushort);
template [[host_name("kernel_core_moe_nax16_gather_f16")]] kernel void kernel_core_moe_nax16_gather_t<float, half>(
        constant ds4_core_args_moe_mm &, device const int32_t *, device const float *, device half *, device const uint4 *, uint3, ushort);
template [[host_name("kernel_core_moe_nax16_gather_bf16")]] kernel void kernel_core_moe_nax16_gather_t<float, bfloat>(
        constant ds4_core_args_moe_mm &, device const int32_t *, device const float *, device bfloat *, device const uint4 *, uint3, ushort);

template <bool ALL, uint WT>
kernel void kernel_core_moe_mm_mid_nax16_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const half    *xs,
        device float         *mid,
        device half          *midh,
        device half          *mids,
        device const uint4   *tiles,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig  [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BO = 32u, BK = 64u, BKP = BK + 8u, TILE = 64u * BKP;
    const uint4 tile = tiles[tgpig.y];
    const uint xoff_t0 = tile.x, e = tile.y, n_tile = tile.z, t0 = tile.w;
    const uint row0 = tgpig.x * BO;
    if (n_tile == 0u || row0 >= args.out_rows || e < args.expert_first || e >= args.n_expert) return;

    threadgroup half *W = (threadgroup half *)shmem;
    const uint nks = args.in_dim / BK;
    const uint r_half = (uint)tid >> 1u, aq = (uint)tid & 1u;
    const uint wrow = row0 + r_half;
    const bool a_row = wrow < args.out_rows;
    const uint pr_g = (r_half & 16u) * 2u + (r_half & 15u);
    const uint pr_u = pr_g + 16u;
    const uint doff_g = pr_g * BKP + aq * 16u;
    const uint doff_u = pr_u * BKP + aq * 16u;
    const uint64_t exp_off = (uint64_t)(e - args.expert_first) * args.expert_bytes;
    const uint64_t row_off = (uint64_t)min(wrow, args.out_rows - 1u) * args.row_bytes;
    device const char *grow = gate_base + exp_off + row_off;
    device const char *urow = up_base + exp_off + row_off;
    core_moe_nax16_stage<WT, half> st_g, st_u;

    const uint tn = (uint)sgitg * 32u;
    const short2 fc = ds4_core_frag_coord(tiisg);
    const uint r0 = min((uint)fc.y, n_tile - 1u);
    const uint r1 = min((uint)fc.y + 8u, n_tile - 1u);
    device const half *x0 = xs + (uint64_t)(xoff_t0 + r0) * args.in_dim + fc.x;
    device const half *x1 = xs + (uint64_t)(xoff_t0 + r1) * args.in_dim + fc.x;
    vec<float, 8> acc_g = 0.0f, acc_u = 0.0f;

    if (a_row) {
        st_g.fetch(grow, 0u, aq); st_g.store(0u, aq, W + doff_g);
        st_u.fetch(urow, 0u, aq); st_u.store(0u, aq, W + doff_u);
    } else {
        for (uint i = 0; i < 16u; i++) {
            W[doff_g + i] = 0.0h; W[doff_g + 32u + i] = 0.0h;
            W[doff_u + i] = 0.0h; W[doff_u + 32u + i] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0; ks < nks; ks++) {
        const bool more = ks + 1u < nks;
        if (more && a_row) {
            st_g.fetch(grow, ks + 1u, aq);
            st_u.fetch(urow, ks + 1u, aq);
        }
        threadgroup const half *ws = W + (ks & 1u) * TILE + (tn + (uint)fc.y) * BKP + (uint)fc.x;
        FOR_UNROLL (uint s = 0; s < 4u; s++) {
            const half4 v0 = *(device const half4 *)(x0 + ks * BK + s * 16u);
            const half4 v1 = *(device const half4 *)(x1 + ks * BK + s * 16u);
            vec<half, 8> a;
            FOR_UNROLL (short c = 0; c < 4; c++) { a[c] = v0[c]; a[4 + c] = v1[c]; }
            threadgroup const half *p0 = ws + s * 16u;
            threadgroup const half *p1 = p0 + 16u * BKP;
            vec<half, 8> bg, bu;
            FOR_UNROLL (short c = 0; c < 4; c++) {
                bg[c] = p0[c]; bg[4 + c] = p0[8u * BKP + c];
                bu[c] = p1[c]; bu[4 + c] = p1[8u * BKP + c];
            }
            ds4_core_frag_mma(acc_g, acc_u, a, bg, bu);
        }
        if (more) {
            threadgroup half *wn = W + ((ks + 1u) & 1u) * TILE;
            if (a_row) {
                st_g.store(ks + 1u, aq, wn + doff_g);
                st_u.store(ks + 1u, aq, wn + doff_u);
            } else {
                for (uint i = 0; i < 16u; i++) {
                    wn[doff_g + i] = 0.0h; wn[doff_g + 32u + i] = 0.0h;
                    wn[doff_u + i] = 0.0h; wn[doff_u + 32u + i] = 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint o0 = row0 + (uint)sgitg * 16u + (uint)fc.x;
    if (o0 >= args.out_rows) return;
    const float swiglu_limit = as_type<float>(args.pad);
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    FOR_UNROLL (uint rp = 0; rp < 2u; rp++) {
        const uint j = (uint)fc.y + rp * 8u;
        if (j < n_tile) {
            const uint base = rp * 4u;
            float4 v;
            FOR_UNROLL (uint c = 0; c < 4u; c++) {
                const float gv = acc_g[base + c], uv = acc_u[base + c];
                v[c] = swiglu_limit > 1.0e-6f
                    ? core_moe_silu(min(gv, swiglu_limit)) * clamp(uv, -swiglu_limit, swiglu_limit)
                    : core_moe_silu(gv) * uv;
            }
            *(device half4 *)(mids + (uint64_t)(xoff_t0 + j) * args.out_rows + o0) = half4(v);
            if (ALL) {
                const int pair = list[t0 + j];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                const uint64_t dst_idx = ((uint64_t)t * args.n_out + slot) * args.out_rows + o0;
                *(device float4 *)(mid + dst_idx) = v;
                *(device half4 *)(midh + dst_idx) = half4(v);
            }
        }
    }
}

template <uint WT>
kernel void kernel_core_moe_mm_up_relu2_nax16_bf16_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *up_base,
        device const bfloat  *xs,
        device bfloat        *mids,
        device const uint4   *tiles,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig  [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BN = 64u, BK = 64u, BKP = BK + 8u, TILE = BN * BKP;
    const uint4 tile = tiles[tgpig.y];
    const uint xoff_t0 = tile.x, e = tile.y, n_tile = tile.z;
    const uint row0 = tgpig.x * BN;
    if (n_tile == 0u || row0 >= args.out_rows || e < args.expert_first || e >= args.n_expert) return;

    threadgroup bfloat *Wu = (threadgroup bfloat *)shmem;
    device const char *ubase = up_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    const uint nks = args.in_dim / BK;
    const uint ar0 = (uint)tid >> 1u, ar1 = ar0 + 32u, aq = (uint)tid & 1u;
    const bool a_row0 = row0 + ar0 < args.out_rows;
    const bool a_row1 = row0 + ar1 < args.out_rows;
    device const char *urow0 = ubase + (uint64_t)min(row0 + ar0, args.out_rows - 1u) * args.row_bytes;
    device const char *urow1 = ubase + (uint64_t)min(row0 + ar1, args.out_rows - 1u) * args.row_bytes;
    const uint doff0 = ar0 * BKP + aq * 16u;
    const uint doff1 = ar1 * BKP + aq * 16u;
    core_moe_nax16_stage<WT, bfloat> st0, st1;

    const uint tn = (uint)sgitg * 32u;
    const short2 fc = ds4_core_frag_coord(tiisg);
    const uint r0 = min((uint)fc.y, n_tile - 1u);
    const uint r1 = min((uint)fc.y + 8u, n_tile - 1u);
    device const bfloat *x0 = xs + (uint64_t)(xoff_t0 + r0) * args.in_dim + fc.x;
    device const bfloat *x1 = xs + (uint64_t)(xoff_t0 + r1) * args.in_dim + fc.x;
    vec<float, 8> acc0 = 0.0f, acc1 = 0.0f;

    if (a_row0) { st0.fetch(urow0, 0u, aq); st0.store(0u, aq, Wu + doff0); }
    else for (uint i = 0; i < 16u; i++) { Wu[doff0 + i] = bfloat(0); Wu[doff0 + 32u + i] = bfloat(0); }
    if (a_row1) { st1.fetch(urow1, 0u, aq); st1.store(0u, aq, Wu + doff1); }
    else for (uint i = 0; i < 16u; i++) { Wu[doff1 + i] = bfloat(0); Wu[doff1 + 32u + i] = bfloat(0); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0; ks < nks; ks++) {
        const bool more = ks + 1u < nks;
        if (more) {
            if (a_row0) st0.fetch(urow0, ks + 1u, aq);
            if (a_row1) st1.fetch(urow1, ks + 1u, aq);
        }
        threadgroup const bfloat *ws = Wu + (ks & 1u) * TILE + (tn + (uint)fc.y) * BKP + (uint)fc.x;
        FOR_UNROLL (uint s = 0; s < 4u; s++) {
            const bfloat4 v0 = *(device const bfloat4 *)(x0 + ks * BK + s * 16u);
            const bfloat4 v1 = *(device const bfloat4 *)(x1 + ks * BK + s * 16u);
            vec<bfloat, 8> a;
            FOR_UNROLL (short c = 0; c < 4; c++) { a[c] = v0[c]; a[4 + c] = v1[c]; }
            threadgroup const bfloat *p0 = ws + s * 16u;
            threadgroup const bfloat *p1 = p0 + 16u * BKP;
            vec<bfloat, 8> b0, b1;
            FOR_UNROLL (short c = 0; c < 4; c++) {
                b0[c] = p0[c]; b0[4 + c] = p0[8u * BKP + c];
                b1[c] = p1[c]; b1[4 + c] = p1[8u * BKP + c];
            }
            ds4_core_frag_mma(acc0, acc1, a, b0, b1);
        }
        if (more) {
            threadgroup bfloat *wn = Wu + ((ks + 1u) & 1u) * TILE;
            if (a_row0) st0.store(ks + 1u, aq, wn + doff0);
            else for (uint i = 0; i < 16u; i++) { wn[doff0 + i] = bfloat(0); wn[doff0 + 32u + i] = bfloat(0); }
            if (a_row1) st1.store(ks + 1u, aq, wn + doff1);
            else for (uint i = 0; i < 16u; i++) { wn[doff1 + i] = bfloat(0); wn[doff1 + 32u + i] = bfloat(0); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint c0 = row0 + tn + (uint)fc.x;
    const uint c1 = c0 + 16u;
    FOR_UNROLL (uint rp = 0; rp < 2u; rp++) {
        const uint j = (uint)fc.y + rp * 8u;
        if (j < n_tile) {
            device bfloat *out = mids + (uint64_t)(xoff_t0 + j) * args.out_rows;
            const uint base = rp * 4u;
            if (c0 < args.out_rows) {
                bfloat4 v;
                FOR_UNROLL (uint c = 0; c < 4u; c++) {
                    float af = (float)bfloat(acc0[base + c]);
                    if (args.clamp_scale > 1.0e-6f) af = args.clamp_scale * tanh(af / args.clamp_scale);
                    const float a = fmax(af, 0.0f);
                    v[c] = bfloat(a * a);
                }
                *(device bfloat4 *)(out + c0) = v;
            }
            if (c1 < args.out_rows) {
                bfloat4 v;
                FOR_UNROLL (uint c = 0; c < 4u; c++) {
                    float af = (float)bfloat(acc1[base + c]);
                    if (args.clamp_scale > 1.0e-6f) af = args.clamp_scale * tanh(af / args.clamp_scale);
                    const float a = fmax(af, 0.0f);
                    v[c] = bfloat(a * a);
                }
                *(device bfloat4 *)(out + c1) = v;
            }
        }
    }
}

template <uint WT, typename DT>
kernel void kernel_core_moe_mm_down_nax16_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const DT      *mids,
        device float         *part,
        device const uint4   *tiles,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig  [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BN = 64u, BK = 64u, BKP = BK + 8u, TILE = BN * BKP;
    const uint4 tile = tiles[tgpig.y];
    const uint xoff_t0 = tile.x, e = tile.y, n_tile = tile.z, t0 = tile.w;
    const uint row0 = tgpig.x * BN;
    if (n_tile == 0u || row0 >= args.out_rows || e < args.expert_first || e >= args.n_expert) return;

    threadgroup DT *Wd = (threadgroup DT *)shmem;
    device const char *dbase = down_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    const uint nks = args.in_dim / BK;
    const uint ar0 = (uint)tid >> 1u, ar1 = ar0 + 32u, aq = (uint)tid & 1u;
    const bool a_row0 = row0 + ar0 < args.out_rows;
    const bool a_row1 = row0 + ar1 < args.out_rows;
    device const char *drow0 = dbase + (uint64_t)min(row0 + ar0, args.out_rows - 1u) * args.row_bytes;
    device const char *drow1 = dbase + (uint64_t)min(row0 + ar1, args.out_rows - 1u) * args.row_bytes;
    const uint doff0 = ar0 * BKP + aq * 16u;
    const uint doff1 = ar1 * BKP + aq * 16u;
    core_moe_nax16_stage<WT, DT> st0, st1;

    const uint tn = (uint)sgitg * 32u;
    const short2 fc = ds4_core_frag_coord(tiisg);
    const uint r0 = min((uint)fc.y, n_tile - 1u);
    const uint r1 = min((uint)fc.y + 8u, n_tile - 1u);
    device const DT *x0 = mids + (uint64_t)(xoff_t0 + r0) * args.in_dim + fc.x;
    device const DT *x1 = mids + (uint64_t)(xoff_t0 + r1) * args.in_dim + fc.x;
    vec<float, 8> acc0 = 0.0f, acc1 = 0.0f;

    if (a_row0) { st0.fetch(drow0, 0u, aq); st0.store(0u, aq, Wd + doff0); }
    else for (uint i = 0; i < 16u; i++) { Wd[doff0 + i] = DT(0); Wd[doff0 + 32u + i] = DT(0); }
    if (a_row1) { st1.fetch(drow1, 0u, aq); st1.store(0u, aq, Wd + doff1); }
    else for (uint i = 0; i < 16u; i++) { Wd[doff1 + i] = DT(0); Wd[doff1 + 32u + i] = DT(0); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0; ks < nks; ks++) {
        const bool more = ks + 1u < nks;
        if (more) {
            if (a_row0) st0.fetch(drow0, ks + 1u, aq);
            if (a_row1) st1.fetch(drow1, ks + 1u, aq);
        }
        threadgroup const DT *ws = Wd + (ks & 1u) * TILE + (tn + (uint)fc.y) * BKP + (uint)fc.x;
        FOR_UNROLL (uint s = 0; s < 4u; s++) {
            const vec<DT, 4> v0 = *(device const vec<DT, 4> *)(x0 + ks * BK + s * 16u);
            const vec<DT, 4> v1 = *(device const vec<DT, 4> *)(x1 + ks * BK + s * 16u);
            vec<DT, 8> a;
            FOR_UNROLL (short c = 0; c < 4; c++) { a[c] = v0[c]; a[4 + c] = v1[c]; }
            threadgroup const DT *p0 = ws + s * 16u;
            threadgroup const DT *p1 = p0 + 16u * BKP;
            vec<DT, 8> b0, b1;
            FOR_UNROLL (short c = 0; c < 4; c++) {
                b0[c] = p0[c]; b0[4 + c] = p0[8u * BKP + c];
                b1[c] = p1[c]; b1[4 + c] = p1[8u * BKP + c];
            }
            ds4_core_frag_mma(acc0, acc1, a, b0, b1);
        }
        if (more) {
            threadgroup DT *wn = Wd + ((ks + 1u) & 1u) * TILE;
            if (a_row0) st0.store(ks + 1u, aq, wn + doff0);
            else for (uint i = 0; i < 16u; i++) { wn[doff0 + i] = DT(0); wn[doff0 + 32u + i] = DT(0); }
            if (a_row1) st1.store(ks + 1u, aq, wn + doff1);
            else for (uint i = 0; i < 16u; i++) { wn[doff1 + i] = DT(0); wn[doff1 + 32u + i] = DT(0); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint c0 = row0 + tn + (uint)fc.x;
    const uint c1 = c0 + 16u;
    FOR_UNROLL (uint rp = 0; rp < 2u; rp++) {
        const uint j = (uint)fc.y + rp * 8u;
        if (j < n_tile) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device float *out = part + ((uint64_t)t * args.n_out + slot) * args.out_rows;
            const uint base = rp * 4u;
            if (c0 < args.out_rows)
                *(device float4 *)(out + c0) = float4(acc0[base], acc0[base + 1], acc0[base + 2], acc0[base + 3]);
            if (c1 < args.out_rows)
                *(device float4 *)(out + c1) = float4(acc1[base], acc1[base + 1], acc1[base + 2], acc1[base + 3]);
        }
    }
}

#define CORE_MOE_NAX16_MID_SIG constant ds4_core_args_moe_mm &, device const char *, device const char *, device const int32_t *, device const half *, device float *, device half *, device half *, device const uint4 *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_NAX16_UP_RELU2_SIG constant ds4_core_args_moe_mm &, device const char *, device const bfloat *, device bfloat *, device const uint4 *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_NAX16_DOWN_HALF_SIG constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const half *, device float *, device const uint4 *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_NAX16_DOWN_BF16_SIG constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const bfloat *, device float *, device const uint4 *, threadgroup char *, uint3, ushort, ushort, ushort

template [[host_name("kernel_core_moe_mm_mid_nax16_q4k")]] kernel void kernel_core_moe_mm_mid_nax16_t<false, 12>(CORE_MOE_NAX16_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_nax16_mxfp4")]] kernel void kernel_core_moe_mm_mid_nax16_t<false, 39>(CORE_MOE_NAX16_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_nax16_iq2")]] kernel void kernel_core_moe_mm_mid_nax16_t<false, 16>(CORE_MOE_NAX16_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_nax16_q2k")]] kernel void kernel_core_moe_mm_mid_nax16_t<false, 10>(CORE_MOE_NAX16_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_nax16_q8_0")]] kernel void kernel_core_moe_mm_mid_nax16_t<false, 8>(CORE_MOE_NAX16_MID_SIG);

template [[host_name("kernel_core_moe_mm_mid_nax16_all_q4k")]] kernel void kernel_core_moe_mm_mid_nax16_t<true, 12>(CORE_MOE_NAX16_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_nax16_all_mxfp4")]] kernel void kernel_core_moe_mm_mid_nax16_t<true, 39>(CORE_MOE_NAX16_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_nax16_all_iq2")]] kernel void kernel_core_moe_mm_mid_nax16_t<true, 16>(CORE_MOE_NAX16_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_nax16_all_q2k")]] kernel void kernel_core_moe_mm_mid_nax16_t<true, 10>(CORE_MOE_NAX16_MID_SIG);
template [[host_name("kernel_core_moe_mm_mid_nax16_all_q8_0")]] kernel void kernel_core_moe_mm_mid_nax16_t<true, 8>(CORE_MOE_NAX16_MID_SIG);

template [[host_name("kernel_core_moe_mm_up_relu2_nax16_bf16_iq2")]] kernel void kernel_core_moe_mm_up_relu2_nax16_bf16_t<16>(CORE_MOE_NAX16_UP_RELU2_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_nax16_bf16_q2k")]] kernel void kernel_core_moe_mm_up_relu2_nax16_bf16_t<10>(CORE_MOE_NAX16_UP_RELU2_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_nax16_bf16_mxfp4")]] kernel void kernel_core_moe_mm_up_relu2_nax16_bf16_t<39>(CORE_MOE_NAX16_UP_RELU2_SIG);

template [[host_name("kernel_core_moe_mm_down_nax16_q4k")]] kernel void kernel_core_moe_mm_down_nax16_t<12, half>(CORE_MOE_NAX16_DOWN_HALF_SIG);
template [[host_name("kernel_core_moe_mm_down_nax16_mxfp4")]] kernel void kernel_core_moe_mm_down_nax16_t<39, half>(CORE_MOE_NAX16_DOWN_HALF_SIG);
template [[host_name("kernel_core_moe_mm_down_nax16_iq2")]] kernel void kernel_core_moe_mm_down_nax16_t<16, half>(CORE_MOE_NAX16_DOWN_HALF_SIG);
template [[host_name("kernel_core_moe_mm_down_nax16_q2k")]] kernel void kernel_core_moe_mm_down_nax16_t<10, half>(CORE_MOE_NAX16_DOWN_HALF_SIG);
template [[host_name("kernel_core_moe_mm_down_nax16_q8_0")]] kernel void kernel_core_moe_mm_down_nax16_t<8, half>(CORE_MOE_NAX16_DOWN_HALF_SIG);

template [[host_name("kernel_core_moe_mm_down_nax16_bf16_iq2")]] kernel void kernel_core_moe_mm_down_nax16_t<16, bfloat>(CORE_MOE_NAX16_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_nax16_bf16_q2k")]] kernel void kernel_core_moe_mm_down_nax16_t<10, bfloat>(CORE_MOE_NAX16_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_nax16_bf16_mxfp4")]] kernel void kernel_core_moe_mm_down_nax16_t<39, bfloat>(CORE_MOE_NAX16_DOWN_BF16_SIG);

#undef CORE_MOE_NAX16_MID_SIG
#undef CORE_MOE_NAX16_UP_RELU2_SIG
#undef CORE_MOE_NAX16_DOWN_HALF_SIG
#undef CORE_MOE_NAX16_DOWN_BF16_SIG
#undef CORE_MOE_NAXSG_DOWN_BF16_SIG
#undef CORE_MOE_NAXSG_UP_RELU2_BF16_SIG
#undef CORE_QUANT_MM_BF16_SIG
#undef CORE_MOE_NAX_MID_SIG_HALF
#undef CORE_MOE_NAX_MID_SIG_FLOAT
#undef CORE_MOE_NAX_DOWN_SIG_HALF
#undef CORE_MOE_NAX_DOWN_SIG_FLOAT
#endif

template <uint WT> struct core_moe_m3_fetch_state;

template <> struct core_moe_m3_fetch_state<16u> {
    ushort d_bits;
    uint4 q;
    inline void fetch(device const char *row, uint ks, uint aq) thread {
        (void)aq;
        core_moe_iq2_fetch(row, ks, d_bits, q);
    }
    inline void store_half(uint ks, uint aq, uint hk, threadgroup float *dst) const thread {
        (void)ks;
        core_moe_iq2_store16_f32_half(d_bits, q, aq, hk, dst);
    }
};

template <> struct core_moe_m3_fetch_state<10u> {
    uint4 hdr;
    uint dm_bits;
    uint4 q;
    inline void fetch(device const char *row, uint ks, uint aq) thread {
        core_moe_q2k_fetch(row, ks, aq, hdr, dm_bits, q);
    }
    inline void store_half(uint ks, uint aq, uint hk, threadgroup float *dst) const thread {
        core_moe_q2k_store16_f32_half(ks, aq, hdr, dm_bits, q, hk, dst);
    }
};

template <> struct core_moe_m3_fetch_state<39u> {
    uchar e0, e1;
    uint4 q0, q1;
    inline void fetch(device const char *row, uint ks, uint aq) thread {
        (void)aq;
        device const uchar *b0 = (device const uchar *)(row + (uint64_t)ks * 34u);
        device const uchar *b1 = b0 + 17u;
        e0 = b0[0];
        e1 = b1[0];
        q0 = uint4(
            (uint)b0[1] | ((uint)b0[2] << 8) | ((uint)b0[3] << 16) | ((uint)b0[4] << 24),
            (uint)b0[5] | ((uint)b0[6] << 8) | ((uint)b0[7] << 16) | ((uint)b0[8] << 24),
            (uint)b0[9] | ((uint)b0[10] << 8) | ((uint)b0[11] << 16) | ((uint)b0[12] << 24),
            (uint)b0[13] | ((uint)b0[14] << 8) | ((uint)b0[15] << 16) | ((uint)b0[16] << 24));
        q1 = uint4(
            (uint)b1[1] | ((uint)b1[2] << 8) | ((uint)b1[3] << 16) | ((uint)b1[4] << 24),
            (uint)b1[5] | ((uint)b1[6] << 8) | ((uint)b1[7] << 16) | ((uint)b1[8] << 24),
            (uint)b1[9] | ((uint)b1[10] << 8) | ((uint)b1[11] << 16) | ((uint)b1[12] << 24),
            (uint)b1[13] | ((uint)b1[14] << 8) | ((uint)b1[15] << 16) | ((uint)b1[16] << 24));
    }
    inline void store_half(uint ks, uint aq, uint hk, threadgroup float *dst) const thread {
        (void)ks;
        const float d = ds4_metal_e8m0_to_f32(hk == 0u ? e0 : e1);
        const uint4 q = hk == 0u ? q0 : q1;
        threadgroup float4 *o = (threadgroup float4 *)dst;
#pragma unroll
        for (uint p = 0u; p < 4u; p++) {
            const uint w = q[p];
            float4 v;
#pragma unroll
            for (uint i = 0u; i < 4u; i++) {
                const uint byte = (w >> (8u * i)) & 0xFFu;
                v[i] = d * ds4_metal_mxfp4_values[aq ? (byte >> 4) : (byte & 0xfu)];
            }
            o[p] = float4(bfloat4(v));
        }
    }
};

template <uint WT>
kernel void kernel_core_moe_mm_up_relu2_m3_bf16_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *up_base,
        device const int32_t *counts,
        device bfloat        *xs,
        device bfloat        *mids,
        device const uint32_t *offs,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 32u, BN = 64u, BK = 64u, BKP = 36u;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + BN - 1u) / BN; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = args.expert_first + tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (tile0 * BM >= count) return;
    threadgroup float *Wf = (threadgroup float *)shmem;
    threadgroup float *Xf = Wf + BN * BKP;
    device const char *ubase = up_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    const uint row0 = rb * BN;
    const uint nks = args.in_dim / BK;
    const uint ar = (uint)tid >> 1u, aq = (uint)tid & 1u;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *urow = ubase + (uint64_t)min(row0 + ar, args.out_rows - 1u) * args.row_bytes;
    const uint doff = ar * BKP + aq * 16u;
    const uint xl_row = (uint)tid >> 2u, xl_c8 = ((uint)tid & 3u) * 8u;
    const uint tn = (uint)sgitg * 16u;
    const uint xoff = offs[e];
    const uint sr = (uint)tiisg >> 2u, sc4 = ((uint)tiisg & 3u) * 4u;
    for (uint tile = tile0; tile * BM < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * BM;
        const uint n_tile = min(BM, count - t0);
        const uint m_tiles = (n_tile + 7u) >> 3u;
        const bool x_valid = xl_row < n_tile;
        device const bfloat *xrow = xs + (uint64_t)(xoff + t0 + min(xl_row, n_tile - 1u)) * args.in_dim;
        simdgroup_float8x8 acc[4][2];
#pragma unroll
        for (uint m = 0u; m < 4u; m++) {
            acc[m][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            acc[m][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        core_moe_m3_fetch_state<WT> st;
        if (a_row) st.fetch(urow, 0u, aq);
        bfloat4 xa = x_valid ? *(device const bfloat4 *)(xrow + xl_c8) : bfloat4(0);
        bfloat4 xb = x_valid ? *(device const bfloat4 *)(xrow + xl_c8 + 4u) : bfloat4(0);
        if (a_row) st.store_half(0u, aq, 0u, Wf + doff);
        else {
            threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
            z[0] = float4(0.0f); z[1] = float4(0.0f); z[2] = float4(0.0f); z[3] = float4(0.0f);
        }
        *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
        *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < nks; ks++) {
#pragma unroll
            for (uint hk = 0u; hk < 2u; hk++) {
                const bool has_next = (hk == 0u) || (ks + 1u < nks);
                if (has_next) {
                    const uint kn = ks * BK + hk * 32u + 32u;
                    xa = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8) : bfloat4(0);
                    xb = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8 + 4u) : bfloat4(0);
                    if (hk == 1u && a_row) st.fetch(urow, ks + 1u, aq);
                }
#pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 mb0, mb1;
                    simdgroup_load(mb0, Wf + tn * BKP + kk, BKP, ulong2(0, 0), true);
                    simdgroup_load(mb1, Wf + (tn + 8u) * BKP + kk, BKP, ulong2(0, 0), true);
#pragma unroll
                    for (uint m = 0u; m < 4u; m++) {
                        if (m < m_tiles) {
                            simdgroup_float8x8 ma;
                            simdgroup_load(ma, Xf + (m * 8u) * BKP + kk, BKP, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(acc[m][0], ma, mb0, acc[m][0]);
                            simdgroup_multiply_accumulate(acc[m][1], ma, mb1, acc[m][1]);
                        }
                    }
                }
                if (has_next) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (a_row) st.store_half(hk == 0u ? ks : ks + 1u, aq, hk ^ 1u, Wf + doff);
                    else {
                        threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
                        z[0] = float4(0.0f); z[1] = float4(0.0f); z[2] = float4(0.0f); z[3] = float4(0.0f);
                    }
                    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
                    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *Cs = (threadgroup float *)shmem + (uint)sgitg * 128u;
#pragma unroll
        for (uint m = 0u; m < 4u; m++) {
            if (m < m_tiles) {
                simdgroup_store(acc[m][0], Cs, 16u, ulong2(0, 0), false);
                simdgroup_store(acc[m][1], Cs + 8u, 16u, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint live = min(8u, n_tile - m * 8u);
                if (sr < live && row0 + tn + sc4 < args.out_rows) {
                    const float4 fv = *(threadgroup const float4 *)(Cs + sr * 16u + sc4);
                    float4 af = float4(bfloat4(fv));
                    if (args.clamp_scale > 1.0e-6f) af = args.clamp_scale * tanh(af / args.clamp_scale);
                    af = fmax(af, float4(0.0f));
                    *(device bfloat4 *)(mids + (uint64_t)(xoff + t0 + m * 8u + sr) * args.out_rows + row0 + tn + sc4) = bfloat4(af * af);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint WT>
kernel void kernel_core_moe_mm_down_m3_bf16_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device bfloat        *mids,
        device float         *part,
        device const uint32_t *offs,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 32u, BN = 64u, BK = 64u, BKP = 36u;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + BN - 1u) / BN; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = args.expert_first + tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (tile0 * BM >= count) return;
    threadgroup float *Wf = (threadgroup float *)shmem;
    threadgroup float *Xf = Wf + BN * BKP;
    device const char *dbase = down_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * BN;
    const uint nks = args.in_dim / BK;
    const uint ar = (uint)tid >> 1u, aq = (uint)tid & 1u;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *drow = dbase + (uint64_t)min(row0 + ar, args.out_rows - 1u) * args.row_bytes;
    const uint doff = ar * BKP + aq * 16u;
    const uint xl_row = (uint)tid >> 2u, xl_c8 = ((uint)tid & 3u) * 8u;
    const uint tn = (uint)sgitg * 16u;
    const uint xoff = offs[e];
    const uint sr = (uint)tiisg >> 2u, sc4 = ((uint)tiisg & 3u) * 4u;
    for (uint tile = tile0; tile * BM < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * BM;
        const uint n_tile = min(BM, count - t0);
        const uint m_tiles = (n_tile + 7u) >> 3u;
        const bool x_valid = xl_row < n_tile;
        device const bfloat *xrow = mids + (uint64_t)(xoff + t0 + min(xl_row, n_tile - 1u)) * args.in_dim;
        simdgroup_float8x8 acc[4][2];
#pragma unroll
        for (uint m = 0u; m < 4u; m++) {
            acc[m][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            acc[m][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        core_moe_m3_fetch_state<WT> st;
        if (a_row) st.fetch(drow, 0u, aq);
        bfloat4 xa = x_valid ? *(device const bfloat4 *)(xrow + xl_c8) : bfloat4(0);
        bfloat4 xb = x_valid ? *(device const bfloat4 *)(xrow + xl_c8 + 4u) : bfloat4(0);
        if (a_row) st.store_half(0u, aq, 0u, Wf + doff);
        else {
            threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
            z[0] = float4(0.0f); z[1] = float4(0.0f); z[2] = float4(0.0f); z[3] = float4(0.0f);
        }
        *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
        *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < nks; ks++) {
#pragma unroll
            for (uint hk = 0u; hk < 2u; hk++) {
                const bool has_next = (hk == 0u) || (ks + 1u < nks);
                if (has_next) {
                    const uint kn = ks * BK + hk * 32u + 32u;
                    xa = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8) : bfloat4(0);
                    xb = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8 + 4u) : bfloat4(0);
                    if (hk == 1u && a_row) st.fetch(drow, ks + 1u, aq);
                }
#pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 mb0, mb1;
                    simdgroup_load(mb0, Wf + tn * BKP + kk, BKP, ulong2(0, 0), true);
                    simdgroup_load(mb1, Wf + (tn + 8u) * BKP + kk, BKP, ulong2(0, 0), true);
#pragma unroll
                    for (uint m = 0u; m < 4u; m++) {
                        if (m < m_tiles) {
                            simdgroup_float8x8 ma;
                            simdgroup_load(ma, Xf + (m * 8u) * BKP + kk, BKP, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(acc[m][0], ma, mb0, acc[m][0]);
                            simdgroup_multiply_accumulate(acc[m][1], ma, mb1, acc[m][1]);
                        }
                    }
                }
                if (has_next) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (a_row) st.store_half(hk == 0u ? ks : ks + 1u, aq, hk ^ 1u, Wf + doff);
                    else {
                        threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
                        z[0] = float4(0.0f); z[1] = float4(0.0f); z[2] = float4(0.0f); z[3] = float4(0.0f);
                    }
                    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
                    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *Cs = (threadgroup float *)shmem + (uint)sgitg * 128u;
#pragma unroll
        for (uint m = 0u; m < 4u; m++) {
            if (m < m_tiles) {
                simdgroup_store(acc[m][0], Cs, 16u, ulong2(0, 0), false);
                simdgroup_store(acc[m][1], Cs + 8u, 16u, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint live = min(8u, n_tile - m * 8u);
                if (sr < live && row0 + tn + sc4 < args.out_rows) {
                    const int pair = list[t0 + m * 8u + sr];
                    const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                    *(device float4 *)(part + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0 + tn + sc4) =
                        *(threadgroup const float4 *)(Cs + sr * 16u + sc4);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint WT>
kernel void kernel_core_quant_mm_bf16_m3_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *w_base,
        device bfloat        *x_bf,
        device float         *out_buf,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 32u, BN = 64u, BK = 64u, BKP = 36u;
    const uint row0 = tgpig.x * BN;
    const uint t0 = tgpig.y * BM;
    if (row0 >= args.out_rows || t0 >= args.n_tokens) return;
    const uint n_tile = min(BM, args.n_tokens - t0);
    const uint m_tiles = (n_tile + 7u) >> 3u;
    threadgroup float *Wf = (threadgroup float *)shmem;
    threadgroup float *Xf = Wf + BN * BKP;
    const uint nks = args.in_dim / BK;
    const uint ar = (uint)tid >> 1u, aq = (uint)tid & 1u;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *drow = w_base + (uint64_t)min(row0 + ar, args.out_rows - 1u) * args.row_bytes;
    const uint doff = ar * BKP + aq * 16u;
    const uint xl_row = (uint)tid >> 2u, xl_c8 = ((uint)tid & 3u) * 8u;
    const bool x_valid = xl_row < n_tile;
    device const bfloat *xrow = x_bf + (uint64_t)(t0 + min(xl_row, n_tile - 1u)) * args.in_dim;
    const uint tn = (uint)sgitg * 16u;
    const uint sr = (uint)tiisg >> 2u, sc4 = ((uint)tiisg & 3u) * 4u;
    simdgroup_float8x8 acc[4][2];
#pragma unroll
    for (uint m = 0u; m < 4u; m++) {
        acc[m][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        acc[m][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    core_moe_m3_fetch_state<WT> st;
    if (a_row) st.fetch(drow, 0u, aq);
    bfloat4 xa = x_valid ? *(device const bfloat4 *)(xrow + xl_c8) : bfloat4(0);
    bfloat4 xb = x_valid ? *(device const bfloat4 *)(xrow + xl_c8 + 4u) : bfloat4(0);
    if (a_row) st.store_half(0u, aq, 0u, Wf + doff);
    else {
        threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
        z[0] = float4(0.0f); z[1] = float4(0.0f); z[2] = float4(0.0f); z[3] = float4(0.0f);
    }
    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ks = 0u; ks < nks; ks++) {
#pragma unroll
        for (uint hk = 0u; hk < 2u; hk++) {
            const bool has_next = (hk == 0u) || (ks + 1u < nks);
            if (has_next) {
                const uint kn = ks * BK + hk * 32u + 32u;
                xa = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8) : bfloat4(0);
                xb = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8 + 4u) : bfloat4(0);
                if (hk == 1u && a_row) st.fetch(drow, ks + 1u, aq);
            }
#pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 mb0, mb1;
                simdgroup_load(mb0, Wf + tn * BKP + kk, BKP, ulong2(0, 0), true);
                simdgroup_load(mb1, Wf + (tn + 8u) * BKP + kk, BKP, ulong2(0, 0), true);
#pragma unroll
                for (uint m = 0u; m < 4u; m++) {
                    if (m < m_tiles) {
                        simdgroup_float8x8 ma;
                        simdgroup_load(ma, Xf + (m * 8u) * BKP + kk, BKP, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(acc[m][0], ma, mb0, acc[m][0]);
                        simdgroup_multiply_accumulate(acc[m][1], ma, mb1, acc[m][1]);
                    }
                }
            }
            if (has_next) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (a_row) st.store_half(hk == 0u ? ks : ks + 1u, aq, hk ^ 1u, Wf + doff);
                else {
                    threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
                    z[0] = float4(0.0f); z[1] = float4(0.0f); z[2] = float4(0.0f); z[3] = float4(0.0f);
                }
                *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
                *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint out_stride = args.n_out;
    const uint out_col0 = args.n_slots;
    threadgroup float *Cs = (threadgroup float *)shmem + (uint)sgitg * 128u;
#pragma unroll
    for (uint m = 0u; m < 4u; m++) {
        if (m < m_tiles) {
            simdgroup_store(acc[m][0], Cs, 16u, ulong2(0, 0), false);
            simdgroup_store(acc[m][1], Cs + 8u, 16u, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint live = min(8u, n_tile - m * 8u);
            if (sr < live && row0 + tn + sc4 < args.out_rows) {
                *(device float4 *)(out_buf + (uint64_t)(t0 + m * 8u + sr) * out_stride + out_col0 + row0 + tn + sc4) =
                    *(threadgroup const float4 *)(Cs + sr * 16u + sc4);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint WT> struct core_moe_m3_fetch_state64;

template <> struct core_moe_m3_fetch_state64<16u> {
    ushort d_bits;
    uint4 q;
    inline void fetch(device const char *row, uint ks, uint sub) thread {
        (void)sub;
        core_moe_iq2_fetch(row, ks, d_bits, q);
    }
    inline void store_half(uint ks, uint sub, uint hk, threadgroup float *dst) const thread {
        (void)ks;
        const float d = (float)as_type<half>(d_bits);
        const uint ag = hk == 0u ? q.x : q.z;
        const uint auxs = hk == 0u ? q.y : q.w;
        const float dl = d * (0.5f + (float)(auxs >> 28)) * 0.25f;
        const ulong g = ds4_metal_iq2xxs_grid[(ag >> (8u * sub)) & 0xFFu];
        const uint signs = ds4_metal_ksigns_iq2xs[(auxs >> (7u * sub)) & 127u];
        float4 v0, v1;
#pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            v0[i] = dl * (float)((g >> (8u * i)) & 0xFFu) * ((signs >> i) & 1u ? -1.0f : 1.0f);
            v1[i] = dl * (float)((g >> (8u * (i + 4u))) & 0xFFu) * ((signs >> (i + 4u)) & 1u ? -1.0f : 1.0f);
        }
        threadgroup float4 *o = (threadgroup float4 *)dst;
        o[0] = float4(bfloat4(v0));
        o[1] = float4(bfloat4(v1));
    }
};

template <> struct core_moe_m3_fetch_state64<10u> {
    uint4 hdr;
    uint dm_bits;
    uint2 q;
    inline void fetch(device const char *row, uint ks, uint sub) thread {
        const uint j = ks & 3u;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(ks >> 2) * 84u);
        if (j == 0u) {
            device const uint *sp = (device const uint *)blk;
            hdr = uint4(sp[0], sp[1], sp[2], sp[3]);
            dm_bits = *(device const uint *)(blk + 80u);
        }
        if ((j & 1u) == 0u) {
            device const uint *qp = (device const uint *)(blk + 16u + 32u * (j >> 1) + 16u * (sub >> 1) + 8u * (sub & 1u));
            q = uint2(qp[0], qp[1]);
        }
    }
    inline void store_half(uint ks, uint sub, uint hk, threadgroup float *dst) const thread {
        const uint j = ks & 3u;
        const uint aq = sub >> 1u;
        const float d = (float)as_type<half>((ushort)(dm_bits & 0xFFFFu));
        const float dmin = (float)as_type<half>((ushort)(dm_bits >> 16));
        const uint scw = hdr[j];
        const uint s = (scw >> (8u * (hk * 2u + aq))) & 0xFFu;
        const float ds = d * (float)(s & 0xFu), dm = dmin * (float)(s >> 4);
        const uint sh = (j & 1u) * 4u + hk * 2u;
        const uint v0 = q.x, v1 = q.y;
        threadgroup float4 *o = (threadgroup float4 *)dst;
        o[0] = float4(bfloat4(float4(
            ds * (float)((v0 >> (0u + sh)) & 3u) - dm,
            ds * (float)((v0 >> (8u + sh)) & 3u) - dm,
            ds * (float)((v0 >> (16u + sh)) & 3u) - dm,
            ds * (float)((v0 >> (24u + sh)) & 3u) - dm)));
        o[1] = float4(bfloat4(float4(
            ds * (float)((v1 >> (0u + sh)) & 3u) - dm,
            ds * (float)((v1 >> (8u + sh)) & 3u) - dm,
            ds * (float)((v1 >> (16u + sh)) & 3u) - dm,
            ds * (float)((v1 >> (24u + sh)) & 3u) - dm)));
    }
};

template <> struct core_moe_m3_fetch_state64<39u> {
    uchar e0, e1;
    uint2 q0, q1;
    inline void fetch(device const char *row, uint ks, uint sub) thread {
        device const uchar *b0 = (device const uchar *)(row + (uint64_t)ks * 34u);
        device const uchar *b1 = b0 + 17u;
        const uint off = 1u + 8u * (sub & 1u);
        e0 = b0[0];
        e1 = b1[0];
        q0 = uint2(
            (uint)b0[off + 0u] | ((uint)b0[off + 1u] << 8) | ((uint)b0[off + 2u] << 16) | ((uint)b0[off + 3u] << 24),
            (uint)b0[off + 4u] | ((uint)b0[off + 5u] << 8) | ((uint)b0[off + 6u] << 16) | ((uint)b0[off + 7u] << 24));
        q1 = uint2(
            (uint)b1[off + 0u] | ((uint)b1[off + 1u] << 8) | ((uint)b1[off + 2u] << 16) | ((uint)b1[off + 3u] << 24),
            (uint)b1[off + 4u] | ((uint)b1[off + 5u] << 8) | ((uint)b1[off + 6u] << 16) | ((uint)b1[off + 7u] << 24));
    }
    inline void store_half(uint ks, uint sub, uint hk, threadgroup float *dst) const thread {
        (void)ks;
        const uint aq = sub >> 1u;
        const float d = ds4_metal_e8m0_to_f32(hk == 0u ? e0 : e1);
        const uint2 q = hk == 0u ? q0 : q1;
        threadgroup float4 *o = (threadgroup float4 *)dst;
#pragma unroll
        for (uint p = 0u; p < 2u; p++) {
            const uint w = q[p];
            float4 v;
#pragma unroll
            for (uint i = 0u; i < 4u; i++) {
                const uint byte = (w >> (8u * i)) & 0xFFu;
                v[i] = d * ds4_metal_mxfp4_values[aq ? (byte >> 4) : (byte & 0xfu)];
            }
            o[p] = float4(bfloat4(v));
        }
    }
};

template <uint WT>
kernel void kernel_core_moe_mm_up_relu2_m3_bf16_bm64_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *up_base,
        device const int32_t *counts,
        device bfloat        *xs,
        device bfloat        *mids,
        device const uint32_t *offs,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 64u, BN = 64u, BK = 64u, BKP = 36u;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + BN - 1u) / BN; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = args.expert_first + tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (tile0 * BM >= count) return;
    threadgroup float *Wf = (threadgroup float *)shmem;
    threadgroup float *Xf = Wf + BN * BKP;
    device const char *ubase = up_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    const uint row0 = rb * BN;
    const uint nks = args.in_dim / BK;
    const uint ar = (uint)tid >> 2u, sub = (uint)tid & 3u;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *urow = ubase + (uint64_t)min(row0 + ar, args.out_rows - 1u) * args.row_bytes;
    const uint doff = ar * BKP + sub * 8u;
    const uint xl_row = ar, xl_c8 = sub * 8u;
    const uint m_base = ((uint)sgitg >> 2u) * 32u;
    const uint tn = ((uint)sgitg & 3u) * 16u;
    const uint xoff = offs[e];
    const uint sr = (uint)tiisg >> 2u, sc4 = ((uint)tiisg & 3u) * 4u;
    for (uint tile = tile0; tile * BM < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * BM;
        const uint n_tile = min(BM, count - t0);
        const uint sg_rows = n_tile > m_base ? min(32u, n_tile - m_base) : 0u;
        const uint m_tiles = (sg_rows + 7u) >> 3u;
        const bool x_valid = xl_row < n_tile;
        device const bfloat *xrow = xs + (uint64_t)(xoff + t0 + min(xl_row, n_tile - 1u)) * args.in_dim;
        simdgroup_float8x8 acc[4][2];
#pragma unroll
        for (uint m = 0u; m < 4u; m++) {
            acc[m][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            acc[m][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        core_moe_m3_fetch_state64<WT> st;
        if (a_row) st.fetch(urow, 0u, sub);
        bfloat4 xa = x_valid ? *(device const bfloat4 *)(xrow + xl_c8) : bfloat4(0);
        bfloat4 xb = x_valid ? *(device const bfloat4 *)(xrow + xl_c8 + 4u) : bfloat4(0);
        if (a_row) st.store_half(0u, sub, 0u, Wf + doff);
        else {
            threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
            z[0] = float4(0.0f); z[1] = float4(0.0f);
        }
        *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
        *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < nks; ks++) {
#pragma unroll
            for (uint hk = 0u; hk < 2u; hk++) {
                const bool has_next = (hk == 0u) || (ks + 1u < nks);
                if (has_next) {
                    const uint kn = ks * BK + hk * 32u + 32u;
                    xa = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8) : bfloat4(0);
                    xb = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8 + 4u) : bfloat4(0);
                    if (hk == 1u && a_row) st.fetch(urow, ks + 1u, sub);
                }
                if (sg_rows != 0u) {
#pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_float8x8 mb0, mb1;
                        simdgroup_load(mb0, Wf + tn * BKP + kk, BKP, ulong2(0, 0), true);
                        simdgroup_load(mb1, Wf + (tn + 8u) * BKP + kk, BKP, ulong2(0, 0), true);
#pragma unroll
                        for (uint m = 0u; m < 4u; m++) {
                            simdgroup_float8x8 ma;
                            simdgroup_load(ma, Xf + (m_base + m * 8u) * BKP + kk, BKP, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(acc[m][0], ma, mb0, acc[m][0]);
                            simdgroup_multiply_accumulate(acc[m][1], ma, mb1, acc[m][1]);
                        }
                    }
                }
                if (has_next) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (a_row) st.store_half(hk == 0u ? ks : ks + 1u, sub, hk ^ 1u, Wf + doff);
                    else {
                        threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
                        z[0] = float4(0.0f); z[1] = float4(0.0f);
                    }
                    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
                    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *Cs = (threadgroup float *)shmem + (uint)sgitg * 128u;
#pragma unroll
        for (uint m = 0u; m < 4u; m++) {
            if (m < m_tiles) {
                simdgroup_store(acc[m][0], Cs, 16u, ulong2(0, 0), false);
                simdgroup_store(acc[m][1], Cs + 8u, 16u, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint live = min(8u, sg_rows - m * 8u);
                if (sr < live && row0 + tn + sc4 < args.out_rows) {
                    const float4 fv = *(threadgroup const float4 *)(Cs + sr * 16u + sc4);
                    float4 af = float4(bfloat4(fv));
                    if (args.clamp_scale > 1.0e-6f) af = args.clamp_scale * tanh(af / args.clamp_scale);
                    af = fmax(af, float4(0.0f));
                    *(device bfloat4 *)(mids + (uint64_t)(xoff + t0 + m_base + m * 8u + sr) * args.out_rows + row0 + tn + sc4) = bfloat4(af * af);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint WT>
kernel void kernel_core_moe_mm_down_m3_bf16_bm64_t(
        constant ds4_core_args_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device bfloat        *mids,
        device float         *part,
        device const uint32_t *offs,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 64u, BN = 64u, BK = 64u, BKP = 36u;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + BN - 1u) / BN; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = args.expert_first + tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (tile0 * BM >= count) return;
    threadgroup float *Wf = (threadgroup float *)shmem;
    threadgroup float *Xf = Wf + BN * BKP;
    device const char *dbase = down_base + (uint64_t)(e - args.expert_first) * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * BN;
    const uint nks = args.in_dim / BK;
    const uint ar = (uint)tid >> 2u, sub = (uint)tid & 3u;
    const bool a_row = row0 + ar < args.out_rows;
    device const char *drow = dbase + (uint64_t)min(row0 + ar, args.out_rows - 1u) * args.row_bytes;
    const uint doff = ar * BKP + sub * 8u;
    const uint xl_row = ar, xl_c8 = sub * 8u;
    const uint m_base = ((uint)sgitg >> 2u) * 32u;
    const uint tn = ((uint)sgitg & 3u) * 16u;
    const uint xoff = offs[e];
    const uint sr = (uint)tiisg >> 2u, sc4 = ((uint)tiisg & 3u) * 4u;
    for (uint tile = tile0; tile * BM < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * BM;
        const uint n_tile = min(BM, count - t0);
        const uint sg_rows = n_tile > m_base ? min(32u, n_tile - m_base) : 0u;
        const uint m_tiles = (sg_rows + 7u) >> 3u;
        const bool x_valid = xl_row < n_tile;
        device const bfloat *xrow = mids + (uint64_t)(xoff + t0 + min(xl_row, n_tile - 1u)) * args.in_dim;
        simdgroup_float8x8 acc[4][2];
#pragma unroll
        for (uint m = 0u; m < 4u; m++) {
            acc[m][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            acc[m][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        core_moe_m3_fetch_state64<WT> st;
        if (a_row) st.fetch(drow, 0u, sub);
        bfloat4 xa = x_valid ? *(device const bfloat4 *)(xrow + xl_c8) : bfloat4(0);
        bfloat4 xb = x_valid ? *(device const bfloat4 *)(xrow + xl_c8 + 4u) : bfloat4(0);
        if (a_row) st.store_half(0u, sub, 0u, Wf + doff);
        else {
            threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
            z[0] = float4(0.0f); z[1] = float4(0.0f);
        }
        *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
        *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < nks; ks++) {
#pragma unroll
            for (uint hk = 0u; hk < 2u; hk++) {
                const bool has_next = (hk == 0u) || (ks + 1u < nks);
                if (has_next) {
                    const uint kn = ks * BK + hk * 32u + 32u;
                    xa = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8) : bfloat4(0);
                    xb = x_valid ? *(device const bfloat4 *)(xrow + kn + xl_c8 + 4u) : bfloat4(0);
                    if (hk == 1u && a_row) st.fetch(drow, ks + 1u, sub);
                }
                if (sg_rows != 0u) {
#pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_float8x8 mb0, mb1;
                        simdgroup_load(mb0, Wf + tn * BKP + kk, BKP, ulong2(0, 0), true);
                        simdgroup_load(mb1, Wf + (tn + 8u) * BKP + kk, BKP, ulong2(0, 0), true);
#pragma unroll
                        for (uint m = 0u; m < 4u; m++) {
                            simdgroup_float8x8 ma;
                            simdgroup_load(ma, Xf + (m_base + m * 8u) * BKP + kk, BKP, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(acc[m][0], ma, mb0, acc[m][0]);
                            simdgroup_multiply_accumulate(acc[m][1], ma, mb1, acc[m][1]);
                        }
                    }
                }
                if (has_next) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (a_row) st.store_half(hk == 0u ? ks : ks + 1u, sub, hk ^ 1u, Wf + doff);
                    else {
                        threadgroup float4 *z = (threadgroup float4 *)(Wf + doff);
                        z[0] = float4(0.0f); z[1] = float4(0.0f);
                    }
                    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8) = float4(xa);
                    *(threadgroup float4 *)(Xf + xl_row * BKP + xl_c8 + 4u) = float4(xb);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *Cs = (threadgroup float *)shmem + (uint)sgitg * 128u;
#pragma unroll
        for (uint m = 0u; m < 4u; m++) {
            if (m < m_tiles) {
                simdgroup_store(acc[m][0], Cs, 16u, ulong2(0, 0), false);
                simdgroup_store(acc[m][1], Cs + 8u, 16u, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint live = min(8u, sg_rows - m * 8u);
                if (sr < live && row0 + tn + sc4 < args.out_rows) {
                    const int pair = list[t0 + m_base + m * 8u + sr];
                    const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                    *(device float4 *)(part + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0 + tn + sc4) =
                        *(threadgroup const float4 *)(Cs + sr * 16u + sc4);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define CORE_MOE_M3_DOWN_BF16_SIG constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device bfloat *, device float *, device const uint32_t *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_MOE_M3_UP_RELU2_BF16_SIG constant ds4_core_args_moe_mm &, device const char *, device const int32_t *, device bfloat *, device bfloat *, device const uint32_t *, threadgroup char *, uint3, ushort, ushort, ushort
#define CORE_QUANT_MM_M3_BF16_SIG constant ds4_core_args_moe_mm &, device const char *, device bfloat *, device float *, threadgroup char *, uint2, ushort, ushort, ushort
template [[host_name("kernel_core_moe_mm_up_relu2_m3_bf16_iq2")]] kernel void kernel_core_moe_mm_up_relu2_m3_bf16_t<16u>(CORE_MOE_M3_UP_RELU2_BF16_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_m3_bf16_q2k")]] kernel void kernel_core_moe_mm_up_relu2_m3_bf16_t<10u>(CORE_MOE_M3_UP_RELU2_BF16_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_m3_bf16_mxfp4")]] kernel void kernel_core_moe_mm_up_relu2_m3_bf16_t<39u>(CORE_MOE_M3_UP_RELU2_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_m3_bf16_iq2")]] kernel void kernel_core_moe_mm_down_m3_bf16_t<16u>(CORE_MOE_M3_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_m3_bf16_q2k")]] kernel void kernel_core_moe_mm_down_m3_bf16_t<10u>(CORE_MOE_M3_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_m3_bf16_mxfp4")]] kernel void kernel_core_moe_mm_down_m3_bf16_t<39u>(CORE_MOE_M3_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_m3_bf16_bm64_iq2")]] kernel void kernel_core_moe_mm_up_relu2_m3_bf16_bm64_t<16u>(CORE_MOE_M3_UP_RELU2_BF16_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_m3_bf16_bm64_q2k")]] kernel void kernel_core_moe_mm_up_relu2_m3_bf16_bm64_t<10u>(CORE_MOE_M3_UP_RELU2_BF16_SIG);
template [[host_name("kernel_core_moe_mm_up_relu2_m3_bf16_bm64_mxfp4")]] kernel void kernel_core_moe_mm_up_relu2_m3_bf16_bm64_t<39u>(CORE_MOE_M3_UP_RELU2_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_m3_bf16_bm64_iq2")]] kernel void kernel_core_moe_mm_down_m3_bf16_bm64_t<16u>(CORE_MOE_M3_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_m3_bf16_bm64_q2k")]] kernel void kernel_core_moe_mm_down_m3_bf16_bm64_t<10u>(CORE_MOE_M3_DOWN_BF16_SIG);
template [[host_name("kernel_core_moe_mm_down_m3_bf16_bm64_mxfp4")]] kernel void kernel_core_moe_mm_down_m3_bf16_bm64_t<39u>(CORE_MOE_M3_DOWN_BF16_SIG);
template [[host_name("kernel_core_quant_mm_bf16_m3_iq2")]] kernel void kernel_core_quant_mm_bf16_m3_t<16u>(CORE_QUANT_MM_M3_BF16_SIG);
template [[host_name("kernel_core_quant_mm_bf16_m3_q2k")]] kernel void kernel_core_quant_mm_bf16_m3_t<10u>(CORE_QUANT_MM_M3_BF16_SIG);
template [[host_name("kernel_core_quant_mm_bf16_m3_mxfp4")]] kernel void kernel_core_quant_mm_bf16_m3_t<39u>(CORE_QUANT_MM_M3_BF16_SIG);
#undef CORE_MOE_M3_DOWN_BF16_SIG
#undef CORE_MOE_M3_UP_RELU2_BF16_SIG
#undef CORE_QUANT_MM_M3_BF16_SIG

kernel void kernel_core_moe_swiglu_weight(
        constant ds4_metal_core_moe_swiglu_weight_args &args,
        device char *gate,
        device char *up,
        device char *mid,
        device const char *weights,
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint ntg [[threads_per_threadgroup]]) {
    if (row >= args.rows) return;

    device float *gate_row = (device float *)(gate + (uint64_t)row * args.gate_row_stride);
    device float *up_row   = (device float *)(up   + (uint64_t)row * args.up_row_stride);
    device float *mid_row  = (device float *)(mid  + (uint64_t)row * args.mid_row_stride);
    device const float *w  = (device const float *)(weights + (uint64_t)row * args.weight_stride);
    const float route_weight = w[0];
    const float c = args.clamp_value;

    for (uint i = tid; i < args.width; i += ntg) {
        float g = gate_row[i];
        float u = up_row[i];
        if (c > 1.0e-6f) {
            g = min(g, c);
            u = clamp(u, -c, c);
            if (args.write_clamped != 0) {
                gate_row[i] = g;
                up_row[i] = u;
            }
        }
        const float silu = g / (1.0f + exp(-g));
        mid_row[i] = silu * u * route_weight;
    }
}

kernel void kernel_core_moe_sum8_f32(
        constant ds4_metal_core_moe_sum6_args &args,
        device const char *src,
        device       char *dst,
        uint2 tgpig[[threadgroup_position_in_grid]],
        uint2 tgpg[[threadgroups_per_grid]],
        uint2 tid2[[thread_position_in_threadgroup]],
        uint2 ntg2[[threads_per_threadgroup]]) {
    const uint tid = tid2.x;
    const uint ntg = ntg2.x;
    const uint token = tgpig.y;
    if (token >= args.tokens) return;

    device const float *s =
        (device const float *)(src + (uint64_t)token * args.src_token_stride);
    device float *d =
        (device float *)(dst + (uint64_t)token * args.dst_token_stride);

    for (uint col = tgpig.x * ntg + tid; col < args.width; col += ntg * tgpg.x) {
        float v = s[col];
        v += s[args.width + col];
        v += s[2u * args.width + col];
        v += s[3u * args.width + col];
        v += s[4u * args.width + col];
        v += s[5u * args.width + col];
        v += s[6u * args.width + col];
        v += s[7u * args.width + col];
        d[col] = v;
    }
}

kernel void kernel_core_router_weights_one(
        device const char *probs,
        device const char *selected,
        device       char *weights,
        uint tid [[thread_position_in_grid]]) {
    if (tid >= 6) return;

    device const float *p = (device const float *)probs;
    device const int   *s = (device const int *)selected;

    float sum = 0.0f;
    for (uint i = 0; i < 6; i++) {
        sum += p[s[i]];
    }
    sum = max(sum, 6.103515625e-5f);

    device float *w = (device float *)weights;
    w[tid] = p[s[tid]] / sum * 1.5f;
}

kernel void kernel_core_router_weights_batch(
        constant float &scale,
        device const float *probs,
        device const int32_t *selected,
        device float *weights,
        threadgroup volatile float *scratch [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (tid >= 6) return;

    threadgroup volatile float *sum_scratch = scratch;
    threadgroup volatile float *denom_scratch = scratch + 32;
    threadgroup volatile float *div_scratch = scratch + 33;
    const uint out_index = row * 6u + (uint)tid;
    const int32_t expert = selected[out_index];
    const float p = probs[row * 256u + (uint)expert];

    if (sgitg == 0) {
        sum_scratch[tiisg] = 0.0f;
    }
    float sumf = 0.0f;
    sumf += p;
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        sum_scratch[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = sum_scratch[tiisg];
    sumf = simd_sum(sumf);

    if (tid == 0) {
        denom_scratch[0] = clamp(sumf, 6.103515625e-5f, INFINITY);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    div_scratch[tid] = p / denom_scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    weights[out_index] = div_scratch[tid] * scale;
}

kernel void kernel_core_router_finalize_one(
        constant ds4_metal_args_core_router_select_one & args,
        device const float *probs,
        device const float *bias,
        device const int32_t *hash,
        device const int32_t *tokens,
        device int32_t *selected,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_position_in_threadgroup]]) {
    if (tid >= 256) return;

    threadgroup float *sel_scores = scratch;
    threadgroup int32_t *idx = (threadgroup int32_t *)(scratch + 256);
    const float p = probs[tid];
    sel_scores[tid] = args.has_bias ? p + bias[tid] : p;
    idx[tid] = (int32_t)tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (args.hash_mode) {
        if (tid == 0) {
            const uint token = args.use_token_buffer ? (uint)tokens[0] : args.token;
            const uint row = min(token, args.hash_rows - 1u);
            device const int32_t *src = hash + row * 6u;
            for (uint i = 0; i < 6; i++) {
                selected[i] = src[i];
            }
        }
    } else {
        for (uint k = 2; k <= 256; k <<= 1) {
            for (uint j = k >> 1; j > 0; j >>= 1) {
                const uint other = tid ^ j;
                if (other > tid) {
                    if ((tid & k) == 0) {
                        if (sel_scores[(uint)idx[tid]] < sel_scores[(uint)idx[other]]) {
                            const int32_t tmp = idx[tid];
                            idx[tid] = idx[other];
                            idx[other] = tmp;
                        }
                    } else {
                        if (sel_scores[(uint)idx[tid]] > sel_scores[(uint)idx[other]]) {
                            const int32_t tmp = idx[tid];
                            idx[tid] = idx[other];
                            idx[other] = tmp;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid < 6) {
            selected[tid] = idx[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void kernel_core_router_select_visual_batch(
        constant ds4_metal_args_core_router_select_visual & args,
        device const float *probs,
        device const float *bias,
        device const float *visual_bias,
        device const int32_t *hash,
        device const int32_t *tokens,
        device int32_t *selected,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_position_in_threadgroup]],
        uint row [[threadgroup_position_in_grid]]) {
    if (tid >= 256u || row >= args.n_tokens) return;

    const int32_t token = tokens[row];
    const bool image = token >= 0 && (uint32_t)token >= args.vocab_size;
    device int32_t *out = selected + (uint64_t)row * 6u;
    if (args.hash_mode && !image) {
        const uint hash_row = token >= 0 && (uint32_t)token < args.hash_rows
            ? (uint32_t)token : 0u;
        if (tid < 6u) out[tid] = hash[(uint64_t)hash_row * 6u + tid];
        return;
    }

    threadgroup float *scores = scratch;
    threadgroup int32_t *indices = (threadgroup int32_t *)(scratch + 256u);
    const float p = probs[(uint64_t)row * 256u + tid];
    scores[tid] = p + (image ? visual_bias[tid]
                             : (args.has_bias ? bias[tid] : 0.0f));
    indices[tid] = (int32_t)tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const uint other = tid ^ j;
            if (other > tid) {
                const bool descending = (tid & k) == 0u;
                const int32_t a = indices[tid];
                const int32_t b = indices[other];
                const float sa = scores[(uint)a];
                const float sb = scores[(uint)b];
                if ((descending && sa < sb) || (!descending && sa > sb)) {
                    indices[tid] = b;
                    indices[other] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid < 6u) out[tid] = indices[tid];
}

kernel void kernel_core_router_finalize_one_simd(
        constant ds4_metal_args_core_router_select_one & args,
        device const float *probs,
        device const float *bias,
        device const int32_t *hash,
        device const int32_t *tokens,
        device int32_t *selected,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_position_in_threadgroup]]) {
    if (tid >= 256 || args.hash_mode) return;

    (void)hash;
    (void)tokens;
    threadgroup float *score0_tg = scratch;
    threadgroup int32_t *idx0_tg =
        (threadgroup int32_t *)(scratch + 256);
    threadgroup float *score1_tg = scratch + 512;
    threadgroup int32_t *idx1_tg =
        (threadgroup int32_t *)(scratch + 768);
    const float p = probs[tid];
    float score = args.has_bias ? p + bias[tid] : p;
    int32_t idx = (int32_t)tid;
    uint cross_stage = 0;

    for (uint k = 2; k <= 256; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            float peer_score;
            int32_t peer_idx;
            bool take_peer;
            const bool lower = (tid & j) == 0;
            const bool descending = (tid & k) == 0;

            if (j < 32) {
                peer_score = simd_shuffle_xor(score, (ushort)j);
                peer_idx = simd_shuffle_xor(idx, (ushort)j);
                take_peer = descending
                    ? (lower ? score < peer_score : score > peer_score)
                    : (lower ? score > peer_score : score < peer_score);
                if (take_peer) {
                    score = peer_score;
                    idx = peer_idx;
                }
            } else {
                threadgroup float *score_tg =
                    (cross_stage & 1u) != 0u ? score1_tg : score0_tg;
                threadgroup int32_t *idx_tg =
                    (cross_stage & 1u) != 0u ? idx1_tg : idx0_tg;
                score_tg[tid] = score;
                idx_tg[tid] = idx;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint other = tid ^ j;
                peer_score = score_tg[other];
                peer_idx = idx_tg[other];
                take_peer = descending
                    ? (lower ? score < peer_score : score > peer_score)
                    : (lower ? score > peer_score : score < peer_score);
                if (take_peer) {
                    score = peer_score;
                    idx = peer_idx;
                }
                cross_stage++;
            }
        }
    }

    if (tid < 6) {
        selected[tid] = idx;
    }
}

kernel void kernel_core_router_finalize_weights_one_simd(
        constant ds4_metal_args_core_router_select_one & args,
        device const float *probs,
        device const float *bias,
        device const int32_t *hash,
        device const int32_t *tokens,
        device int32_t *selected,
        device float *weights,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_position_in_threadgroup]]) {
    if (tid >= 256 || args.hash_mode) return;

    (void)hash;
    (void)tokens;
    threadgroup float *score0_tg = scratch;
    threadgroup int32_t *idx0_tg =
        (threadgroup int32_t *)(scratch + 256);
    threadgroup float *score1_tg = scratch + 512;
    threadgroup int32_t *idx1_tg =
        (threadgroup int32_t *)(scratch + 768);
    const float p = probs[tid];
    float score = args.has_bias ? p + bias[tid] : p;
    int32_t idx = (int32_t)tid;
    uint cross_stage = 0;

    for (uint k = 2; k <= 256; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            float peer_score;
            int32_t peer_idx;
            bool take_peer;
            const bool lower = (tid & j) == 0;
            const bool descending = (tid & k) == 0;

            if (j < 32) {
                peer_score = simd_shuffle_xor(score, (ushort)j);
                peer_idx = simd_shuffle_xor(idx, (ushort)j);
                take_peer = descending
                    ? (lower ? score < peer_score : score > peer_score)
                    : (lower ? score > peer_score : score < peer_score);
                if (take_peer) {
                    score = peer_score;
                    idx = peer_idx;
                }
            } else {
                threadgroup float *score_tg =
                    (cross_stage & 1u) != 0u ? score1_tg : score0_tg;
                threadgroup int32_t *idx_tg =
                    (cross_stage & 1u) != 0u ? idx1_tg : idx0_tg;
                score_tg[tid] = score;
                idx_tg[tid] = idx;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint other = tid ^ j;
                peer_score = score_tg[other];
                peer_idx = idx_tg[other];
                take_peer = descending
                    ? (lower ? score < peer_score : score > peer_score)
                    : (lower ? score > peer_score : score < peer_score);
                if (take_peer) {
                    score = peer_score;
                    idx = peer_idx;
                }
                cross_stage++;
            }
        }
    }

    if (tid < 6) {
        selected[tid] = idx;
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup volatile float *norm_scratch =
        (threadgroup volatile float *)scratch;
    if (tid == 0) {
        device const int32_t *s = selected;
        norm_scratch[0] = 0.0f;
        for (uint i = 0; i < 6; i++) {
            norm_scratch[0] = norm_scratch[0] + probs[s[i]];
        }
        norm_scratch[0] = max(norm_scratch[0], 6.103515625e-5f);
        norm_scratch[1] = 1.5f / norm_scratch[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 6) {
        device const int32_t *s = selected;
        weights[tid] = probs[s[tid]] * norm_scratch[1];
    }
}

kernel void kernel_core_router_transform_finalize_weights_one_simd(
        constant ds4_metal_args_core_router_select_one & args,
        device const float *logits,
        device float *probs,
        device const float *bias,
        device const int32_t *hash,
        device const int32_t *tokens,
        device int32_t *selected,
        device float *weights,
        threadgroup float *scratch [[threadgroup(0)]],
        uint tid [[thread_position_in_threadgroup]]) {
    if (tid >= 256 || args.hash_mode) return;

    if (tid < 64) {
        device const float4 *s = (device const float4 *)logits;
        device float4 *d = (device float4 *)probs;
        const float4 x = s[tid];
        const float4 ex = exp(x);
        const float4 em = min(ex, 0.03125f);
        const float4 poly = em*(1.0f - em*(0.5f - em*(1.0f/3.0f - 0.25f*em)));
        const float4 sp = select(select(log(1.0f + ex), poly, ex < 0.03125f), x, x > 20.0f);
        d[tid] = sqrt(sp);
    }
    threadgroup_barrier(mem_flags::mem_device);
    device volatile const float *reloaded_probs =
        (device volatile const float *)probs;

    (void)hash;
    (void)tokens;
    threadgroup float *score0_tg = scratch;
    threadgroup int32_t *idx0_tg =
        (threadgroup int32_t *)(scratch + 256);
    threadgroup float *score1_tg = scratch + 512;
    threadgroup int32_t *idx1_tg =
        (threadgroup int32_t *)(scratch + 768);
    const float p = reloaded_probs[tid];
    float score = args.has_bias ? p + bias[tid] : p;
    int32_t idx = (int32_t)tid;
    uint cross_stage = 0;

    for (uint k = 2; k <= 256; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            float peer_score;
            int32_t peer_idx;
            bool take_peer;
            const bool lower = (tid & j) == 0;
            const bool descending = (tid & k) == 0;

            if (j < 32) {
                peer_score = simd_shuffle_xor(score, (ushort)j);
                peer_idx = simd_shuffle_xor(idx, (ushort)j);
                take_peer = descending
                    ? (lower ? score < peer_score : score > peer_score)
                    : (lower ? score > peer_score : score < peer_score);
                if (take_peer) {
                    score = peer_score;
                    idx = peer_idx;
                }
            } else {
                threadgroup float *score_tg =
                    (cross_stage & 1u) != 0u ? score1_tg : score0_tg;
                threadgroup int32_t *idx_tg =
                    (cross_stage & 1u) != 0u ? idx1_tg : idx0_tg;
                score_tg[tid] = score;
                idx_tg[tid] = idx;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint other = tid ^ j;
                peer_score = score_tg[other];
                peer_idx = idx_tg[other];
                take_peer = descending
                    ? (lower ? score < peer_score : score > peer_score)
                    : (lower ? score > peer_score : score < peer_score);
                if (take_peer) {
                    score = peer_score;
                    idx = peer_idx;
                }
                cross_stage++;
            }
        }
    }

    if (tid < 6) {
        selected[tid] = idx;
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup volatile float *norm_scratch =
        (threadgroup volatile float *)scratch;
    if (tid == 0) {
        device const int32_t *s = selected;
        norm_scratch[0] = 0.0f;
        for (uint i = 0; i < 6; i++) {
            norm_scratch[0] =
                norm_scratch[0] + reloaded_probs[s[i]];
        }
        norm_scratch[0] = max(norm_scratch[0], 6.103515625e-5f);
        norm_scratch[1] = 1.5f / norm_scratch[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 6) {
        device const int32_t *s = selected;
        weights[tid] = reloaded_probs[s[tid]] * norm_scratch[1];
    }
}

struct ds4_metal_args_core_router_select_wide {
    uint32_t n_expert;
    uint32_t has_bias;
    float    scale;
    uint32_t n_used;
    uint32_t sort_regs;
};

static inline bool ds4_core_router_sort_swaps(int lo_ix, float lo, int hi_ix, float hi, bool desc, int width) {
    return desc ? (lo_ix >= width || (hi_ix < width && lo < hi))
                : (hi_ix >= width || (lo_ix < width && lo > hi));
}

template <int NT>
static inline int32_t ds4_core_router_sort_regs(
        constant ds4_metal_args_core_router_select_wide & args,
        device volatile const float *p_,
        device const float *bias,
        threadgroup float *banks,
        ushort tid) {
    constexpr int NW = 512;
    constexpr int E = NW / NT;
    constexpr int BANK = NW + NW / 2;
    const int width = (int)args.n_expert;
    float sc[E];
    int ix[E];
    for (int e = 0; e < E; e++) {
        const int p = tid + e * NT;
        ix[e] = p;
        sc[e] = 0.0f;
        if (p < width) {
            const float v = p_[p];
            sc[e] = args.has_bias ? v + bias[p] : v;
        }
    }
    int bank = 0;
    for (int k = 2; k <= NW; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            if (E == 2 && j >= NT) {
                if (ds4_core_router_sort_swaps(ix[0], sc[0], ix[E - 1], sc[E - 1], (tid & k) == 0, width)) {
                    const float s = sc[0];
                    const int i = ix[0];
                    sc[0] = sc[E - 1];
                    ix[0] = ix[E - 1];
                    sc[E - 1] = s;
                    ix[E - 1] = i;
                }
                continue;
            }
            float peer_sc[E];
            int peer_ix[E];
            if (j < 32) {
                for (int e = 0; e < E; e++) {
                    peer_sc[e] = simd_shuffle_xor(sc[e], (ushort)j);
                    peer_ix[e] = simd_shuffle_xor(ix[e], (ushort)j);
                }
            } else {
                threadgroup float *bs = banks + bank * BANK;
                threadgroup ushort *bi = (threadgroup ushort *)(bs + NW);
                for (int e = 0; e < E; e++) {
                    bs[tid + e * NT] = sc[e];
                    bi[tid + e * NT] = (ushort)ix[e];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = 0; e < E; e++) {
                    const int q = (tid + e * NT) ^ j;
                    peer_sc[e] = bs[q];
                    peer_ix[e] = bi[q];
                }
                bank ^= 1;
            }
            for (int e = 0; e < E; e++) {
                const int p = tid + e * NT;
                const bool desc = (p & k) == 0;
                const bool swaps = (p & j) == 0 ?
                    ds4_core_router_sort_swaps(ix[e], sc[e], peer_ix[e], peer_sc[e], desc, width) :
                    ds4_core_router_sort_swaps(peer_ix[e], peer_sc[e], ix[e], sc[e], desc, width);
                if (swaps) {
                    sc[e] = peer_sc[e];
                    ix[e] = peer_ix[e];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return ix[0];
}

template <int NT>
static inline void ds4_core_router_select_wide_body(
        constant ds4_metal_args_core_router_select_wide & args,
        threadgroup const float *logits_tg,
        device float *probs,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        threadgroup int32_t *shmem_i32,
        ushort tid,
        ushort sgitg,
        ushort tiisg) {
    constexpr int NW = 512;
    const int width = (int)args.n_expert;

    for (int col = tid; col * 4 < width; col += NT) {
        threadgroup const float4 *s = (threadgroup const float4 *)logits_tg;
        device float4 *d = (device float4 *)probs;
        const float4 x = s[col];
        const float4 ex = exp(x);
        const float4 em = min(ex, (float4)0.03125f);
        const float4 poly = em*(1.0f - em*(0.5f - em*(1.0f/3.0f - 0.25f*em)));
        const float4 sp = select(select(log(1 + ex), poly, ex < (float4)0.03125f), x, x > 20);
        d[col] = sp;
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int col = tid; col * 4 < width; col += NT) {
        device volatile float4 *d = (device volatile float4 *)probs;
        const float4 sp = d[col];
        d[col] = sqrt(sp);
    }
    threadgroup_barrier(mem_flags::mem_device);
    device volatile const float *p_ = (device volatile const float *)probs;

    threadgroup float *shmem_f32 = (threadgroup float *)(shmem_i32 + NW);
    int32_t top = 0;
    if (args.sort_regs) {
        top = ds4_core_router_sort_regs<NT>(args, p_, bias, (threadgroup float *)shmem_i32, tid);
    } else {
        for (int col = tid; col < NW; col += NT) {
            shmem_i32[col] = col;
            if (col < width) {
                const float p = p_[col];
                shmem_f32[col] = args.has_bias ? p + bias[col] : p;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 2; k <= NW; k *= 2) {
            for (int j = k / 2; j > 0; j /= 2) {
                for (int col = tid; col < NW; col += NT) {
                    const int ixj = col ^ j;
                    if (ixj > col) {
                        if ((col & k) == 0) {
                            if (shmem_i32[col] >= width ||
                               (shmem_i32[ixj] < width &&
                                    shmem_f32[shmem_i32[col]] < shmem_f32[shmem_i32[ixj]])) {
                                SWAP(shmem_i32[col], shmem_i32[ixj]);
                            }
                        } else {
                            if (shmem_i32[ixj] >= width ||
                               (shmem_i32[col] < width &&
                                    shmem_f32[shmem_i32[col]] > shmem_f32[shmem_i32[ixj]])) {
                                SWAP(shmem_i32[col], shmem_i32[ixj]);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid < 6) top = shmem_i32[tid];
    }

    threadgroup volatile float *sum_scratch = (threadgroup volatile float *)shmem_f32;
    threadgroup volatile float *denom_scratch = sum_scratch + 32;
    threadgroup volatile float *div_scratch = sum_scratch + 33;
    const int col = tid;
    float p = 0.0f;
    float sumf = 0.0f;
    if (col < 6) {
        const int32_t expert = top;
        selected[col] = expert;
        p = p_[expert];
        sum_scratch[tiisg] = 0.0f;
        sumf += p;
        sumf = simd_sum(sumf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col == 0) {
        sum_scratch[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col < 6) {
        sumf = sum_scratch[tiisg];
        sumf = simd_sum(sumf);
    }
    if (col == 0) {
        denom_scratch[0] = clamp(sumf, 6.103515625e-5f, INFINITY);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col < 6) {
        div_scratch[col] = p / denom_scratch[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col < 6) {
        weights[col] = div_scratch[col] * args.scale;
    }
}

kernel void kernel_core_router_select_weights_one_wide(
        constant ds4_metal_args_core_router_select_wide & args,
        device const float *logits,
        device float *probs,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        threadgroup int32_t *shmem_i32 [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    logits += (ulong)row * args.n_expert;
    probs += (ulong)row * args.n_expert;
    selected += (ulong)row * 6u;
    weights += (ulong)row * 6u;
    threadgroup float *logits_tg = (threadgroup float *)(shmem_i32 + 1024);
    if ((int)tid < (int)args.n_expert) logits_tg[tid] = logits[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ds4_core_router_select_wide_body<512>(args, logits_tg, probs, bias, selected, weights, shmem_i32,
                                          tid, sgitg, tiisg);
}

template <int NT>
static inline void ds4_core_router_sigmoid_select_body(
        constant ds4_metal_args_core_router_select_wide & args,
        threadgroup float *pv,
        device float *probs,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        threadgroup float *sel_scores,
        threadgroup int32_t *idx,
        const ushort tid);

template <typename RT, typename RT4, int SEL = 0, bool RB = true>
static inline void ds4_core_router_shared_mid_select_body(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mul_mv & sargs,
        constant ds4_metal_args_core_router_select_wide & wargs,
        device const char * src0_router,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * logits,
        device       float * probs,
        device const float * bias,
        device       int32_t * selected,
        device       float * weights,
        device       char * dst_mid,
        constant     float &clamp_value,
        device atomic_uint * completion,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr short NW = N_SIMDWIDTH;
    const uint router_tgs = ((uint)args.ne01 + 1u) / 2u;
    if (tgpig.x >= router_tgs) {
        ds4_core_shared_mid_cohorts<RB, false>(sargs, src0_gate, src0_up, src1, dst_mid, dst_mid, dst_mid,
                                               clamp_value, shmem, tgpig.x - router_tgs, tiisg, sgitg);
        return;
    }

    constexpr short NSG = 8;
    constexpr short NR0 = 2;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;
    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;
    device const float  * y  = (device const float  *) src1;
    device const float4 * y4 = (device const float4 *) src1;
    device const RT  * ax [NR0];
    device const RT4 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)(r0 + row)*args.nb01;
        ax [row] = (device const RT  *) (src0_router + offset0);
        ax4[row] = (device const RT4 *) (src0_router + offset0);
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
            device const RT4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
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
            sumf[row] += float(ax[row][i]) * y[i];
        }
    }
    threadgroup float * shmem_f32[NR0];
    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;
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
    device atomic_uint *logit_bits = (device atomic_uint *)logits;
    for (short row = 0; row < NR0 && r0 + row < args.ne01; ++row) {
        const float tot = simd_sum(shmem_f32[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            atomic_store_explicit(&logit_bits[r0 + row], as_type<uint>(tot), memory_order_relaxed);
        }
    }

    threadgroup uint *last = (threadgroup uint *)shmem;
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    const ushort tid = sgitg * NW + tiisg;
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint old = atomic_fetch_add_explicit(completion, 1u, memory_order_relaxed);
        last[0] = old + 1u == router_tgs ? 1u : 0u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last[0] == 0u) return;
    threadgroup int32_t *shmem_i32 = (threadgroup int32_t *)shmem;
    threadgroup float *logits_tg = (threadgroup float *)(shmem_i32 + 1024);
    for (int col = tid; col < (int)wargs.n_expert; col += 256) {
        logits_tg[col] = as_type<float>(atomic_load_explicit(&logit_bits[col], memory_order_relaxed));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (SEL == 0) {
        ds4_core_router_select_wide_body<256>(wargs, logits_tg, probs, bias, selected, weights, shmem_i32,
                                              tid, sgitg, tiisg);
    } else {
        ds4_core_router_sigmoid_select_body<256>(wargs, logits_tg, probs, bias, selected, weights,
                                                 (threadgroup float *)shmem, shmem_i32 + 512, tid);
    }
    if (tid == 0) atomic_store_explicit(completion, 0u, memory_order_relaxed);
}

template <typename RT, typename RT4, int SEL = 0, bool RB = true>
kernel void kernel_core_router_shared_mid_select_rbf16_t(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mul_mv & sargs,
        constant ds4_metal_args_core_router_select_wide & wargs,
        device const char * src0_router,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * logits,
        device       float * probs,
        device const float * bias,
        device       int32_t * selected,
        device       float * weights,
        device       char * dst_mid,
        constant     float &clamp_value,
        device atomic_uint * completion,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    ds4_core_router_shared_mid_select_body<RT, RT4, SEL, RB>(args, sargs, wargs, src0_router, src0_gate, src0_up,
        src1, logits, probs, bias, selected, weights, dst_mid, clamp_value, completion, shmem, tgpig, tiisg, sgitg);
}

template <typename RT, typename RT4>
kernel void kernel_core_router_shared_mid_select_rbf16_seam_mix_t(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mul_mv & sargs,
        constant ds4_metal_args_core_router_select_wide & wargs,
        device const char * src0_router,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * logits,
        device       float * probs,
        device const float * bias,
        device       int32_t * selected,
        device       float * weights,
        device       char * dst_mid,
        constant     float &clamp_value,
        device atomic_uint * completion,
        constant ds4_metal_args_hc_norm_mix & mix_args,
        constant ds4_metal_args_core_hc_split_weighted_sum_norm & split_args,
        device const char  * mix_x,
        device const char  * mix_weight,
        device       char  * mix_dst,
        device const float * hc_scale,
        device const float * hc_base,
        device       char  * split,
        device atomic_uint * mix_completion,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    if (tgpig.x < 6u) {
        ds4_hc_prev_mix_split_folded<device const float4 *, half4>(mix_args, split_args, mix_x, mix_weight, mix_dst,
            hc_scale, hc_base, split, mix_completion, shmem, tgpig.x, tiisg, sgitg, 8);
        return;
    }
    ds4_core_router_shared_mid_select_body<RT, RT4>(args, sargs, wargs, src0_router, src0_gate, src0_up, src1,
        logits, probs, bias, selected, weights, dst_mid, clamp_value, completion, shmem,
        uint3(tgpig.x - 6u, tgpig.y, tgpig.z), tiisg, sgitg);
}

typedef decltype(kernel_core_router_shared_mid_select_rbf16_seam_mix_t<float, float4>) core_router_shared_mid_select_seam_mix_t;
template [[host_name("kernel_core_router_f32_shared_mid_select_rbf16_seam_mix")]] kernel core_router_shared_mid_select_seam_mix_t
    kernel_core_router_shared_mid_select_rbf16_seam_mix_t<float, float4>;
template [[host_name("kernel_core_router_bf16w_shared_mid_select_rbf16_seam_mix")]] kernel core_router_shared_mid_select_seam_mix_t
    kernel_core_router_shared_mid_select_rbf16_seam_mix_t<ds4_bf16w, ds4_bf16w4>;

typedef decltype(kernel_core_router_shared_mid_select_rbf16_t<float, float4>) core_router_shared_mid_select_t;
template [[host_name("kernel_core_router_f32_shared_mid_select_rbf16")]] kernel core_router_shared_mid_select_t
    kernel_core_router_shared_mid_select_rbf16_t<float, float4>;
template [[host_name("kernel_core_router_bf16w_shared_mid_select_rbf16")]] kernel core_router_shared_mid_select_t
    kernel_core_router_shared_mid_select_rbf16_t<ds4_bf16w, ds4_bf16w4>;
template [[host_name("kernel_core_router_bf16w_shared_mid_sigmoid_select")]] kernel core_router_shared_mid_select_t
    kernel_core_router_shared_mid_select_rbf16_t<ds4_bf16w, ds4_bf16w4, 1, false>;

template <typename RT, typename RT4, int SEL, bool RB>
kernel void kernel_core_router_shared_mid_select_rows_t(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mul_mv & sargs,
        constant ds4_metal_args_core_router_select_wide & wargs,
        device const char * src0_router,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * logits,
        device       float * probs,
        device const float * bias,
        device       int32_t * selected,
        device       float * weights,
        device       char * dst_mid,
        constant     float &clamp_value,
        device atomic_uint * completion,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint64_t row = tgpig.x;
    const uint64_t n_expert = (uint64_t)args.ne01;
    ds4_core_router_shared_mid_select_body<RT, RT4, SEL, RB>(args, sargs, wargs, src0_router, src0_gate, src0_up,
        src1 + row * (uint64_t)args.ne00 * sizeof(float),
        logits + row * n_expert * sizeof(float),
        probs + row * n_expert,
        bias,
        selected + row * wargs.n_used,
        weights + row * wargs.n_used,
        dst_mid + row * (uint64_t)sargs.ne01 * sizeof(float),
        clamp_value, completion + row, shmem, uint3(tgpig.y, 0u, 0u), tiisg, sgitg);
}

typedef decltype(kernel_core_router_shared_mid_select_rows_t<ds4_bf16w, ds4_bf16w4, 1, false>)
    core_router_shared_mid_select_rows_t;
template [[host_name("kernel_core_router_bf16w_shared_mid_sigmoid_select_rows")]]
kernel core_router_shared_mid_select_rows_t
    kernel_core_router_shared_mid_select_rows_t<ds4_bf16w, ds4_bf16w4, 1, false>;

kernel void kernel_core_softplus_sqrt_f32_4(
        constant ds4_metal_args_unary & args,
        device const char *src,
        device       char *dst,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int k0 = tgpig.x/args.ne01;
    const int i01 = tgpig.x - k0*args.ne01;
    const int i0 = k0*ntg.x + tpitg.x;
    if (i0 >= args.ne0) return;

    device const float4 *s = (device const float4 *)(src + i01*args.nb01);
    device       float4 *d = (device       float4 *)(dst + i01*args.nb1);
    const float4 x = s[i0];
    const float4 ex = exp(x);
    const float4 em = min(ex, 0.03125f);
    const float4 poly = em*(1.0f - em*(0.5f - em*(1.0f/3.0f - 0.25f*em)));
    const float4 sp = select(select(log(1.0f + ex), poly, ex < 0.03125f), x, x > 20.0f);
    d[i0] = sqrt(sp);
}

struct ds4_core_args_moe_reduce_norm {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t part_stride;
    uint32_t dim;
    float eps;
    uint32_t has_selected;
    uint32_t partial_i64;
};

kernel void kernel_core_moe_reduce_norm(
        constant ds4_core_args_moe_reduce_norm &args,
        device float *out,
        device const float *part,
        device const float *weights,
        device const float *norm,
        device const int32_t *selected,
        device long *out_i64,
        threadgroup float *sh [[threadgroup(0)]],
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    const uint tok = tg;
    if (tok >= args.n_tokens) return;
    if ((args.dim & 127u) == 0u && args.dim <= 4096u && args.n_slots <= 8u && (uint)ntg == (args.dim >> 2u)) {
        const uint nsg = (uint)ntg >> 5u;
        const float4 n4 = ((device const float4 *)norm)[tid];
        float4 t4[8];
        for (uint s = 0u; s < args.n_slots; s++) {
            if (args.has_selected && selected[(ulong)tok * args.n_slots + s] < 0) continue;
            device const float4 *p4 = (device const float4 *)(part + ((ulong)tok * args.part_stride + s) * args.dim);
            const float4 t = p4[tid] * n4;
            t4[s] = t;
            const float ss = simd_sum(dot(t, t));
            if (tiisg == 0) sh[s * 32u + sgitg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (uint s = 0u; s < args.n_slots; s++) {
            if (args.has_selected && selected[(ulong)tok * args.n_slots + s] < 0) continue;
            const float tot = simd_sum((uint)tiisg < nsg ? sh[s * 32u + tiisg] : 0.0f);
            const float w = weights[(ulong)tok * args.n_slots + s] * rsqrt(tot / (float)args.dim + args.eps);
            const float4 wt = w * t4[s];
            acc0 += core_moe_exact_term(wt.x);
            acc1 += core_moe_exact_term(wt.y);
            acc2 += core_moe_exact_term(wt.z);
            acc3 += core_moe_exact_term(wt.w);
        }
        const ulong oi = (ulong)tok * args.dim + (ulong)tid * 4u;
        if (args.partial_i64) {
            out_i64[oi + 0u] = acc0;
            out_i64[oi + 1u] = acc1;
            out_i64[oi + 2u] = acc2;
            out_i64[oi + 3u] = acc3;
        } else {
            *(device float4 *)(out + oi) = float4((float)acc0 * CORE_MOE_EXACT_UNSCALE,
                                                  (float)acc1 * CORE_MOE_EXACT_UNSCALE,
                                                  (float)acc2 * CORE_MOE_EXACT_UNSCALE,
                                                  (float)acc3 * CORE_MOE_EXACT_UNSCALE);
        }
        return;
    }
    long acc[16];
    for (uint j = 0; j < 16u; j++) acc[j] = 0;
    for (uint s = 0; s < args.n_slots; s++) {
        if (args.has_selected && selected[(ulong)tok * args.n_slots + s] < 0) continue;
        device const float *p = part + ((ulong)tok * args.part_stride + s) * args.dim;
        float ss = 0.0f;
        for (uint i = tid; i < args.dim; i += 256u) {
            const float t = p[i] * norm[i];
            ss += t * t;
        }
        ss = simd_sum(ss);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) sh[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint g = 0; g < 8u; g++) tot += sh[g];
        const float w = weights[(ulong)tok * args.n_slots + s] * rsqrt(tot / (float)args.dim + args.eps);
        uint j = 0;
        for (uint i = tid; i < args.dim; i += 256u, j++) acc[j] += core_moe_exact_term(w * (p[i] * norm[i]));
    }
    uint j = 0;
    if (args.partial_i64) {
        for (uint i = tid; i < args.dim; i += 256u, j++) out_i64[(ulong)tok * args.dim + i] = acc[j];
    } else {
        for (uint i = tid; i < args.dim; i += 256u, j++) out[(ulong)tok * args.dim + i] = (float)acc[j] * CORE_MOE_EXACT_UNSCALE;
    }
}

kernel void kernel_core_moe_reduce_norm_scale(
        constant ds4_core_args_moe_reduce_norm &args,
        device float *scale,
        device const float *part,
        device const float *weights,
        device const float *norm,
        device const int32_t *selected,
        threadgroup float *sh [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tg.x, tok = tg.y;
    if (tok >= args.n_tokens || s >= args.n_slots) return;
    if (args.has_selected && selected[(ulong)tok * args.n_slots + s] < 0) return;
    device const float *p = part + ((ulong)tok * args.part_stride + s) * args.dim;
    float ss = 0.0f;
    for (uint i = tid; i < args.dim; i += 256u) {
        const float t = p[i] * norm[i];
        ss += t * t;
    }
    ss = simd_sum(ss);
    if (tiisg == 0) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint g = 0; g < 8u; g++) tot += sh[g];
        scale[(ulong)tok * args.n_slots + s] = weights[(ulong)tok * args.n_slots + s] * rsqrt(tot / (float)args.dim + args.eps);
    }
}

kernel void kernel_core_moe_reduce_norm_combine(
        constant ds4_core_args_moe_reduce_norm &args,
        device float *out,
        device const float *part,
        device const float *scale,
        device const float *norm,
        device const int32_t *selected,
        device long *out_i64,
        uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    if (i >= args.dim || tok >= args.n_tokens) return;
    long acc = 0;
    for (uint s = 0; s < args.n_slots; s++) {
        if (args.has_selected && selected[(ulong)tok * args.n_slots + s] < 0) continue;
        const float pi = part[((ulong)tok * args.part_stride + s) * args.dim + i];
        acc += core_moe_exact_term(scale[(ulong)tok * args.n_slots + s] * (pi * norm[i]));
    }
    if (args.partial_i64) out_i64[(ulong)tok * args.dim + i] = acc;
    else out[(ulong)tok * args.dim + i] = (float)acc * CORE_MOE_EXACT_UNSCALE;
}

kernel void kernel_core_moe_exact_add(
        device long *out, device const long *a, device const long *b, constant uint32_t &n,
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) out[gid] = a[gid] + b[gid];
}

kernel void kernel_core_moe_exact_to_f32(
        device float *out, device const long *in, constant uint32_t &n,
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) out[gid] = (float)in[gid] * CORE_MOE_EXACT_UNSCALE;
}

struct ds4_core_args_moe_exact_elements {
    uint32_t n;
    uint32_t dim;
    uint64_t row_bytes;
};

kernel void kernel_core_moe_exact_add_compact(
        device char *out, device const char *a, device const char *b,
        constant ds4_core_args_moe_exact_elements &args, uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    const uint i = gid % args.dim;
    const ulong at = (ulong)(gid / args.dim) * args.row_bytes;
    const core_moe_exact_value av = core_moe_exact_load(a + at, args.dim, i);
    const core_moe_exact_value bv = core_moe_exact_load(b + at, args.dim, i);
    core_moe_exact_write(out + at, args.dim, i, core_moe_exact_add(av, bv));
}

kernel void kernel_core_moe_exact_to_f32_compact(
        device float *out, device const char *in, constant ds4_core_args_moe_exact_elements &args,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    const uint i = gid % args.dim;
    const ulong at = (ulong)(gid / args.dim) * args.row_bytes;
    out[gid] = core_moe_exact_f32(core_moe_exact_load(in + at, args.dim, i));
}

struct ds4_core_args_moe_exact_slots {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t dim;
    uint32_t n_total_expert;
    int32_t tp_rank;
    int32_t tp_world;
    int32_t tp_own_first;
    int32_t tp_own_count;
    uint32_t weighted;
    uint64_t exact_row_bytes;
};

kernel void kernel_core_moe_exact_slot_sum(
        constant ds4_core_args_moe_exact_slots &args,
        device const float *part,
        device const int32_t *selected,
        device long *out,
        device const float *weights,
        uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    if (i >= args.dim || tok >= args.n_tokens) return;
    core_moe_exact_value acc = {};
    for (uint s = 0; s < args.n_slots; s++) {
        const int e = selected[(ulong)tok * args.n_slots + s];
        if (e < 0 || (uint)e >= args.n_total_expert ||
            !ds4_tp_owns_expert(e, (int)args.n_total_expert, args.tp_rank, args.tp_world, args.tp_own_first,
                                args.tp_own_count))
            continue;
        const float v = part[((ulong)tok * args.n_slots + s) * args.dim + i];
        acc = core_moe_exact_accumulate(acc, args.weighted ? weights[(ulong)tok * args.n_slots + s] * v : v,
                                        args.exact_row_bytes != 0ul);
    }
    if (args.exact_row_bytes)
        core_moe_exact_write((device char *)out + (ulong)tok * args.exact_row_bytes, args.dim, i, acc);
    else
        out[(ulong)tok * args.dim + i] = as_type<long>(acc.low);
}

kernel void kernel_core_moe_exact_slot_sum_f32(
        constant ds4_core_args_moe_exact_slots &args,
        device const float *part,
        device const int32_t *selected,
        device long *out,
        device const float *weights,
        device float *out_f32 [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    if (i >= args.dim || tok >= args.n_tokens) return;
    core_moe_exact_value acc = {};
    for (uint s = 0; s < args.n_slots; s++) {
        const int e = selected[(ulong)tok * args.n_slots + s];
        if (e < 0 || (uint)e >= args.n_total_expert ||
            !ds4_tp_owns_expert(e, (int)args.n_total_expert, args.tp_rank, args.tp_world, args.tp_own_first,
                                args.tp_own_count))
            continue;
        const float v = part[((ulong)tok * args.n_slots + s) * args.dim + i];
        acc = core_moe_exact_accumulate(acc, args.weighted ? weights[(ulong)tok * args.n_slots + s] * v : v,
                                        args.exact_row_bytes != 0ul);
    }
    if (args.exact_row_bytes)
        core_moe_exact_write((device char *)out + (ulong)tok * args.exact_row_bytes, args.dim, i, acc);
    else
        out[(ulong)tok * args.dim + i] = as_type<long>(acc.low);
    out_f32[(ulong)tok * args.dim + i] = args.exact_row_bytes ? core_moe_exact_f32(acc)
                                                              : ldexp((float)as_type<long>(acc.low), -40);
}

kernel void kernel_core_moe_f32_slot_sum(
        constant ds4_core_args_moe_exact_slots &args,
        device const float *part,
        device const int32_t *selected,
        device float *out,
        device const float *weights,
        uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    if (i >= args.dim || tok >= args.n_tokens) return;
    float acc = 0.0f;
    for (uint s = 0; s < args.n_slots; s++) {
        const int e = selected[(ulong)tok * args.n_slots + s];
        if (e < 0 || (uint)e >= args.n_total_expert ||
            !ds4_tp_owns_expert(e, (int)args.n_total_expert, args.tp_rank, args.tp_world, args.tp_own_first,
                                args.tp_own_count))
            continue;
        const float v = part[((ulong)tok * args.n_slots + s) * args.dim + i];
        acc += args.weighted ? weights[(ulong)tok * args.n_slots + s] * v : v;
    }
    out[(ulong)tok * args.dim + i] = acc;
}

struct ds4_core_args_moe_raw16_check {
    uint32_t rows;
    uint32_t row_bytes;
    uint32_t type;
    uint32_t chunks;
};

kernel void kernel_core_moe_raw16_check(
        constant ds4_core_args_moe_raw16_check &args,
        device const char *w,
        device half *got,
        device half *staged_got,
        device half *want,
        uint gid [[thread_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half staged[64 * 16];
    threadgroup half staged_q4k[64 * 48];
    if (gid >= args.rows * args.chunks) return;
    const uint row = gid / args.chunks, c = gid % args.chunks, b = c / 2u, q0 = (c & 1u) * 2u;
    device const char *rp = w + (uint64_t)row * args.row_bytes;
    threadgroup half *t = staged + (uint)tid * 16u;
    core_moe_dequant_raw16(core_moe_load_raw16(rp, b, q0, args.type), b, q0, args.type, t);
    threadgroup half *s = t;
    if (args.type == 12u) {
        const uint ks = c / 4u;
        uint4 hdr = *(device const uint4 *)(rp + (uint64_t)(ks >> 2) * 144u);
        threadgroup half *q = staged_q4k + (uint)tid * 48u;
        core_moe_stage_q4k_step(rp, ks, c & 1u, hdr, q);
        s = q + ((c >> 1) & 1u) * 32u;
    }
    half4x4 ref;
    if (args.type == 14u) dequantize_q6_K((device const block_q6_K *)(rp + (uint64_t)(c / 16u) * 210u), (short)(c % 16u), ref);
    else if (args.type == 12u) dequantize_q4_K((device const block_q4_K *)(rp + (uint64_t)(c / 16u) * 144u), (short)(c % 16u), ref);
    else dequantize_q8_0((device const block_q8_0 *)(rp + (uint64_t)b * 34u), (short)(c & 1u), ref);
    device half *g = got + (uint64_t)gid * 16u, *gs = staged_got + (uint64_t)gid * 16u, *r = want + (uint64_t)gid * 16u;
    for (uint i = 0; i < 16; i++) {
        g[i] = t[i];
        gs[i] = s[i];
        r[i] = ref[i / 4][i % 4];
    }
}

struct ds4_core_args_moe_router_sigmoid_topk {
    uint32_t n_tokens;
    uint32_t n_expert;
    uint32_t n_used;
    float floor;
};

kernel void kernel_core_moe_router_sigmoid_topk(
        constant ds4_core_args_moe_router_sigmoid_topk &args,
        device const float *logits,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        threadgroup float *shv [[threadgroup(0)]],
        threadgroup int *shi [[threadgroup(1)]],
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tg;
    if (tok >= args.n_tokens) return;
    const uint e = tid;
    const bool live = e < args.n_expert;
    const float score = live ? 1.0f / (1.0f + exp(-logits[(ulong)tok * args.n_expert + e])) : 0.0f;
    const float key = live ? score + bias[e] : -INFINITY;
    const uint K = args.n_used;
    if (K <= 32u) {
        threadgroup float cand_k[256];
        threadgroup float cand_s[256];
        threadgroup int32_t cand_i[256];
        float kv = key;
        int32_t iv = live ? (int32_t)e : 0x7fffffff;
        for (uint k = 0u; k < K; k++) {
            float lv = kv;
            int32_t lidx = iv;
            for (ushort off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_xor(lv, off);
                const int32_t oi = simd_shuffle_xor(lidx, off);
                if (ov > lv || (ov == lv && oi < lidx)) { lv = ov; lidx = oi; }
            }
            float my_sc = 0.0f;
            ushort win_lane = 0u;
            if (iv == lidx && lidx != 0x7fffffff) {
                my_sc = score;
                kv = -INFINITY;
                iv = 0x7fffffff;
                win_lane = tiisg;
            }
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
        const uint n_cand = 8u * K;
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
            if ((uint)lidx >= args.n_expert) {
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
        const float sum = max(simd_sum((uint)tiisg < K ? my_w : 0.0f), args.floor);
        if ((uint)tiisg < K) {
            selected[(ulong)tok * K + tiisg] = my_e;
            weights[(ulong)tok * K + tiisg] = my_w / sum;
        }
        return;
    }
    threadgroup float shw[32];
    bool taken = !live;
    for (uint k = 0; k < args.n_used; k++) {
        float v = taken ? -INFINITY : key;
        int idx = (int)e;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const int oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) { shv[sgitg] = v; shi[sgitg] = idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = shv[0];
        int bi = shi[0];
        for (uint g = 1; g < 8u; g++) {
            if (shv[g] > bv || (shv[g] == bv && shi[g] < bi)) { bv = shv[g]; bi = shi[g]; }
        }
        if ((int)e == bi) {
            taken = true;
            selected[(ulong)tok * args.n_used + k] = bi;
            if (k < 32u) shw[k] = score;
            else weights[(ulong)tok * args.n_used + k] = score;
        }
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    if (tid == 0) {
        float sum = 0.0f;
        for (uint k = 0; k < args.n_used; k++) sum += k < 32u ? shw[k] : weights[(ulong)tok * args.n_used + k];
        sum = max(sum, args.floor);
        for (uint k = 0; k < args.n_used; k++) weights[(ulong)tok * args.n_used + k] = (k < 32u ? shw[k] : weights[(ulong)tok * args.n_used + k]) / sum;
    }
}

struct ds4_core_args_router_sigmoid_select {
    uint32_t n_expert;
    uint32_t n_expert_used;
    float    expert_weight_scale;
    uint32_t pad0;
};

static inline float ds4_core_router_sigmoid_stable(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        const float e = exp(x);
        return e / (1.0f + e);
    }
}

static inline bool ds4_core_router_better(
        threadgroup const float *scores,
        int32_t                  a,
        int32_t                  b) {
    const float sa = scores[(uint)a];
    const float sb = scores[(uint)b];
    return sa > sb || (sa == sb && a < b);
}

kernel void kernel_core_router_sigmoid_select(
        constant ds4_core_args_router_sigmoid_select & args,
        device const float *logits,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        device float *probs,
        threadgroup float *scratch [[threadgroup(0)]],
        uint token [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]]) {
    const uint sort_width = args.n_expert > 256u ? 512u : 256u;
    threadgroup float *sel_scores = scratch;
    threadgroup int32_t *idx = (threadgroup int32_t *)(scratch + sort_width);
    device const float *token_logits = logits + (uint64_t)token * args.n_expert;
    device int32_t *token_selected = selected + (uint64_t)token * args.n_expert_used;
    device float *token_weights = weights + (uint64_t)token * args.n_expert_used;
    device float *token_probs = probs + (uint64_t)token * args.n_expert;

    const uint n_expert = min(args.n_expert, 512u);
    const bool active = tid < n_expert;
    const float p = active ? ds4_core_router_sigmoid_stable(token_logits[tid]) : 0.0f;
    if (active) token_probs[tid] = p;
    sel_scores[tid] = active ? p + bias[tid] : -INFINITY;
    idx[tid] = (int32_t)tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2; k <= sort_width; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            const uint other = tid ^ j;
            if (other > tid) {
                const int32_t a = idx[tid];
                const int32_t b = idx[other];
                const bool descending = (tid & k) == 0;
                const bool swap = descending
                    ? ds4_core_router_better(sel_scores, b, a)
                    : ds4_core_router_better(sel_scores, a, b);
                if (swap) {
                    idx[tid] = b;
                    idx[other] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint k_used = min(args.n_expert_used, n_expert);
    if (tid < k_used) {
        token_selected[tid] = idx[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < k_used) {
        float sum = 0.0f;
        for (uint i = 0; i < k_used; i++) {
            sum += token_probs[(uint)token_selected[i]];
        }
        sum = max(sum, 6.103515625e-5f);
        token_weights[tid] = token_probs[(uint)token_selected[tid]] / sum * args.expert_weight_scale;
    }
}

kernel void kernel_core_router_sigmoid_select_shuffle(
        constant ds4_core_args_router_sigmoid_select & args,
        device const float *logits,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        device float *probs,
        threadgroup float *scratch [[threadgroup(0)]],
        uint token [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]]) {
    const uint sort_width = args.n_expert > 256u ? 512u : 256u;
    threadgroup float *xs[2] = { scratch, scratch + 2u * sort_width };
    threadgroup int32_t *xi[2] = { (threadgroup int32_t *)(scratch + sort_width),
                                   (threadgroup int32_t *)(scratch + 3u * sort_width) };
    threadgroup float *pv = scratch + 4u * sort_width;
    threadgroup int32_t *top = (threadgroup int32_t *)(scratch + 5u * sort_width);
    device const float *token_logits = logits + (uint64_t)token * args.n_expert;
    device int32_t *token_selected = selected + (uint64_t)token * args.n_expert_used;
    device float *token_weights = weights + (uint64_t)token * args.n_expert_used;
    device float *token_probs = probs + (uint64_t)token * args.n_expert;

    const uint n_expert = min(args.n_expert, 512u);
    const bool active = tid < n_expert;
    const float p = active ? ds4_core_router_sigmoid_stable(token_logits[tid]) : 0.0f;
    if (active) token_probs[tid] = p;
    pv[tid] = p;
    float sv = active ? p + bias[tid] : -INFINITY;
    int32_t iv = (int32_t)tid;

    uint buf = 0;
    for (uint k = 2; k <= sort_width; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            float ov;
            int32_t oi;
            if (j >= 32u) {
                xs[buf][tid] = sv;
                xi[buf][tid] = iv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ov = xs[buf][tid ^ j];
                oi = xi[buf][tid ^ j];
                buf ^= 1u;
            } else {
                ov = simd_shuffle_xor(sv, (ushort)j);
                oi = simd_shuffle_xor(iv, (ushort)j);
            }
            const bool lo = (tid & j) == 0u;
            const float s_lo = lo ? sv : ov, s_hi = lo ? ov : sv;
            const int32_t i_lo = lo ? iv : oi, i_hi = lo ? oi : iv;
            const bool hi_better = s_hi > s_lo || (s_hi == s_lo && i_hi < i_lo);
            const bool lo_better = s_lo > s_hi || (s_lo == s_hi && i_lo < i_hi);
            if ((tid & k) == 0u ? hi_better : lo_better) {
                sv = ov;
                iv = oi;
            }
        }
    }

    const uint k_used = min(args.n_expert_used, n_expert);
    if (tid < k_used) {
        token_selected[tid] = iv;
        top[tid] = iv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < k_used) {
        float sum = 0.0f;
        for (uint i = 0; i < k_used; i++) {
            sum += pv[(uint)top[i]];
        }
        sum = max(sum, 6.103515625e-5f);
        token_weights[tid] = pv[(uint)iv] / sum * args.expert_weight_scale;
    }
}

template <int NT>
static inline void ds4_core_router_sigmoid_select_body(
        constant ds4_metal_args_core_router_select_wide & args,
        threadgroup float *pv,
        device float *probs,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        threadgroup float *sel_scores,
        threadgroup int32_t *idx,
        const ushort tid) {
    const uint sort_width = args.n_expert > 256u ? 512u : 256u;
    const uint n_expert = min(args.n_expert, 512u);
    for (uint c = tid; c < sort_width; c += NT) {
        const bool active = c < n_expert;
        const float p = active ? ds4_core_router_sigmoid_stable(pv[c]) : 0.0f;
        if (active) {
            probs[c] = p;
            pv[c] = p;
        }
        sel_scores[c] = active ? p + bias[c] : -INFINITY;
        idx[c] = (int32_t)c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2; k <= sort_width; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint c = tid; c < sort_width; c += NT) {
                const uint other = c ^ j;
                if (other > c) {
                    const int32_t a = idx[c];
                    const int32_t b = idx[other];
                    const bool descending = (c & k) == 0;
                    const bool swap = descending
                        ? ds4_core_router_better(sel_scores, b, a)
                        : ds4_core_router_better(sel_scores, a, b);
                    if (swap) {
                        idx[c] = b;
                        idx[other] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint k_used = min(args.n_used, n_expert);
    if (tid < k_used) {
        selected[tid] = idx[tid];
        float sum = 0.0f;
        for (uint i = 0; i < k_used; i++) {
            sum += pv[(uint)idx[i]];
        }
        sum = max(sum, 6.103515625e-5f);
        weights[tid] = pv[(uint)idx[tid]] / sum * args.scale;
    }
}
