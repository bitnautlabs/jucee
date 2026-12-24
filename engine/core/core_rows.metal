struct ds4_core_args_concat_rows {
    uint32_t n_rows;
    uint32_t a_cols;
    uint32_t b_cols;
    uint32_t pad;
};

struct core_argmax_args { uint n, finish; };

struct core_argmax_prob_part {
    float max_val;
    float sum_exp;
    uint idx;
    uint pad;
};

struct core_conf_state {
    float cum;
    uint stopped;
    uint produced;
    uint pad;
};

struct core_conf_update_args {
    float tau;
    float keep_tau;
};

kernel void kernel_core_conf_update(
        constant core_conf_update_args &args,
        device const float *prob,
        device core_conf_state *st,
        uint tid [[thread_position_in_grid]]) {
    if (tid != 0u || st->stopped != 0u) return;
    const float cum = st->cum * prob[0];
    st->cum = cum;
    if (cum >= args.keep_tau) st->produced += 1u;
    if (cum < args.tau) st->stopped = 1u;
}

struct core_index_map_args { uint n_map, pad; };

kernel void kernel_core_index_map(
        constant core_index_map_args &args,
        device int *idx,
        device const int *map,
        uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    const int v = idx[0];
    idx[0] = v >= 0 && (uint)v < args.n_map ? map[v] : -1;
}

kernel void kernel_core_concat_rows(
        constant ds4_core_args_concat_rows & args,
        device const float *a,
        device const float *b,
        device float       *dst,
        uint gid [[thread_position_in_grid]]) {
    const uint C = args.a_cols + args.b_cols;
    if (gid >= args.n_rows * C) return;
    const uint t = gid / C, c = gid % C;
    dst[gid] = c < args.a_cols ? a[t * args.a_cols + c] : b[t * args.b_cols + (c - args.a_cols)];
}

kernel void kernel_core_argmax(
        constant core_argmax_args &args,
        device const float *logits,
        device uint2 *partials,
        device int *out_idx,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint begin = args.finish ? 0u : group * 4096u;
    const uint end = args.finish ? args.n : min(begin + 4096u, args.n);
    float best = -1.0e30f;
    uint index = 0;
    for (uint i = begin + tid; i < end; i += 256u) {
        const uint2 p = args.finish ? partials[i] : uint2(as_type<uint>(logits[i]), i);
        if ((p.x & 0x7fffffffu) > 0x7f800000u) continue;
        const float v = as_type<float>(p.x);
        if (v > best || (v == best && p.y < index)) { best = v; index = p.y; }
    }
    float top = simd_max(best);
    uint winner = simd_min(best == top ? index : 0xffffffffu);
    threadgroup float scores[8];
    threadgroup uint indices[8];
    if (!lane) { scores[sg] = top; indices[sg] = winner; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        best = lane < 8u ? scores[lane] : -1.0e30f;
        index = lane < 8u ? indices[lane] : 0u;
        top = simd_max(best);
        winner = simd_min(best == top ? index : 0xffffffffu);
        if (!lane) {
            if (args.finish) out_idx[0] = (int)winner;
            else partials[group] = uint2(as_type<uint>(top), winner);
        }
    }
}

static inline void core_argmax_prob_impl(
        constant core_argmax_args &args,
        device const float *logits,
        device core_argmax_prob_part *partials,
        device int *out_idx,
        device float *out_prob,
        threadgroup float *scores,
        threadgroup float *sums,
        threadgroup uint *indices,
        uint group,
        ushort tid,
        ushort lane,
        ushort sg) {
    const uint begin = args.finish ? 0u : group * 4096u;
    const uint end = args.finish ? args.n : min(begin + 4096u, args.n);
    float m = -INFINITY;
    float s = 0.0f;
    uint index = 0u;
    if (args.finish) {
        for (uint i = tid; i < end; i += 256u) {
            const core_argmax_prob_part p = partials[i];
            if (!(p.sum_exp > 0.0f)) continue;
            if (s == 0.0f) {
                m = p.max_val;
                s = p.sum_exp;
                index = p.idx;
            } else if (p.max_val > m) {
                s = s * exp(m - p.max_val) + p.sum_exp;
                m = p.max_val;
                index = p.idx;
            } else if (p.max_val == m) {
                s += p.sum_exp;
                if (p.idx < index) index = p.idx;
            } else {
                s += p.sum_exp * exp(p.max_val - m);
            }
        }
    } else {
        for (uint i = begin + tid; i < end; i += 256u) {
            const uint b = as_type<uint>(logits[i]);
            if ((b & 0x7fffffffu) >= 0x7f800000u) continue;
            const float v = as_type<float>(b);
            if (s == 0.0f) {
                m = v;
                s = 1.0f;
                index = i;
            } else if (v > m) {
                s = s * exp(m - v) + 1.0f;
                m = v;
                index = i;
            } else {
                s += exp(v - m);
            }
        }
    }
    const float valid_m = s > 0.0f ? m : -INFINITY;
    float top = simd_max(valid_m);
    uint winner = simd_min(s > 0.0f && m == top ? index : 0xffffffffu);
    float ssum = simd_sum(s > 0.0f ? s * exp(m - top) : 0.0f);
    if (!lane) {
        scores[sg] = top;
        sums[sg] = ssum;
        indices[sg] = winner;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        m = lane < 8u ? scores[lane] : -INFINITY;
        s = lane < 8u ? sums[lane] : 0.0f;
        index = lane < 8u ? indices[lane] : 0xffffffffu;
        const float vm = s > 0.0f ? m : -INFINITY;
        top = simd_max(vm);
        winner = simd_min(s > 0.0f && m == top ? index : 0xffffffffu);
        ssum = simd_sum(s > 0.0f ? s * exp(m - top) : 0.0f);
        if (!lane) {
            if (args.finish) {
                out_idx[0] = ssum > 0.0f ? (int)winner : 0;
                out_prob[0] = ssum > 0.0f ? (1.0f / ssum) : 0.0f;
            } else {
                partials[group] = { top, ssum, winner, 0u };
            }
        }
    }
}

kernel void kernel_core_argmax_prob(
        constant core_argmax_args &args,
        device const float *logits,
        device core_argmax_prob_part *partials,
        device int *out_idx,
        device float *out_prob,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[8];
    threadgroup float sums[8];
    threadgroup uint indices[8];
    core_argmax_prob_impl(args, logits, partials, out_idx, out_prob, scores, sums, indices, group, tid, lane, sg);
}

kernel void kernel_core_argmax_prob_gated(
        constant core_argmax_args &args,
        device const float *logits,
        device core_argmax_prob_part *partials,
        device int *out_idx,
        device float *out_prob,
        device const uint *stop_flag,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[8];
    threadgroup float sums[8];
    threadgroup uint indices[8];
    if (stop_flag[0] != 0u) return;
    core_argmax_prob_impl(args, logits, partials, out_idx, out_prob, scores, sums, indices, group, tid, lane, sg);
}

struct core_argmax_rows_args { uint n, rows; };

kernel void kernel_core_argmax_rows(
        constant core_argmax_rows_args &args,
        device const float *logits,
        device int *out_idx,
        uint3 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 threads [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x;
    if (row >= args.rows) return;
    device const float *x = logits + (ulong)row * args.n;
    float best = -1.0e30f;
    uint index = 0;
    for (uint i = tid; i < args.n; i += threads.x) {
        const uint b = as_type<uint>(x[i]);
        if ((b & 0x7fffffffu) > 0x7f800000u) continue;
        const float v = as_type<float>(b);
        if (v > best || (v == best && i < index)) { best = v; index = i; }
    }
    float top = simd_max(best);
    uint winner = simd_min(best == top ? index : 0xffffffffu);
    threadgroup float scores[32];
    threadgroup uint indices[32];
    if (!lane) { scores[sg] = top; indices[sg] = winner; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        const uint groups = min((uint)threads.x / 32u, 32u);
        best = lane < groups ? scores[lane] : -1.0e30f;
        index = lane < groups ? indices[lane] : 0u;
        top = simd_max(best);
        winner = simd_min(best == top ? index : 0xffffffffu);
        if (!lane) out_idx[row] = (int)winner;
    }
}

kernel void kernel_core_q8_concat(
    constant ds4_metal_args_mul_mv &a, constant ds4_metal_args_mul_mv &b,
    device const char *wa, device const char *wb, device const char *x,
    device char *oa, device char *ob, threadgroup char *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint first = (a.ne01 + 1) / 2;
    if (group.x < first) kernel_mul_mv_q8_0_f32_impl<2, constant ds4_metal_args_mul_mv &>(a, wa, x, oa, shared, group, lane, sg);
    else { group.x -= first; kernel_mul_mv_q8_0_f32_impl<2, constant ds4_metal_args_mul_mv &>(b, wb, x, ob, shared, group, lane, sg); }
}

#define DS4_CORE_Q8_CONCAT_TOK(T_) DS4_CORE_Q8_CONCAT_TOK_RB(T_, , false) DS4_CORE_Q8_CONCAT_TOK_RB(T_, _rbf16, true)
#define DS4_CORE_Q8_CONCAT_TOK_RB(T_, S_, RB_) \
[[host_name("kernel_core_q8_concat_tok" #T_ #S_)]] \
kernel void kernel_core_q8_concat_tok##T_##S_( \
    constant ds4_metal_args_mul_mv &a, constant ds4_metal_args_mul_mv &b, \
    device const char *wa, device const char *wb, device const char *x, \
    device char *oa, device char *ob, threadgroup char *shared [[threadgroup(0)]], \
    uint3 group [[threadgroup_position_in_grid]], \
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    const uint first = (a.ne01 + N_R0_Q8_0 - 1) / N_R0_Q8_0; \
    if (group.x < first) kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T_, RB_>(a, (uint)a.ne0, wa, x, oa, shared, group, lane, sg); \
    else { group.x -= first; kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T_, RB_>(b, (uint)b.ne0, wb, x, ob, shared, group, lane, sg); } \
}

DS4_CORE_Q8_CONCAT_TOK(2) DS4_CORE_Q8_CONCAT_TOK(3) DS4_CORE_Q8_CONCAT_TOK(4) DS4_CORE_Q8_CONCAT_TOK(5)
DS4_CORE_Q8_CONCAT_TOK(6) DS4_CORE_Q8_CONCAT_TOK(7) DS4_CORE_Q8_CONCAT_TOK(8)

struct ds4_core_args_mv_join4 {
    uint32_t end[4];
    uint32_t q6_k[4];
};

kernel void kernel_core_mv_join4(
    constant ds4_core_args_mv_join4 &join,
    constant ds4_metal_args_mul_mv &a0, constant ds4_metal_args_mul_mv &a1,
    constant ds4_metal_args_mul_mv &a2, constant ds4_metal_args_mul_mv &a3,
    device const char *w0, device const char *w1, device const char *w2, device const char *w3,
    device const char *x0, device const char *x1, device const char *x2, device const char *x3,
    device char *o0, device char *o1, device char *o2, device char *o3,
    threadgroup char *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint at = group.x;
    const uint which = (at >= join.end[0] ? 1u : 0u) + (at >= join.end[1] ? 1u : 0u) + (at >= join.end[2] ? 1u : 0u);
    ds4_metal_args_mul_mv args = a0;
    device const char *w = w0;
    device const char *x = x0;
    device char *o = o0;
    if (which == 1u) { args = a1; w = w1; x = x1; o = o1; }
    else if (which == 2u) { args = a2; w = w2; x = x2; o = o2; }
    else if (which == 3u) { args = a3; w = w3; x = x3; o = o3; }
    const uint3 own = uint3(which ? at - join.end[which - 1u] : at, 0u, 0u);
    if (join.q6_k[which]) kernel_mul_mv_q6_K_f32_impl<2, ds4_metal_args_mul_mv>(args, w, x, o, shared, own, lane, sg);
    else kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, ds4_metal_args_mul_mv>(args, w, x, o, shared, own, lane, sg);
}

#define DS4_CORE_MV_JOIN4_TOK(T_) \
[[host_name("kernel_core_mv_join4_tok" #T_)]] \
kernel void kernel_core_mv_join4_tok##T_( \
    constant ds4_core_args_mv_join4 &join, \
    constant ds4_metal_args_mul_mv &a0, constant ds4_metal_args_mul_mv &a1, \
    constant ds4_metal_args_mul_mv &a2, constant ds4_metal_args_mul_mv &a3, \
    device const char *w0, device const char *w1, device const char *w2, device const char *w3, \
    device const char *x0, device const char *x1, device const char *x2, device const char *x3, \
    device char *o0, device char *o1, device char *o2, device char *o3, \
    threadgroup char *shared [[threadgroup(0)]], \
    uint3 group [[threadgroup_position_in_grid]], \
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    const uint at = group.x; \
    const uint which = (at >= join.end[0] ? 1u : 0u) + (at >= join.end[1] ? 1u : 0u) + (at >= join.end[2] ? 1u : 0u); \
    ds4_metal_args_mul_mv args = a0; \
    device const char *w = w0; \
    device const char *x = x0; \
    device char *o = o0; \
    if (which == 1u) { args = a1; w = w1; x = x1; o = o1; } \
    else if (which == 2u) { args = a2; w = w2; x = x2; o = o2; } \
    else if (which == 3u) { args = a3; w = w3; x = x3; o = o3; } \
    const uint3 own = uint3(which ? at - join.end[which - 1u] : at, 0u, 0u); \
    kernel_mul_mv_q8_0_f32_tok_impl<N_R0_Q8_0, T_, false, ds4_metal_args_mul_mv>( \
        args, (uint)args.ne0, w, x, o, shared, own, lane, sg); \
}

DS4_CORE_MV_JOIN4_TOK(2) DS4_CORE_MV_JOIN4_TOK(3) DS4_CORE_MV_JOIN4_TOK(4) DS4_CORE_MV_JOIN4_TOK(5)
DS4_CORE_MV_JOIN4_TOK(6) DS4_CORE_MV_JOIN4_TOK(7) DS4_CORE_MV_JOIN4_TOK(8)

#define DS4_CORE_MV_JOIN4_Q4_K_TOK(T_) \
[[host_name("kernel_core_mv_join4_q4_K_tok" #T_)]] \
kernel void kernel_core_mv_join4_q4_K_tok##T_( \
    constant ds4_core_args_mv_join4 &join, \
    constant ds4_metal_args_mul_mv &a0, constant ds4_metal_args_mul_mv &a1, \
    constant ds4_metal_args_mul_mv &a2, constant ds4_metal_args_mul_mv &a3, \
    device const char *w0, device const char *w1, device const char *w2, device const char *w3, \
    device const char *x0, device const char *x1, device const char *x2, device const char *x3, \
    device char *o0, device char *o1, device char *o2, device char *o3, \
    uint3 group [[threadgroup_position_in_grid]], \
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    const uint at = group.x; \
    const uint which = (at >= join.end[0] ? 1u : 0u) + (at >= join.end[1] ? 1u : 0u) + (at >= join.end[2] ? 1u : 0u); \
    ds4_metal_args_mul_mv args = a0; \
    device const char *w = w0; \
    device const char *x = x0; \
    device char *o = o0; \
    if (which == 1u) { args = a1; w = w1; x = x1; o = o1; } \
    else if (which == 2u) { args = a2; w = w2; x = x2; o = o2; } \
    else if (which == 3u) { args = a3; w = w3; x = x3; o = o3; } \
    const uint3 own = uint3(which ? at - join.end[which - 1u] : at, 0u, 0u); \
    const uint64_t t0 = (uint64_t)group.y * (uint64_t)(T_); \
    kernel_mul_mv_q4_K_f32_tok_impl<T_, ds4_metal_args_mul_mv>( \
        args, w, x + t0 * args.nb11, o + t0 * (uint64_t)args.ne0 * sizeof(float), own, lane, sg); \
}

DS4_CORE_MV_JOIN4_Q4_K_TOK(1) DS4_CORE_MV_JOIN4_Q4_K_TOK(2) DS4_CORE_MV_JOIN4_Q4_K_TOK(3)

struct ds4_core_args_fill_causal_keys {
    uint32_t at;
    uint32_t n;
    uint32_t n_keys;
    uint32_t has_ac;
};

kernel void kernel_core_fill_causal_keys(
        constant ds4_core_args_fill_causal_keys &args,
        device uint32_t *k0,
        device uint32_t *k1,
        device uint32_t *k2,
        device uint32_t *ac_sel,
        uint gid [[thread_position_in_grid]]) {
    const uint kw = args.at + args.n;
    const uint total = args.n * kw;
    if (gid >= total) return;
    const uint q = gid / kw;
    const uint c = gid % kw;
    const uint val = c < args.at ? c : (c <= args.at + q ? c : 0xffffffffu);
    k0[gid] = val;
    if (args.n_keys >= 2u) k1[gid] = val;
    if (args.n_keys >= 3u) k2[gid] = val;
    if (args.has_ac && q == 0u && c < args.at) ac_sel[c] = c;
}
