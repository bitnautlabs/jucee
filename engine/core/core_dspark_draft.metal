struct ds4_dspark_draft_args {
    uint32_t n_embd;
    uint32_t rank;
    uint32_t vocab;
    uint32_t draft;
    int32_t  first_prev;
    float    conf_min;
    uint32_t min_len;
    float    conf_min0;
    float    cal_a;
    float    cal_b;
    float    cal_tau;
    float    conf_bias;
};

struct ds4_dspark_draft_state {
    int32_t  prev;
    uint32_t stopped;
    uint32_t produced;
    float    conf0;
    uint32_t stop_next;
    int32_t  tokens[15];
    float    xscale[64];
    char     xq[2048];
    float    confs[16];
    float    cum;
};

static inline float ds4_dspark_dot_q8_0_lane(
        device const uchar *row,
        threadgroup const char *xq,
        threadgroup const float *xscale,
        uint blocks,
        uint lane,
        uint parity) {
#pragma clang fp reassociate(off) contract(off)
    float acc = 0.0f;
    for (uint b = parity; b < blocks; b += 2u) {
        device const uchar *blk = row + (ulong)b * 34u;
        device const char *qs = (device const char *)(blk + 2);
        threadgroup const char *xb = xq + b * 32u;
        const float s = (float)(*(device const half *)blk) * xscale[b];
        int sum = 0;
        for (uint j = 0; j < 4; j++) {
            sum += (int)qs[4u * lane + j] * (int)xb[4u * lane + j];
            sum += (int)qs[16u + 4u * lane + j] * (int)xb[16u + 4u * lane + j];
        }
        acc = fma((float)sum, s, acc);
    }
    return acc;
}

kernel void kernel_dspark_draft_confidence(
        constant ds4_dspark_draft_args & args,
        device ds4_dspark_draft_state *st,
        device const float *hidden,
        device const uchar *markov_w1,
        device const uchar *conf_proj,
        threadgroup float *feat [[threadgroup(0)]],
        threadgroup char *fq [[threadgroup(1)]],
        threadgroup float *fs [[threadgroup(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint ntg [[threads_per_threadgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    if (args.draft != 0u && st->stopped != 0u) return;
    const int prev = args.draft == 0u ? args.first_prev : st->prev;
    const uint rank_blocks = args.rank / 32u;
    const uint feat_n = args.n_embd + args.rank;
    const uint feat_blocks = feat_n / 32u;

    device const uchar *w1row = markov_w1 + (ulong)prev * rank_blocks * 34u;
    for (uint i = tid; i < args.rank; i += ntg) {
        device const uchar *blk = w1row + (i / 32u) * 34u;
        const float d = (float)(*(device const half *)blk);
        feat[args.n_embd + i] = d * (float)((device const char *)(blk + 2))[i % 32u];
    }
    device const float *h = hidden + (ulong)args.draft * args.n_embd;
    for (uint i = tid; i < args.n_embd; i += ntg) feat[i] = h[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < feat_blocks; b += ntg) {
        threadgroup const float *x = feat + b * 32u;
        float amax = 0.0f;
        for (uint i = 0; i < 32u; i++) amax = fmax(fabs(x[i]), amax);
        const float d = amax * as_type<float>(0x3C010204u);
        const float id = d != 0.0f ? precise::divide(127.0f, amax) : d;
        fs[b] = d;
        for (uint i = 0; i < 32u; i++) {
            const int v = (int)rint(x[i] * id);
            fq[b * 32u + i] = (char)clamp(v, -128, 127);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < args.rank; i += ntg) st->xq[i] = fq[args.n_embd + i];
    for (uint b = tid; b < rank_blocks; b += ntg) st->xscale[b] = fs[args.n_embd / 32u + b];
    threadgroup float cpart[8];
    if (tid < 8u) cpart[tid] = ds4_dspark_dot_q8_0_lane(conf_proj, fq, fs, feat_blocks, tid & 3u, tid >> 2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const float conf = (((cpart[0] + cpart[4]) + (cpart[1] + cpart[5])) +
                            ((cpart[2] + cpart[6]) + (cpart[3] + cpart[7]))) + args.conf_bias;
        st->confs[args.draft] = conf;
        if (args.draft == 0u) {
            st->conf0 = conf;
            st->produced = 0u;
            st->prev = args.first_prev;
        }
        bool confident;
        if (args.cal_b != 0.0f) {
            const float p = 1.0f / (1.0f + precise::exp(-(args.cal_a + args.cal_b * conf)));
            const float cum = (args.draft == 0u ? 1.0f : st->cum) * p;
            st->cum = cum;
            confident = cum >= args.cal_tau;
        } else {
            confident = conf >= (args.draft == 0u ? args.conf_min0 : args.conf_min);
        }
        const bool stop_here = !(confident || args.draft < args.min_len);
        st->stopped = stop_here ? 1u : 0u;
        st->stop_next = confident ? 0u : (stop_here ? 2u : 1u);
    }
}

kernel void kernel_dspark_draft_argmax_partial(
        constant ds4_dspark_draft_args & args,
        device const ds4_dspark_draft_state *st,
        device const float *logits,
        device const uchar *markov_w2,
        device float2 *partial,
        threadgroup char *xq [[threadgroup(0)]],
        threadgroup float *xs [[threadgroup(1)]],
        threadgroup float *bv [[threadgroup(2)]],
        threadgroup uint *bi [[threadgroup(3)]],
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint ntg [[threads_per_threadgroup]],
        uint sgi [[simdgroup_index_in_threadgroup]],
        uint sl [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    if (st->stopped != 0u) return;
    const uint rank_blocks = args.rank / 32u;
    for (uint i = tid; i < args.rank; i += ntg) xq[i] = st->xq[i];
    for (uint b = tid; b < rank_blocks; b += ntg) xs[b] = st->xscale[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 3u;
    const uint row = tg * (ntg / 4u) + tid / 4u;
    float t = 0.0f;
    if (row < args.vocab) {
        device const uchar *rw = markov_w2 + (ulong)row * rank_blocks * 34u;
        t = ds4_dspark_dot_q8_0_lane(rw, xq, xs, rank_blocks, lane, 0u) +
            ds4_dspark_dot_q8_0_lane(rw, xq, xs, rank_blocks, lane, 1u);
    }
    const float pair = t + simd_shuffle_down(t, 1);
    const float dot = pair + simd_shuffle_down(pair, 2);
    float v = -FLT_MAX;
    uint idx = 0xffffffffu;
    if (lane == 0u && row < args.vocab) {
        v = logits[(ulong)args.draft * args.vocab + row] + dot;
        idx = row;
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(v, off);
        const uint oi = simd_shuffle_xor(idx, off);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    if (sl == 0u) {
        bv[sgi] = v;
        bi[sgi] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint k = 1; k < ntg / 32u; k++) {
            if (bv[k] > v || (bv[k] == v && bi[k] < idx)) {
                v = bv[k];
                idx = bi[k];
            }
        }
        partial[tg] = float2(v, as_type<float>(idx));
    }
}

kernel void kernel_dspark_draft_argmax_final(
        constant ds4_dspark_draft_args & args,
        device ds4_dspark_draft_state *st,
        device const float2 *partial,
        constant uint & n_partial,
        threadgroup float *bv [[threadgroup(0)]],
        threadgroup uint *bi [[threadgroup(1)]],
        uint tid [[thread_index_in_threadgroup]],
        uint ntg [[threads_per_threadgroup]]) {
    if (st->stopped != 0u) return;
    float v = -FLT_MAX;
    uint idx = 0xffffffffu;
    for (uint i = tid; i < n_partial; i += ntg) {
        const float pv = partial[i].x;
        const uint pi = as_type<uint>(partial[i].y);
        if (pv > v || (pv == v && pi < idx)) {
            v = pv;
            idx = pi;
        }
    }
    bv[tid] = v;
    bi[tid] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = ntg / 2u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = bv[tid + stride];
            const uint oi = bi[tid + stride];
            if (ov > bv[tid] || (ov == bv[tid] && oi < bi[tid])) {
                bv[tid] = ov;
                bi[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        const uint token = bi[0] < args.vocab ? bi[0] : 0u;
        st->tokens[args.draft] = (int)token;
        st->prev = (int)token;
        st->produced = args.draft + 1u;
        if (st->stop_next != 0u) st->stopped = 1u;
    }
}

kernel void kernel_dspark_draft_confidence_bf16(
        constant ds4_dspark_draft_args & args,
        device ds4_dspark_draft_state *st,
        device const float *hidden,
        device const ushort *markov_w1,
        device const float *conf_proj,
        threadgroup float *emb [[threadgroup(0)]],
        threadgroup float *part [[threadgroup(1)]],
        uint tid [[thread_index_in_threadgroup]],
        uint ntg [[threads_per_threadgroup]],
        uint sgi [[simdgroup_index_in_threadgroup]],
        uint sl [[thread_index_in_simdgroup]]) {
    if (args.draft != 0u && st->stopped != 0u) return;
    const int prev = args.draft == 0u ? args.first_prev : st->prev;
    device const ushort *w1row = markov_w1 + (ulong)prev * args.rank;
    device float *xf = (device float *)st->xq;
    for (uint i = tid; i < args.rank; i += ntg) {
        const float v = core_bf16_to_f32(w1row[i]);
        emb[i] = v;
        xf[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *h = hidden + (ulong)args.draft * args.n_embd;
    float acc = 0.0f;
    for (uint i = tid; i < args.n_embd; i += ntg) acc = fma(conf_proj[i], h[i], acc);
    for (uint i = tid; i < args.rank; i += ntg) acc = fma(conf_proj[args.n_embd + i], emb[i], acc);
    acc = simd_sum(acc);
    if (sl == 0u) part[sgi] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float conf = args.conf_bias;
        for (uint k = 0; k < ntg / 32u; k++) conf += part[k];
        st->confs[args.draft] = conf;
        if (args.draft == 0u) {
            st->conf0 = conf;
            st->produced = 0u;
            st->prev = args.first_prev;
        }
        bool confident;
        if (args.cal_b != 0.0f) {
            const float p = 1.0f / (1.0f + precise::exp(-(args.cal_a + args.cal_b * conf)));
            const float cum = (args.draft == 0u ? 1.0f : st->cum) * p;
            st->cum = cum;
            confident = cum >= args.cal_tau;
        } else {
            confident = conf >= (args.draft == 0u ? args.conf_min0 : args.conf_min);
        }
        const bool stop_here = !(confident || args.draft < args.min_len);
        st->stopped = stop_here ? 1u : 0u;
        st->stop_next = confident ? 0u : (stop_here ? 2u : 1u);
    }
}

kernel void kernel_dspark_draft_argmax_partial_bf16(
        constant ds4_dspark_draft_args & args,
        device const ds4_dspark_draft_state *st,
        device const float *logits,
        device const ushort *markov_w2,
        device float2 *partial,
        constant uint & rows_per_group,
        threadgroup float *emb [[threadgroup(0)]],
        threadgroup float *bv [[threadgroup(1)]],
        threadgroup uint *bi [[threadgroup(2)]],
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint ntg [[threads_per_threadgroup]],
        uint sgi [[simdgroup_index_in_threadgroup]],
        uint sl [[thread_index_in_simdgroup]]) {
    if (st->stopped != 0u) return;
    device const float *xf = (device const float *)st->xq;
    for (uint i = tid; i < args.rank; i += ntg) emb[i] = xf[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint groups = ntg / 32u;
    float v = -FLT_MAX;
    uint idx = 0xffffffffu;
    const uint row0 = (tg * groups + sgi) * rows_per_group;
    for (uint r = 0; r < rows_per_group; r++) {
        const uint row = row0 + r;
        if (row >= args.vocab) break;
        device const ushort4 *w = (device const ushort4 *)(markov_w2 + (ulong)row * args.rank);
        float acc = 0.0f;
        for (uint j = sl; j < args.rank / 4u; j += 32u) {
            const ushort4 q = w[j];
            const uint e = j * 4u;
            acc = fma(core_bf16_to_f32(q.x), emb[e], acc);
            acc = fma(core_bf16_to_f32(q.y), emb[e + 1u], acc);
            acc = fma(core_bf16_to_f32(q.z), emb[e + 2u], acc);
            acc = fma(core_bf16_to_f32(q.w), emb[e + 3u], acc);
        }
        acc = simd_sum(acc);
        const float s = logits[(ulong)args.draft * args.vocab + row] + acc;
        if (s > v || (s == v && row < idx)) {
            v = s;
            idx = row;
        }
    }
    if (sl == 0u) {
        bv[sgi] = v;
        bi[sgi] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint k = 1; k < groups; k++) {
            if (bv[k] > v || (bv[k] == v && bi[k] < idx)) {
                v = bv[k];
                idx = bi[k];
            }
        }
        partial[tg] = float2(v, as_type<float>(idx));
    }
}
