struct glm53_kda_args {
    uint n_heads;
    uint n_rows;
    float lower_bound;
    float norm_eps;
};

static __attribute__((noinline)) void glm53_kda_decode_head(
        constant glm53_kda_args &args,
        device const float   *q_in,
        device const float   *k_in,
        device const float   *v_in,
        device const float   *raw_gate,
        device const float   *raw_beta,
        device const float   *output_gate,
        device const float   *q_conv,
        device const float   *k_conv,
        device const float   *v_conv,
        device const float   *a_log,
        device const float   *dt_bias,
        device const float   *output_norm,
        device float         *conv_state,
        device float         *state,
        device float         *out,
        threadgroup float    *scratch,
        uint                  row,
        uint                  head,
        ushort                tid,
        ushort                lane,
        ushort                sg) {
    constexpr uint D = 128u;
    constexpr uint HISTORY = 3u;
    threadgroup float *sq = scratch;
    threadgroup float *sk = sq + D;
    threadgroup float *sd = sk + D;
    threadgroup float *sv = sd + D;
    threadgroup float *so = sv + D;
    threadgroup float *reduce_q = so + D;
    threadgroup float *reduce_k = reduce_q + 4u;
    threadgroup float *reduce_o = reduce_k + 4u;
    threadgroup float *beta_shared = reduce_o + 4u;

    const uint projection = args.n_heads * D;
    const uint channel = head * D + tid;
    const ulong input_base = (ulong)row * projection + head * D;

    if (tid < D) {
        float q_acc = 0.0f;
        float k_acc = 0.0f;
        float v_acc = 0.0f;
        device float *q_state = conv_state;
        device float *k_state = q_state + HISTORY * projection;
        device float *v_state = k_state + HISTORY * projection;
        for (uint w = 0; w < HISTORY; w++) {
            q_acc = fma(q_state[(ulong)w * projection + channel],
                        q_conv[(ulong)channel * 4u + w], q_acc);
            k_acc = fma(k_state[(ulong)w * projection + channel],
                        k_conv[(ulong)channel * 4u + w], k_acc);
            v_acc = fma(v_state[(ulong)w * projection + channel],
                        v_conv[(ulong)channel * 4u + w], v_acc);
        }
        const float q_new = q_in[input_base + tid];
        const float k_new = k_in[input_base + tid];
        const float v_new = v_in[input_base + tid];
        q_acc = fma(q_new, q_conv[(ulong)channel * 4u + 3u], q_acc);
        k_acc = fma(k_new, k_conv[(ulong)channel * 4u + 3u], k_acc);
        v_acc = fma(v_new, v_conv[(ulong)channel * 4u + 3u], v_acc);

        q_state[channel] = q_state[projection + channel];
        q_state[projection + channel] = q_state[2ul * projection + channel];
        q_state[2ul * projection + channel] = q_new;
        k_state[channel] = k_state[projection + channel];
        k_state[projection + channel] = k_state[2ul * projection + channel];
        k_state[2ul * projection + channel] = k_new;
        v_state[channel] = v_state[projection + channel];
        v_state[projection + channel] = v_state[2ul * projection + channel];
        v_state[2ul * projection + channel] = v_new;

        sq[tid] = q_acc / (1.0f + exp(-q_acc));
        sk[tid] = k_acc / (1.0f + exp(-k_acc));
        sv[tid] = v_acc / (1.0f + exp(-v_acc));
        const float gate = raw_gate[input_base + tid] + dt_bias[channel];
        sd[tid] = exp(args.lower_bound *
                      (1.0f / (1.0f + exp(-exp(a_log[head]) * gate))));
    }
    if (tid == 0u) {
        beta_shared[0] =
            1.0f / (1.0f + exp(-raw_beta[(ulong)row * args.n_heads + head]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup |
                       mem_flags::mem_device);

    if (tid < D) {
        float q_sumsq = sq[tid] * sq[tid];
        float k_sumsq = sk[tid] * sk[tid];
        q_sumsq = simd_sum(q_sumsq);
        k_sumsq = simd_sum(k_sumsq);
        if (lane == 0u) {
            reduce_q[sg] = q_sumsq;
            reduce_k[sg] = k_sumsq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D) {
        float q_total = lane < 4u ? reduce_q[lane] : 0.0f;
        float k_total = lane < 4u ? reduce_k[lane] : 0.0f;
        q_total = simd_sum(q_total);
        k_total = simd_sum(k_total);
        const float q_scale = rsqrt(q_total + 1.0e-6f) * 0x1.6a09e6p-4f;
        const float k_scale = rsqrt(k_total + 1.0e-6f);
        sq[tid] *= q_scale;
        sk[tid] *= k_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k0 = lane * 4u;
    const float4 q4 = *((threadgroup float4 *)(sq + k0));
    const float4 k4 = *((threadgroup float4 *)(sk + k0));
    const float4 decay4 = *((threadgroup float4 *)(sd + k0));
    const float beta = beta_shared[0];
    const ulong state_head = (ulong)head * D * D;
    const uint v_base = (uint)sg * 16u;

    for (uint off = 0u; off < 16u; off += 4u) {
        const uint v0 = v_base + off;
        device float4 *p0 = (device float4 *)(state + state_head + (ulong)(v0 + 0u) * D + k0);
        device float4 *p1 = (device float4 *)(state + state_head + (ulong)(v0 + 1u) * D + k0);
        device float4 *p2 = (device float4 *)(state + state_head + (ulong)(v0 + 2u) * D + k0);
        device float4 *p3 = (device float4 *)(state + state_head + (ulong)(v0 + 3u) * D + k0);
        float4 h0 = *p0 * decay4;
        float4 h1 = *p1 * decay4;
        float4 h2 = *p2 * decay4;
        float4 h3 = *p3 * decay4;
        const float hk0 = simd_sum(dot(h0, k4));
        const float hk1 = simd_sum(dot(h1, k4));
        const float hk2 = simd_sum(dot(h2, k4));
        const float hk3 = simd_sum(dot(h3, k4));
        h0 = fma(k4, float4((sv[v0 + 0u] - hk0) * beta), h0);
        h1 = fma(k4, float4((sv[v0 + 1u] - hk1) * beta), h1);
        h2 = fma(k4, float4((sv[v0 + 2u] - hk2) * beta), h2);
        h3 = fma(k4, float4((sv[v0 + 3u] - hk3) * beta), h3);
        *p0 = h0;
        *p1 = h1;
        *p2 = h2;
        *p3 = h3;
        const float hq0 = simd_sum(dot(h0, q4));
        const float hq1 = simd_sum(dot(h1, q4));
        const float hq2 = simd_sum(dot(h2, q4));
        const float hq3 = simd_sum(dot(h3, q4));
        if (lane == 0u) {
            so[v0 + 0u] = hq0;
            so[v0 + 1u] = hq1;
            so[v0 + 2u] = hq2;
            so[v0 + 3u] = hq3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup |
                       mem_flags::mem_device);

    if (tid < D) {
        float o_sumsq = so[tid] * so[tid];
        o_sumsq = simd_sum(o_sumsq);
        if (lane == 0u) reduce_o[sg] = o_sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D) {
        float o_total = lane < 4u ? reduce_o[lane] : 0.0f;
        o_total = simd_sum(o_total);
        const float o_scale = rsqrt(o_total / (float)D + args.norm_eps);
        const ulong index = input_base + tid;
        const float gate =
            1.0f / (1.0f + exp(-output_gate[index]));
        out[index] = so[tid] * o_scale * output_norm[tid] * gate;
    }
}

/* layer: own: GLM-5.3's KDA recurrence, its gated delta rule over one session's state */
kernel void kernel_glm53_kda_decode(
        constant glm53_kda_args &args,
        device const float   *q_in,
        device const float   *k_in,
        device const float   *v_in,
        device const float   *raw_gate,
        device const float   *raw_beta,
        device const float   *output_gate,
        device const float   *q_conv,
        device const float   *k_conv,
        device const float   *v_conv,
        device const float   *a_log,
        device const float   *dt_bias,
        device const float   *output_norm,
        device float         *conv_state,
        device float         *state,
        device float         *out,
        threadgroup float    *scratch [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    constexpr uint HISTORY = 3u;
    const uint row = tgpig.x;
    const uint head = tgpig.y;
    if (row >= args.n_rows || head >= args.n_heads) return;
    const uint projection = args.n_heads * D;
    glm53_kda_decode_head(args, q_in, k_in, v_in, raw_gate, raw_beta, output_gate, q_conv, k_conv, v_conv, a_log,
                          dt_bias, output_norm, conv_state + (ulong)row * (3ul * HISTORY * projection),
                          state + (ulong)row * args.n_heads * D * D, out, scratch, row, head, tid, lane, sg);
}

/* layer: own: GLM-5.3's KDA recurrence, each row its own session's conv and recurrent state */
kernel void kernel_glm53_kda_decode_sessions(
        constant glm53_kda_args &args,
        device const float   *q_in,
        device const float   *k_in,
        device const float   *v_in,
        device const float   *raw_gate,
        device const float   *raw_beta,
        device const float   *output_gate,
        device const float   *q_conv,
        device const float   *k_conv,
        device const float   *v_conv,
        device const float   *a_log,
        device const float   *dt_bias,
        device const float   *output_norm,
        constant ulong       *conv_rows,
        constant ulong       *state_rows,
        device float         *out,
        threadgroup float    *scratch [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig.x;
    const uint head = tgpig.y;
    if (row >= args.n_rows || head >= args.n_heads) return;
    glm53_kda_decode_head(args, q_in, k_in, v_in, raw_gate, raw_beta, output_gate, q_conv, k_conv, v_conv, a_log,
                          dt_bias, output_norm, core_row_floats(conv_rows, row), core_row_floats(state_rows, row),
                          out, scratch, row, head, tid, lane, sg);
}

kernel void kernel_glm53_kda_prefill_prepare(
        constant glm53_kda_args &args,
        device float         *q,
        device float         *k,
        device float         *v,
        device float         *raw_gate,
        device const float   *q_conv,
        device const float   *k_conv,
        device const float   *v_conv,
        device const float   *a_log,
        device const float   *dt_bias,
        device float         *conv_state,
        threadgroup float    *scratch [[threadgroup(0)]],
        uint head [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    constexpr uint HISTORY = 3u;
    if (head >= args.n_heads) return;
    threadgroup float *sq = scratch;
    threadgroup float *sk = sq + D;
    threadgroup float *reduce_q = sk + D;
    threadgroup float *reduce_k = reduce_q + 4u;
    const uint projection = args.n_heads * D;
    const uint channel = head * D + tid;
    device float *q_state = conv_state;
    device float *k_state = q_state + HISTORY * projection;
    device float *v_state = k_state + HISTORY * projection;

    for (uint token = 0; token < args.n_rows; token++) {
        const ulong index = (ulong)token * projection + channel;
        float q_acc = 0.0f;
        float k_acc = 0.0f;
        float v_acc = 0.0f;
        for (uint w = 0; w < HISTORY; w++) {
            q_acc = fma(q_state[(ulong)w * projection + channel],
                        q_conv[(ulong)channel * 4u + w], q_acc);
            k_acc = fma(k_state[(ulong)w * projection + channel],
                        k_conv[(ulong)channel * 4u + w], k_acc);
            v_acc = fma(v_state[(ulong)w * projection + channel],
                        v_conv[(ulong)channel * 4u + w], v_acc);
        }
        const float q_new = q[index];
        const float k_new = k[index];
        const float v_new = v[index];
        q_acc = fma(q_new, q_conv[(ulong)channel * 4u + 3u], q_acc);
        k_acc = fma(k_new, k_conv[(ulong)channel * 4u + 3u], k_acc);
        v_acc = fma(v_new, v_conv[(ulong)channel * 4u + 3u], v_acc);
        q_state[channel] = q_state[projection + channel];
        q_state[projection + channel] = q_state[2ul * projection + channel];
        q_state[2ul * projection + channel] = q_new;
        k_state[channel] = k_state[projection + channel];
        k_state[projection + channel] = k_state[2ul * projection + channel];
        k_state[2ul * projection + channel] = k_new;
        v_state[channel] = v_state[projection + channel];
        v_state[projection + channel] = v_state[2ul * projection + channel];
        v_state[2ul * projection + channel] = v_new;

        sq[tid] = q_acc / (1.0f + exp(-q_acc));
        sk[tid] = k_acc / (1.0f + exp(-k_acc));
        v[index] = v_acc / (1.0f + exp(-v_acc));
        const float gate = raw_gate[index] + dt_bias[channel];
        raw_gate[index] = exp(args.lower_bound *
            (1.0f / (1.0f + exp(-exp(a_log[head]) * gate))));
        threadgroup_barrier(mem_flags::mem_threadgroup |
                           mem_flags::mem_device);

        float q_sumsq = simd_sum(sq[tid] * sq[tid]);
        float k_sumsq = simd_sum(sk[tid] * sk[tid]);
        if (lane == 0u) {
            reduce_q[sg] = q_sumsq;
            reduce_k[sg] = k_sumsq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q_total = lane < 4u ? reduce_q[lane] : 0.0f;
        float k_total = lane < 4u ? reduce_k[lane] : 0.0f;
        q_total = simd_sum(q_total);
        k_total = simd_sum(k_total);
        const float q_scale = rsqrt(q_total + 1.0e-6f) * 0x1.6a09e6p-4f;
        const float k_scale = rsqrt(k_total + 1.0e-6f);
        q[index] = sq[tid] * q_scale;
        k[index] = sk[tid] * k_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup |
                           mem_flags::mem_device);
    }
}

kernel void kernel_glm53_kda_prefill_recurrence(
        constant glm53_kda_args &args,
        device const float   *q,
        device const float   *k,
        device const float   *v,
        device const float   *decay,
        device const float   *raw_beta,
        device float         *state,
        device float         *out,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    const uint head = tgpig.x;
    const uint value = tgpig.y * 4u + sg;
    if (head >= args.n_heads || value >= D) return;
    const uint projection = args.n_heads * D;
    const uint k0 = lane * 4u;
    device float4 *state_ptr = (device float4 *)(
        state + ((ulong)head * D + value) * D + k0);
    float4 h = *state_ptr;

    for (uint token = 0; token < args.n_rows; token++) {
        const ulong base = (ulong)token * projection + head * D;
        const float4 q4 = *((device const float4 *)(q + base + k0));
        const float4 k4 = *((device const float4 *)(k + base + k0));
        const float4 decay4 =
            *((device const float4 *)(decay + base + k0));
        h *= decay4;
        const float hk = simd_sum(dot(h, k4));
        const float beta = 1.0f /
            (1.0f + exp(-raw_beta[(ulong)token * args.n_heads + head]));
        const float delta_v = (v[base + value] - hk) * beta;
        h = fma(k4, float4(delta_v), h);
        const float result = simd_sum(dot(h, q4));
        if (lane == 0u) out[base + value] = result;
    }
    *state_ptr = h;
}

kernel void kernel_glm53_kda_prefill_output(
        constant glm53_kda_args &args,
        device float         *out,
        device const float   *output_gate,
        device const float   *output_norm,
        threadgroup float    *partial [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    const uint token = tgpig.x;
    const uint head = tgpig.y;
    if (token >= args.n_rows || head >= args.n_heads) return;
    const uint projection = args.n_heads * D;
    const ulong base = (ulong)token * projection + head * D;
    const float raw = out[base + tid];
    float sumsq = simd_sum(raw * raw);
    if (lane == 0u) partial[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = lane < 4u ? partial[lane] : 0.0f;
    total = simd_sum(total);
    const float scale = rsqrt(total / (float)D + args.norm_eps);
    const float gate = 1.0f / (1.0f + exp(-output_gate[base + tid]));
    out[base + tid] = raw * scale * output_norm[tid] * gate;
}

/* layer: own: GLM-5.3's KDA gated output norm, with the half rows its output projection reads */
kernel void kernel_glm53_kda_prefill_output_half(
        constant glm53_kda_args &args,
        device float         *out,
        device const float   *output_gate,
        device const float   *output_norm,
        device half          *out_half,
        threadgroup float    *partial [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    const uint token = tgpig.x;
    const uint head = tgpig.y;
    if (token >= args.n_rows || head >= args.n_heads) return;
    const uint projection = args.n_heads * D;
    const ulong base = (ulong)token * projection + head * D;
    const float raw = out[base + tid];
    float sumsq = simd_sum(raw * raw);
    if (lane == 0u) partial[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = lane < 4u ? partial[lane] : 0.0f;
    total = simd_sum(total);
    const float scale = rsqrt(total / (float)D + args.norm_eps);
    const float gate = 1.0f / (1.0f + exp(-output_gate[base + tid]));
    const float value = raw * scale * output_norm[tid] * gate;
    out[base + tid] = value;
    out_half[base + tid] = (half)value;
}

kernel void kernel_glm53_kda_prefill_conv(
        constant glm53_kda_args &args,
        device const float   *q,
        device const float   *k,
        device const float   *v,
        device float         *raw_gate,
        device const float   *q_conv,
        device const float   *k_conv,
        device const float   *v_conv,
        device const float   *a_log,
        device const float   *dt_bias,
        device const float   *conv_state,
        device float         *qo,
        device float         *ko,
        device float         *vo,
        threadgroup float    *scratch [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    constexpr uint HISTORY = 3u;
    constexpr uint TB = 8u;
    const uint tok0 = tgpig.x * TB;
    const uint head = tgpig.y;
    if (tok0 >= args.n_rows || head >= args.n_heads) return;
    threadgroup float *reduce_q = scratch;
    threadgroup float *reduce_k = reduce_q + 4u;
    const uint projection = args.n_heads * D;
    const uint channel = head * D + tid;
    device const float *q_state = conv_state;
    device const float *k_state = q_state + HISTORY * projection;
    device const float *v_state = k_state + HISTORY * projection;

    const float4 qw = *(device const float4 *)(q_conv + (ulong)channel * 4u);
    const float4 kw = *(device const float4 *)(k_conv + (ulong)channel * 4u);
    const float4 vw = *(device const float4 *)(v_conv + (ulong)channel * 4u);
    const float exp_a = exp(a_log[head]);
    const float dtb = dt_bias[channel];

    float qh0, qh1, qh2, kh0, kh1, kh2, vh0, vh1, vh2;
    {
        const int s0 = (int)tok0 - 3, s1 = (int)tok0 - 2, s2 = (int)tok0 - 1;
        if (s0 >= 0) {
            const ulong at = (ulong)s0 * projection + channel;
            qh0 = q[at]; kh0 = k[at]; vh0 = v[at];
        } else {
            const ulong at = (ulong)(3 + s0) * projection + channel;
            qh0 = q_state[at]; kh0 = k_state[at]; vh0 = v_state[at];
        }
        if (s1 >= 0) {
            const ulong at = (ulong)s1 * projection + channel;
            qh1 = q[at]; kh1 = k[at]; vh1 = v[at];
        } else {
            const ulong at = (ulong)(3 + s1) * projection + channel;
            qh1 = q_state[at]; kh1 = k_state[at]; vh1 = v_state[at];
        }
        if (s2 >= 0) {
            const ulong at = (ulong)s2 * projection + channel;
            qh2 = q[at]; kh2 = k[at]; vh2 = v[at];
        } else {
            const ulong at = (ulong)(3 + s2) * projection + channel;
            qh2 = q_state[at]; kh2 = k_state[at]; vh2 = v_state[at];
        }
    }

    const uint tok_end = min(args.n_rows, tok0 + TB);
    for (uint token = tok0; token < tok_end; token++) {
        const ulong index = (ulong)token * projection + channel;
        const float qcur = q[index], kcur = k[index], vcur = v[index];
        float q_acc = fma(qh0, qw.x, 0.0f);
        q_acc = fma(qh1, qw.y, q_acc);
        q_acc = fma(qh2, qw.z, q_acc);
        q_acc = fma(qcur, qw.w, q_acc);
        float k_acc = fma(kh0, kw.x, 0.0f);
        k_acc = fma(kh1, kw.y, k_acc);
        k_acc = fma(kh2, kw.z, k_acc);
        k_acc = fma(kcur, kw.w, k_acc);
        float v_acc = fma(vh0, vw.x, 0.0f);
        v_acc = fma(vh1, vw.y, v_acc);
        v_acc = fma(vh2, vw.z, v_acc);
        v_acc = fma(vcur, vw.w, v_acc);
        qh0 = qh1; qh1 = qh2; qh2 = qcur;
        kh0 = kh1; kh1 = kh2; kh2 = kcur;
        vh0 = vh1; vh1 = vh2; vh2 = vcur;

        const float sqv = q_acc / (1.0f + exp(-q_acc));
        const float skv = k_acc / (1.0f + exp(-k_acc));
        vo[index] = v_acc / (1.0f + exp(-v_acc));
        const float gate = raw_gate[index] + dtb;
        raw_gate[index] = exp(args.lower_bound * (1.0f / (1.0f + exp(-exp_a * gate))));

        const float q_sumsq = simd_sum(sqv * sqv);
        const float k_sumsq = simd_sum(skv * skv);
        if (lane == 0u) {
            reduce_q[sg] = q_sumsq;
            reduce_k[sg] = k_sumsq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q_total = lane < 4u ? reduce_q[lane] : 0.0f;
        float k_total = lane < 4u ? reduce_k[lane] : 0.0f;
        q_total = simd_sum(q_total);
        k_total = simd_sum(k_total);
        const float q_scale = rsqrt(q_total + 1.0e-6f) * 0x1.6a09e6p-4f;
        const float k_scale = rsqrt(k_total + 1.0e-6f);
        qo[index] = sqv * q_scale;
        ko[index] = skv * k_scale;
        if (token + 1u < tok_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_glm53_kda_prefill_conv_state(
        constant glm53_kda_args &args,
        device const float   *q,
        device const float   *k,
        device const float   *v,
        device float         *conv_state,
        uint gid [[thread_position_in_grid]]) {
    constexpr uint D = 128u;
    constexpr uint HISTORY = 3u;
    const uint projection = args.n_heads * D;
    if (gid >= 3u * projection) return;
    const uint which = gid / projection;
    const uint channel = gid % projection;
    device const float *x = which == 0u ? q : which == 1u ? k : v;
    device float *rows = conv_state + (ulong)which * HISTORY * projection;
    float old_rows[HISTORY];
    for (uint w = 0; w < HISTORY; w++) old_rows[w] = rows[(ulong)w * projection + channel];
    for (uint w = 0; w < HISTORY; w++) {
        const int src = (int)args.n_rows - (int)HISTORY + (int)w;
        rows[(ulong)w * projection + channel] = src >= 0
            ? x[(ulong)src * projection + channel]
            : old_rows[w + args.n_rows];
    }
}

#define KDA_TB 8u
#define KDA_ROWS 4u
#define KDA_TG_ROWS 16u
kernel void kernel_glm53_kda_prefill_recurrence_rows(
        constant glm53_kda_args &args,
        device const float   *q,
        device const float   *k,
        device const float   *v,
        device const float   *decay,
        device const float   *raw_beta,
        device float         *state,
        device float         *out,
        threadgroup float4   *stage [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    constexpr uint ROWS = KDA_ROWS;
    constexpr uint TG_ROWS = KDA_TG_ROWS;
    constexpr uint THREADS = TG_ROWS / ROWS * 32u;
    const uint head = tgpig.x;
    if (head >= args.n_heads) return;
    const uint row_base = tgpig.y * TG_ROWS;
    const uint row0 = row_base + sg * ROWS;
    const uint projection = args.n_heads * D;
    threadgroup float4 *sq = stage;
    threadgroup float4 *sk = sq + KDA_TB * 32u;
    threadgroup float4 *sd = sk + KDA_TB * 32u;
    threadgroup float  *sv = (threadgroup float *)(sd + KDA_TB * 32u);
    threadgroup float  *sb = sv + KDA_TB * TG_ROWS;
    device float4 *state_rows = (device float4 *)(state + ((ulong)head * D + row0) * D) + lane;
    float4 h[ROWS];
    for (uint r = 0; r < ROWS; r++) h[r] = state_rows[r * 32u];

    for (uint t0 = 0; t0 < args.n_rows; t0 += KDA_TB) {
        const uint nb = min(KDA_TB, args.n_rows - t0);
        for (uint i = tid; i < nb * 96u; i += THREADS) {
            const uint t = i / 96u, j = i % 96u, which = j / 32u, c = j % 32u;
            const ulong at = (ulong)(t0 + t) * projection + head * D + c * 4u;
            device const float *src = which == 0u ? q : which == 1u ? k : decay;
            threadgroup float4 *dst = which == 0u ? sq : which == 1u ? sk : sd;
            dst[t * 32u + c] = *((device const float4 *)(src + at));
        }
        for (uint i = tid; i < nb * TG_ROWS; i += THREADS) {
            const uint t = i / TG_ROWS, r = i % TG_ROWS;
            sv[t * TG_ROWS + r] = v[(ulong)(t0 + t) * projection + head * D + row_base + r];
        }
        if (tid < nb) sb[tid] = raw_beta[(ulong)(t0 + tid) * args.n_heads + head];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < nb; t++) {
            const float4 q4 = sq[t * 32u + lane];
            const float4 k4 = sk[t * 32u + lane];
            const float4 decay4 = sd[t * 32u + lane];
            const float beta = 1.0f / (1.0f + exp(-sb[t]));
            const ulong base = (ulong)(t0 + t) * projection + head * D;
            for (uint r = 0; r < ROWS; r++) {
                h[r] *= decay4;
                const float hk = simd_sum(dot(h[r], k4));
                const float delta_v = (sv[t * TG_ROWS + sg * ROWS + r] - hk) * beta;
                h[r] = fma(k4, float4(delta_v), h[r]);
                const float result = simd_sum(dot(h[r], q4));
                if (lane == 0u) out[base + row0 + r] = result;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < ROWS; r++) state_rows[r * 32u] = h[r];
}

/* layer: own: GLM-5.3's KDA preparation over a verify window's rows: the entry convolution window stays in its slot, the window after the rows goes to the other slot, and the rows' raw inputs are kept for a keep */
kernel void kernel_glm53_kda_window_prepare(
        constant glm53_kda_args &args,
        device float         *q,
        device float         *k,
        device float         *v,
        device float         *raw_gate,
        device const float   *q_conv,
        device const float   *k_conv,
        device const float   *v_conv,
        device const float   *a_log,
        device const float   *dt_bias,
        device const float   *conv_entry,
        device float         *conv_state,
        device const float   *raw_beta,
        constant uint        &keep_raw,
        device float         *kept_q,
        device float         *kept_k,
        device float         *kept_v,
        device float         *kept_gate,
        device float         *kept_beta,
        threadgroup float    *scratch [[threadgroup(0)]],
        uint head [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    constexpr uint HISTORY = 3u;
    if (head >= args.n_heads) return;
    threadgroup float *sq = scratch;
    threadgroup float *sk = sq + D;
    threadgroup float *reduce_q = sk + D;
    threadgroup float *reduce_k = reduce_q + 4u;
    const uint projection = args.n_heads * D;
    const uint channel = head * D + tid;
    for (uint w = 0; w < 3u * HISTORY; w++) {
        conv_state[(ulong)w * projection + channel] = conv_entry[(ulong)w * projection + channel];
    }
    device float *q_state = conv_state;
    device float *k_state = q_state + HISTORY * projection;
    device float *v_state = k_state + HISTORY * projection;

    for (uint token = 0; token < args.n_rows; token++) {
        const ulong index = (ulong)token * projection + channel;
        if (keep_raw != 0u) {
            kept_q[index] = q[index];
            kept_k[index] = k[index];
            kept_v[index] = v[index];
            kept_gate[index] = raw_gate[index];
            if (tid == 0u) {
                kept_beta[(ulong)token * args.n_heads + head] = raw_beta[(ulong)token * args.n_heads + head];
            }
        }
        float q_acc = 0.0f;
        float k_acc = 0.0f;
        float v_acc = 0.0f;
        for (uint w = 0; w < HISTORY; w++) {
            q_acc = fma(q_state[(ulong)w * projection + channel],
                        q_conv[(ulong)channel * 4u + w], q_acc);
            k_acc = fma(k_state[(ulong)w * projection + channel],
                        k_conv[(ulong)channel * 4u + w], k_acc);
            v_acc = fma(v_state[(ulong)w * projection + channel],
                        v_conv[(ulong)channel * 4u + w], v_acc);
        }
        const float q_new = q[index];
        const float k_new = k[index];
        const float v_new = v[index];
        q_acc = fma(q_new, q_conv[(ulong)channel * 4u + 3u], q_acc);
        k_acc = fma(k_new, k_conv[(ulong)channel * 4u + 3u], k_acc);
        v_acc = fma(v_new, v_conv[(ulong)channel * 4u + 3u], v_acc);
        q_state[channel] = q_state[projection + channel];
        q_state[projection + channel] = q_state[2ul * projection + channel];
        q_state[2ul * projection + channel] = q_new;
        k_state[channel] = k_state[projection + channel];
        k_state[projection + channel] = k_state[2ul * projection + channel];
        k_state[2ul * projection + channel] = k_new;
        v_state[channel] = v_state[projection + channel];
        v_state[projection + channel] = v_state[2ul * projection + channel];
        v_state[2ul * projection + channel] = v_new;

        sq[tid] = q_acc / (1.0f + exp(-q_acc));
        sk[tid] = k_acc / (1.0f + exp(-k_acc));
        v[index] = v_acc / (1.0f + exp(-v_acc));
        const float gate = raw_gate[index] + dt_bias[channel];
        raw_gate[index] = exp(args.lower_bound *
            (1.0f / (1.0f + exp(-exp(a_log[head]) * gate))));
        threadgroup_barrier(mem_flags::mem_threadgroup |
                           mem_flags::mem_device);

        float q_sumsq = simd_sum(sq[tid] * sq[tid]);
        float k_sumsq = simd_sum(sk[tid] * sk[tid]);
        if (lane == 0u) {
            reduce_q[sg] = q_sumsq;
            reduce_k[sg] = k_sumsq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q_total = lane < 4u ? reduce_q[lane] : 0.0f;
        float k_total = lane < 4u ? reduce_k[lane] : 0.0f;
        q_total = simd_sum(q_total);
        k_total = simd_sum(k_total);
        const float q_scale = rsqrt(q_total + 1.0e-6f) * 0x1.6a09e6p-4f;
        const float k_scale = rsqrt(k_total + 1.0e-6f);
        q[index] = sq[tid] * q_scale;
        k[index] = sk[tid] * k_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup |
                           mem_flags::mem_device);
    }
}

/* layer: own: GLM-5.3's KDA recurrence over a verify window's rows: the state read from its slot, the state after the rows written to the other slot */
kernel void kernel_glm53_kda_window_recurrence(
        constant glm53_kda_args &args,
        device const float   *q,
        device const float   *k,
        device const float   *v,
        device const float   *decay,
        device const float   *raw_beta,
        device const float   *state,
        device float         *out,
        device float         *state_next,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    const uint head = tgpig.x;
    const uint value = tgpig.y * 4u + sg;
    if (head >= args.n_heads || value >= D) return;
    const uint projection = args.n_heads * D;
    const uint k0 = lane * 4u;
    const ulong at = ((ulong)head * D + value) * D + k0;
    float4 h = *((device const float4 *)(state + at));

    for (uint token = 0; token < args.n_rows; token++) {
        const ulong base = (ulong)token * projection + head * D;
        const float4 q4 = *((device const float4 *)(q + base + k0));
        const float4 k4 = *((device const float4 *)(k + base + k0));
        const float4 decay4 =
            *((device const float4 *)(decay + base + k0));
        h *= decay4;
        const float hk = simd_sum(dot(h, k4));
        const float beta = 1.0f /
            (1.0f + exp(-raw_beta[(ulong)token * args.n_heads + head]));
        const float delta_v = (v[base + value] - hk) * beta;
        h = fma(k4, float4(delta_v), h);
        const float result = simd_sum(dot(h, q4));
        if (lane == 0u) out[base + value] = result;
    }
    *((device float4 *)(state_next + at)) = h;
}

#ifdef DS4_METAL_HAS_TENSOR
struct ds4_metal_args_glm53_kda_wy {
    uint32_t n_tokens;
    uint32_t tok0;
    uint32_t n_chunks;
    uint32_t n_heads;
};

/* layer: own: GLM-5.3 KDA chunked WY representation prep on NAX */
kernel void kernel_glm53_kda_wy_prep(
        constant ds4_metal_args_glm53_kda_wy &a,
        device const float *rq,
        device const float *rk,
        device const float *rv,
        device const float *decay,
        device const float *raw_beta,
        device half *W_out,
        device half *K_sc_out,
        device half *U_raw_out,
        device half *Q_sc_out,
        device half *QKT_out,
        device half *decay_out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    const uint c = tgpig.x, h = tgpig.y;
    if (c >= a.n_chunks || h >= a.n_heads) return;
    const uint t0 = a.tok0 + c * 16u;
    const uint rem = t0 < a.n_tokens ? min(16u, a.n_tokens - t0) : 0u;
    const uint64_t ch = (uint64_t)h * a.n_chunks + c;
    const uint proj = a.n_heads * 128u;

    threadgroup float G_tg[16u * 128u];
    threadgroup half K_tg[16u * 128u];
    threadgroup float A_tg[16u * 16u];
    threadgroup float beta_tg[16u];

    device half *W_ptr = W_out + ch * (16u * 128u);
    device half *K_ptr = K_sc_out + ch * (16u * 128u);
    device half *U_ptr = U_raw_out + ch * (16u * 128u);
    device half *Q_ptr = Q_sc_out + ch * (16u * 128u);
    device half *QKT_ptr = QKT_out + ch * (16u * 16u);
    device half *dec_ptr = decay_out + ch * 128u;

    float g_reg[16];
    float k_reg[16];
    float q_reg[16];
    float acc_g = 0.0f;
    for (uint i = 0u; i < 16u; i++) {
        float kv = 0.0f, qv = 0.0f;
        if (i < rem) {
            const uint64_t at = (uint64_t)(t0 + i) * proj + (uint64_t)h * 128u + tid;
            acc_g += log2(max(decay[at], 1.0e-30f));
            kv = rk[at];
            qv = rq[at];
        }
        g_reg[i] = acc_g;
        k_reg[i] = kv;
        q_reg[i] = qv;
        Q_ptr[i * 128u + tid] = (i < rem) ? (half)(qv * exp2(acc_g)) : 0.0h;
    }
    const float g_end = acc_g;
    dec_ptr[tid] = (half)exp2(g_end);
    for (uint i = 0u; i < 16u; i++) {
        K_ptr[i * 128u + tid] = (i < rem) ? (half)(k_reg[i] * exp2(g_end - g_reg[i])) : 0.0h;
    }
    if (tid < 16u) {
        beta_tg[tid] = (tid < rem) ? (1.0f / (1.0f + exp(-raw_beta[(uint64_t)(t0 + tid) * a.n_heads + h]))) : 0.0f;
    }
    const float sg_drop = simd_max(-g_end);
    if (lane == 0u) A_tg[sg] = sg_drop;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_drop = max(max(A_tg[0], A_tg[1]), max(A_tg[2], A_tg[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (max_drop <= 24.0f) {
        const float g_mid = 0.5f * g_end;
        threadgroup half *Kneg_tg = (threadgroup half *)G_tg;
        threadgroup half *Qpos_tg = Kneg_tg + 16u * 128u;
        for (uint i = 0u; i < 16u; i++) {
            const float gi = g_reg[i];
            const float ep = exp2(gi - g_mid);
            const float en = exp2(g_mid - gi);
            K_tg[i * 128u + tid] = (i < rem) ? (half)(k_reg[i] * ep) : 0.0h;
            Kneg_tg[i * 128u + tid] = (i < rem) ? (half)(k_reg[i] * en) : 0.0h;
            Qpos_tg[i * 128u + tid] = (i < rem) ? (half)(q_reg[i] * ep) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto Kpos_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(K_tg, dextents<int32_t, 2>(128, 16));
        auto Kneg_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Kneg_tg, dextents<int32_t, 2>(128, 16));
        auto Qpos_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Qpos_tg, dextents<int32_t, 2>(128, 16));
        auto Atg_ten = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(A_tg, dextents<int32_t, 2>(16, 16));
        auto QKT_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(QKT_ptr, dextents<int32_t, 2>(16, 16));

        constexpr auto kk_desc = matmul2d_descriptor(16, 16, 128, false, true, false);
        matmul2d<kk_desc, execution_simdgroups<4>> op_kk;
        op_kk.run(Kpos_ten, Kneg_ten, Atg_ten);
        op_kk.run(Qpos_ten, Kneg_ten, QKT_ten);
        threadgroup_barrier(mem_flags::mem_device_and_threadgroup);

        for (uint idx = (uint)tid; idx < 256u; idx += 128u) {
            const uint i = idx >> 4u, j = idx & 15u;
            if (j > i || i >= rem) {
                QKT_ptr[idx] = 0.0h;
                A_tg[idx] = (j == i) ? 1.0f : 0.0f;
            } else {
                A_tg[idx] = (j == i) ? 1.0f : (beta_tg[i] * A_tg[idx]);
            }
        }
    } else {
        for (uint i = 0u; i < 16u; i++) {
            G_tg[i * 128u + tid] = g_reg[i];
            K_tg[i * 128u + tid] = (half)k_reg[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = (uint)sg; i < 16u; i += 4u) {
            const uint64_t qbase = (uint64_t)(t0 + i) * proj + (uint64_t)h * 128u;
            float ki[4], qi[4], gi[4];
            for (uint m = 0u; m < 4u; m++) {
                const uint col = (uint)lane + m * 32u;
                ki[m] = (float)K_tg[i * 128u + col];
                qi[m] = i < rem ? rq[qbase + col] : 0.0f;
                gi[m] = G_tg[i * 128u + col];
            }
            const float bi = beta_tg[i];
            for (uint j = 0u; j <= i; j++) {
                float kk = 0.0f, qk = 0.0f;
                for (uint m = 0u; m < 4u; m++) {
                    const uint col = (uint)lane + m * 32u;
                    const float kj = (float)K_tg[j * 128u + col];
                    const float ke = kj * exp2(gi[m] - G_tg[j * 128u + col]);
                    kk = fma(ki[m], ke, kk);
                    qk = fma(qi[m], ke, qk);
                }
                const float kk_s = simd_sum(kk);
                const float qk_s = simd_sum(qk);
                if (lane == 0u) {
                    QKT_ptr[i * 16u + j] = (i < rem) ? (half)qk_s : 0.0h;
                    A_tg[i * 16u + j] = (j == i) ? 1.0f : (bi * kk_s);
                }
            }
            if (lane > i && lane < 16u) {
                QKT_ptr[i * 16u + lane] = 0.0h;
                A_tg[i * 16u + lane] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < 16u) {
        const uint col = (uint)lane;
        float inv_col[16];
        for (uint r = 0u; r < 16u; r++) inv_col[r] = (r == col) ? 1.0f : 0.0f;
        for (uint r = 1u; r < 16u; r++) {
            const float mij = A_tg[r * 16u + col];
            float s = (col < r) ? -mij : 0.0f;
            for (uint k = 1u; k < r; k++) {
                const float mik = simd_shuffle(mij, (ushort)k);
                if (col < k) s = fma(-mik, inv_col[k], s);
            }
            if (col < r) inv_col[r] = s;
        }
        for (uint r = 0u; r < 16u; r++) {
            if (col <= r) A_tg[r * 16u + col] = inv_col[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half *A2_tg = (threadgroup half *)G_tg;
    threadgroup half *V_tg = A2_tg + 256u;
    for (uint idx = (uint)tid; idx < 256u; idx += 128u) {
        const uint i = idx >> 4u, j = idx & 15u;
        A2_tg[idx] = (j <= i) ? (half)(A_tg[idx] * beta_tg[j]) : 0.0h;
    }
    for (uint i = 0u; i < 16u; i++) {
        K_tg[i * 128u + tid] = (i < rem) ? (half)(k_reg[i] * exp2(g_reg[i])) : 0.0h;
        V_tg[i * 128u + tid] = (i < rem) ? (half)rv[(uint64_t)(t0 + i) * proj + (uint64_t)h * 128u + tid] : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto A2_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(A2_tg, dextents<int32_t, 2>(16, 16));
    auto Ktg_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(K_tg, dextents<int32_t, 2>(128, 16));
    auto Vtg_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(V_tg, dextents<int32_t, 2>(128, 16));
    auto W_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(128, 16));
    auto U_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>(U_ptr, dextents<int32_t, 2>(128, 16));

    constexpr auto wu_desc = matmul2d_descriptor(16, 128, 16, false, false, false);
    matmul2d<wu_desc, execution_simdgroups<4>> op_wu;
    op_wu.run(A2_ten, Ktg_ten, W_ten);
    op_wu.run(A2_ten, Vtg_ten, U_ten);
}

/* layer: own: GLM-5.3 KDA chunked WY recurrent state scan on NAX */
kernel void kernel_glm53_kda_wy_scan(
        constant ds4_metal_args_glm53_kda_wy &a,
        device const half *W_in,
        device const half *K_sc_in,
        device const half *U_raw_in,
        device const half *Q_sc_in,
        device const half *QKT_in,
        device const half *decay_in,
        device float *state,
        device float *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint v0 = tgpig.x * 32u;
    const uint h = tgpig.y;
    if (h >= a.n_heads || v0 >= 128u) return;

    threadgroup half S_h[32u * 128u];
    threadgroup half WS_h[16u * 32u];
    threadgroup float O_tg[16u * 32u];
    threadgroup half dec_tg[128u];

    device float *sbase = state + ((uint64_t)h * 128u + v0) * 128u;
    for (uint idx = (uint)tid; idx < 32u * 32u; idx += 128u) {
        *(threadgroup half4 *)(S_h + idx * 4u) = half4(*(device const float4 *)(sbase + idx * 4u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto Sh_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(S_h, dextents<int32_t, 2>(128, 32));
    auto WSh_ten = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(WS_h, dextents<int32_t, 2>(32, 16));
    auto O_ten = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(O_tg, dextents<int32_t, 2>(32, 16));

    constexpr auto ws_desc = matmul2d_descriptor(16, 32, 128, false, true, false);
    constexpr auto qu_desc = matmul2d_descriptor(16, 32, 16, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto uk_desc = matmul2d_descriptor(32, 128, 16, true, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ws_desc, execution_simdgroups<4>> op_ws;
    matmul2d<qu_desc, execution_simdgroups<4>> op_qu;
    matmul2d<uk_desc, execution_simdgroups<4>> op_uk;

    for (uint c = 0u; c < a.n_chunks; c++) {
        const uint t0 = a.tok0 + c * 16u;
        const uint rem = t0 < a.n_tokens ? min(16u, a.n_tokens - t0) : 0u;
        const uint64_t ch = (uint64_t)h * a.n_chunks + c;

        device const half *W_ptr = W_in + ch * (16u * 128u);
        device const half *K_ptr = K_sc_in + ch * (16u * 128u);
        device const half *U_ptr = U_raw_in + ch * (16u * 128u);
        device const half *Q_ptr = Q_sc_in + ch * (16u * 128u);
        device const half *QKT_ptr = QKT_in + ch * (16u * 16u);
        device const half *dec_ptr = decay_in + ch * 128u;

        auto W_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)W_ptr, dextents<int32_t, 2>(128, 16));
        auto K_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)K_ptr, dextents<int32_t, 2>(128, 16));
        auto Q_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)Q_ptr, dextents<int32_t, 2>(128, 16));
        auto QKT_ten = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)QKT_ptr, dextents<int32_t, 2>(16, 16));

        op_ws.run(W_ten, Sh_ten, WSh_ten);
        if (tid < 32u) *(threadgroup half4 *)(dec_tg + tid * 4u) = *(device const half4 *)(dec_ptr + tid * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = (uint)tid; idx < 16u * 8u; idx += 128u) {
            const uint i = idx >> 3u, v4 = (idx & 7u) * 4u;
            const half4 ur = *(device const half4 *)(U_ptr + i * 128u + v0 + v4);
            const half4 ws = *(threadgroup const half4 *)(WS_h + i * 32u + v4);
            *(threadgroup half4 *)(WS_h + i * 32u + v4) = ur - ws;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_ws.run(Q_ten, Sh_ten, O_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qu.run(QKT_ten, WSh_ten, O_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = (uint)tid; idx < rem * 8u; idx += 128u) {
            const uint i = idx >> 3u, v4 = (idx & 7u) * 4u;
            *(device float4 *)(out + ((uint64_t)(t0 + i) * a.n_heads + h) * 128u + v0 + v4) =
                *(threadgroup const float4 *)(O_tg + i * 32u + v4);
        }

        for (uint idx = (uint)tid; idx < 32u * 32u; idx += 128u) {
            const uint col4 = (idx & 31u) * 4u;
            *(threadgroup half4 *)(S_h + idx * 4u) *= *(threadgroup const half4 *)(dec_tg + col4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_uk.run(WSh_ten, K_ten, Sh_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = (uint)tid; idx < 32u * 32u; idx += 128u) {
        *(device float4 *)(sbase + idx * 4u) = float4(*(threadgroup const half4 *)(S_h + idx * 4u));
    }
}
#endif
