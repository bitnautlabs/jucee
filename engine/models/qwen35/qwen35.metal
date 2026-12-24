#include <metal_stdlib>
using namespace metal;

struct qwen35_gdn_args {
    uint n_tokens;
    uint n_heads;
    uint head_dim;
    uint conv_width;
    float norm_eps;
};

static inline float qwen35_silu(float x) {
    return x / (1.0f + precise::exp(-x));
}

static inline float qwen35_softplus(float x) {
    return max(x, 0.0f) + precise::log(1.0f + precise::exp(-abs(x)));
}

kernel void kernel_qwen35_gdn_prepare(
        constant qwen35_gdn_args &args,
        device const float       *raw_qkv,
        device float             *qkv,
        device float             *a,
        device float             *b,
        device const float       *conv_weight,
        device const float       *a_log,
        device const float       *dt_bias,
        device float             *conv_state,
        threadgroup float        *scratch [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint token = group.x;
    const uint head = group.y;
    if (token >= args.n_tokens || head >= args.n_heads || tid >= args.head_dim ||
        args.conv_width != 4u || args.head_dim != 128u) return;

    const uint projection = args.n_heads * args.head_dim;
    const uint conv_dim = 3u * projection;
    const uint history = args.conv_width - 1u;
    const uint q_channel = head * args.head_dim + tid;
    const uint k_channel = projection + q_channel;
    const uint v_channel = 2u * projection + q_channel;
    threadgroup float *q_shared = scratch;
    threadgroup float *k_shared = q_shared + args.head_dim;
    threadgroup float *q_reduce = k_shared + args.head_dim;
    threadgroup float *k_reduce = q_reduce + 4u;

    const ulong row = (ulong)token * conv_dim;
    const uint channels[3] = {q_channel, k_channel, v_channel};
    float convolved[3] = {0.0f, 0.0f, 0.0f};
    for (uint part = 0; part < 3u; part++) {
        const uint channel = channels[part];
        for (uint tap = 0; tap < args.conv_width; tap++) {
            const int source = int(token) + int(tap) - int(history);
            const float input = source >= 0
                ? raw_qkv[(ulong)source * conv_dim + channel]
                : conv_state[(ulong)(source + int(history)) * conv_dim +
                             channel];
            convolved[part] = fma(
                input, conv_weight[(ulong)tap * conv_dim + channel],
                convolved[part]);
        }
        convolved[part] = qwen35_silu(convolved[part]);
    }

    q_shared[tid] = convolved[0];
    k_shared[tid] = convolved[1];
    qkv[row + v_channel] = convolved[2];
    threadgroup_barrier(mem_flags::mem_threadgroup |
                        mem_flags::mem_device);

    float q_sum = simd_sum(q_shared[tid] * q_shared[tid]);
    float k_sum = simd_sum(k_shared[tid] * k_shared[tid]);
    if (lane == 0u) {
        q_reduce[sg] = q_sum;
        k_reduce[sg] = k_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q_sum = simd_sum(lane < 4u ? q_reduce[lane] : 0.0f);
    k_sum = simd_sum(lane < 4u ? k_reduce[lane] : 0.0f);
    qkv[row + q_channel] = q_shared[tid] *
        precise::rsqrt(q_sum + 1.0e-6f) * 0x1.6a09e6p-4f;
    qkv[row + k_channel] = k_shared[tid] * precise::rsqrt(k_sum + 1.0e-6f);
    if (tid == 0u) {
        const ulong scalar = (ulong)token * args.n_heads + head;
        const float g = -precise::exp(a_log[head]) *
            qwen35_softplus(a[scalar] + dt_bias[head]);
        a[scalar] = precise::exp(g);
        b[scalar] = 1.0f / (1.0f + precise::exp(-b[scalar]));
    }
}

kernel void kernel_qwen35_gdn_conv_state_update(
        constant qwen35_gdn_args &args,
        device const float       *raw_qkv,
        device float             *conv_state,
        uint channel [[thread_position_in_grid]]) {
    const uint conv_dim = 3u * args.n_heads * args.head_dim;
    const uint history = args.conv_width - 1u;
    if (channel >= conv_dim || history != 3u) return;
    float old_state[3] = {
        conv_state[channel],
        conv_state[conv_dim + channel],
        conv_state[2u * conv_dim + channel],
    };
    for (uint slot = 0; slot < history; slot++) {
        const int source = int(args.n_tokens) - int(history) + int(slot);
        conv_state[(ulong)slot * conv_dim + channel] = source >= 0
            ? raw_qkv[(ulong)source * conv_dim + channel]
            : old_state[source + int(history)];
    }
}

kernel void kernel_qwen35_gdn_recurrence_output(
        constant qwen35_gdn_args &args,
        device const float       *qkv,
        device const float       *decay,
        device const float       *beta,
        device float             *state,
        device float             *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint vblock = group.x;
    const uint head = group.y;
    if (head >= args.n_heads || args.head_dim != 128u || vblock >= 32u)
        return;
    const uint projection = args.n_heads * args.head_dim;
    const uint conv_dim = 3u * projection;
    const ulong state_row0 =
        ((ulong)head * args.head_dim + vblock * 4u) * args.head_dim;
    float ls[4][4];
    for (uint v = 0; v < 4u; v++)
        for (uint i = 0; i < 4u; i++)
            ls[v][i] = state[state_row0 + (ulong)v*args.head_dim + lane*4u + i];
    float4 kv4 = float4(0.0f), qv4 = float4(0.0f);
    float4 vals = float4(0.0f);
    float d = 0.0f, bt = 0.0f;
    if (args.n_tokens > 0u) {
        kv4 = *((const device const float4 *)
            (qkv + projection + head * args.head_dim) + lane);
        qv4 = *((const device const float4 *)
            (qkv + head * args.head_dim) + lane);
        for (uint v = 0; v < 4u; v++)
            vals[v] = qkv[2u * projection + head * args.head_dim
                          + vblock * 4u + v];
        d = decay[head]; bt = beta[head];
    }
    for (uint token = 0; token < args.n_tokens; token++) {
        const ulong row = (ulong)token * conv_dim;
        float4 kv4n = kv4, qv4n = qv4, valsn = vals;
        float dn = d, btn = bt;
        if (token + 1u < args.n_tokens) {
            const ulong rown = (ulong)(token + 1u) * conv_dim;
            kv4n = *((const device const float4 *)
                (qkv + rown + projection + head * args.head_dim) + lane);
            qv4n = *((const device const float4 *)
                (qkv + rown + head * args.head_dim) + lane);
            for (uint v = 0; v < 4u; v++)
                valsn[v] = qkv[rown + 2u * projection
                               + head * args.head_dim + vblock*4u + v];
            const ulong scn = (ulong)(token + 1u) * args.n_heads + head;
            dn = decay[scn]; btn = beta[scn];
        }
        float qkd = fma(qv4.x, kv4.x, 0.0f);
        qkd = fma(qv4.y, kv4.y, qkd);
        qkd = fma(qv4.z, kv4.z, qkd);
        qkd = fma(qv4.w, kv4.w, qkd);
        qkd = simd_sum(qkd);
        float mem[4], qsd[4], res[4];
        float m[4], qs[4];
        #pragma unroll
        for (uint v = 0; v < 4u; v++) {
            ls[v][0] *= d; ls[v][1] *= d; ls[v][2] *= d; ls[v][3] *= d;
            m[v] = qs[v] = 0.0f;
            m[v] = fma(ls[v][0], kv4.x, m[v]); qs[v] = fma(ls[v][0], qv4.x, qs[v]);
            m[v] = fma(ls[v][1], kv4.y, m[v]); qs[v] = fma(ls[v][1], qv4.y, qs[v]);
            m[v] = fma(ls[v][2], kv4.z, m[v]); qs[v] = fma(ls[v][2], qv4.z, qs[v]);
            m[v] = fma(ls[v][3], kv4.w, m[v]); qs[v] = fma(ls[v][3], qv4.w, qs[v]);
        }
        #pragma unroll
        for (uint v = 0; v < 4u; v++) {
            mem[v] = simd_sum(m[v]); qsd[v] = simd_sum(qs[v]);
            const float delta = (vals[v] - mem[v]) * bt;
            res[v] = fma(qkd, delta, qsd[v]);
            ls[v][0] = fma(kv4.x, delta, ls[v][0]);
            ls[v][1] = fma(kv4.y, delta, ls[v][1]);
            ls[v][2] = fma(kv4.z, delta, ls[v][2]);
            ls[v][3] = fma(kv4.w, delta, ls[v][3]);
        }
        if (lane < 4u)
            out[(ulong)token * projection + head * args.head_dim
                + vblock * 4u + lane] =
                lane==0u?res[0]:lane==1u?res[1]:lane==2u?res[2]:res[3];
        kv4 = kv4n; qv4 = qv4n; vals = valsn; d = dn; bt = btn;
    }
    for (uint v = 0; v < 4u; v++)
        for (uint i = 0; i < 4u; i++)
            state[state_row0 + (ulong)v*args.head_dim + lane*4u + i] = ls[v][i];
}

kernel void kernel_qwen35_gdn_norm_gate(
        constant qwen35_gdn_args &args,
        device float             *out,
        device const float       *z,
        device const float       *norm_weight,
        threadgroup float        *reduce [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint token = group.x;
    const uint head = group.y;
    if (token >= args.n_tokens || head >= args.n_heads ||
        tid >= args.head_dim || args.head_dim != 128u) return;
    const uint projection = args.n_heads * args.head_dim;
    const ulong index = (ulong)token * projection +
                        head * args.head_dim + tid;
    const float value = out[index];
    float sum = simd_sum(value * value);
    if (lane == 0u) reduce[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 4u ? reduce[lane] : 0.0f);
    out[index] = value * precise::rsqrt(
        sum / (float)args.head_dim + args.norm_eps) * norm_weight[tid] *
        qwen35_silu(z[index]);
    }

struct qwen35_rms_args {
    uint width;
    uint rows;
    float eps;
};

kernel void kernel_qwen35_rms_norm_1p(
        constant qwen35_rms_args &args,
        device const float       *x,
        device const float       *weight,
        device float             *out,
        threadgroup float        *reduce [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= args.rows) return;
    float sum = 0.0f;
    for (uint i = tid; i < args.width; i += 256u) {
        const float value = x[(ulong)row * args.width + i];
        sum = fma(value, value, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) reduce[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8u ? reduce[lane] : 0.0f);
    const float scale = precise::rsqrt(sum / (float)args.width + args.eps);
    for (uint i = tid; i < args.width; i += 256u) {
        out[(ulong)row * args.width + i] =
            x[(ulong)row * args.width + i] * scale * (1.0f + weight[i]);
    }
}

struct qwen35_attention_prepare_args {
    uint pos0;
    uint rows;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint rope_dim;
    float rope_mscale;
    float eps;
    float rope_freq[32];
};

kernel void kernel_qwen35_attention_prepare(
        constant qwen35_attention_prepare_args &args,
        device const float                     *q_gate,
        device float                           *key,
        device const float                     *q_norm,
        device const float                     *k_norm,
        device float                           *query,
        device float                           *gate,
        threadgroup float                      *reduce [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x;
    const uint head = group.y;
    if (row >= args.rows || head >= args.q_heads || tid >= args.head_dim)
        return;

    const ulong qg_base = (ulong)row * args.q_heads * args.head_dim * 2u +
                          (ulong)head * args.head_dim * 2u;
    const ulong q_base = (ulong)row * args.q_heads * args.head_dim +
                         (ulong)head * args.head_dim;
    const float qv = q_gate[qg_base + tid];
    gate[q_base + tid] = q_gate[qg_base + args.head_dim + tid];
    float sum = simd_sum(qv * qv);
    if (sg == 0u) reduce[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) reduce[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(reduce[lane]);
    query[q_base + tid] = qv * precise::rsqrt(
        sum / (float)args.head_dim + args.eps) * (1.0f + q_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    if (tid < args.rope_dim / 2u) {
        const uint paired = tid + args.rope_dim / 2u;
        const float angle = (float)(args.pos0 + row) * args.rope_freq[tid];
        const float c = precise::cos(angle) * args.rope_mscale;
        const float s = precise::sin(angle) * args.rope_mscale;
        const float x0 = query[q_base + tid];
        const float x1 = query[q_base + paired];
        query[q_base + tid] = fma(-x1, s, x0 * c);
        query[q_base + paired] = fma(x0, s, x1 * c);
    }

    if (head < args.kv_heads) {
        const ulong k_base = (ulong)row * args.kv_heads * args.head_dim +
                             (ulong)head * args.head_dim;
        const float kv = key[k_base + tid];
        sum = simd_sum(kv * kv);
        if (sg == 0u) reduce[lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) reduce[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = simd_sum(reduce[lane]);
        key[k_base + tid] = kv * precise::rsqrt(
            sum / (float)args.head_dim + args.eps) * (1.0f + k_norm[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (tid < args.rope_dim / 2u) {
            const uint paired = tid + args.rope_dim / 2u;
            const float angle = (float)(args.pos0 + row) * args.rope_freq[tid];
            const float c = precise::cos(angle) * args.rope_mscale;
            const float s = precise::sin(angle) * args.rope_mscale;
            const float x0 = key[k_base + tid];
            const float x1 = key[k_base + paired];
            key[k_base + tid] = fma(-x1, s, x0 * c);
            key[k_base + paired] = fma(x0, s, x1 * c);
        }
    }
}

kernel void kernel_qwen35_sigmoid_gate(
        device const float *attention,
        device const float *gate,
        device float       *out,
        uint index [[thread_position_in_grid]]) {
    out[index] = attention[index] /
                 (1.0f + precise::exp(-gate[index]));
}

struct qwen35_kv_store_args {
    uint pos0;
    uint n_tokens;
    uint cache_cap;
    uint n_heads;
    uint head_dim;
};

kernel void kernel_qwen35_store_kv_f16(
        constant qwen35_kv_store_args &args,
        device const float            *key,
        device const float            *value,
        device half                   *key_cache,
        device half                   *value_cache,
        uint index [[thread_position_in_grid]]) {
    const uint row_width = args.n_heads * args.head_dim;
    const uint count = args.n_tokens * row_width;
    if (index >= count) return;
    const uint token = index / row_width;
    const uint within = index - token * row_width;
    const uint head = within / args.head_dim;
    const uint dim = within - head * args.head_dim;
    const ulong dst = ((ulong)head * args.cache_cap + args.pos0 + token) *
                      args.head_dim + dim;
    key_cache[dst] = half(key[index]);
    value_cache[dst] = half(value[index]);
}

struct qwen35_score_args {
    uint cache_len;
    uint score_len;
    uint cache_cap;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    float scale;
};

kernel void kernel_qwen35_score_logits(
        constant qwen35_score_args &args,
        device const float         *query,
        device const half          *key_cache,
        device float               *head_logits,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint head = group.y;
    const uint key = group.x * 8u + sg;
    if (head >= args.q_heads || key >= args.cache_len) return;
    const uint kv_head = head / (args.q_heads / args.kv_heads);
    const device float *q = query + (ulong)head * args.head_dim;
    const device half *k = key_cache +
        ((ulong)kv_head * args.cache_cap + key) * args.head_dim;
    float dot = 0.0f;
    for (uint dim = lane; dim < args.head_dim; dim += 32u)
        dot = fma(q[dim], float(k[dim]), dot);
    dot = simd_sum(dot);
    if (lane == 0u)
        head_logits[(ulong)head * args.cache_len + key] = dot * args.scale;
}

kernel void kernel_qwen35_score_softmax(
        constant qwen35_score_args &args,
        device float               *head_logits,
        threadgroup float          *reduce [[threadgroup(0)]],
        uint head [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (head >= args.q_heads) return;
    device float *row = head_logits + (ulong)head * args.cache_len;
    float local_max = -INFINITY;
    for (uint key = tid; key < args.cache_len; key += 256u)
        local_max = max(local_max, row[key]);
    float row_max = simd_max(local_max);
    if (sg == 0u) reduce[lane] = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) reduce[sg] = row_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row_max = simd_max(reduce[lane]);

    float local_sum = 0.0f;
    for (uint key = tid; key < args.cache_len; key += 256u)
        local_sum += precise::exp(row[key] - row_max);
    float row_sum = simd_sum(local_sum);
    if (sg == 0u) reduce[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) reduce[sg] = row_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row_sum = simd_sum(reduce[lane]);
    const float inverse_sum = 1.0f / row_sum;
    for (uint key = tid; key < args.cache_len; key += 256u)
        row[key] = precise::exp(row[key] - row_max) * inverse_sum;
}

kernel void kernel_qwen35_score_reduce_heads(
        constant qwen35_score_args &args,
        device const float         *head_scores,
        device float               *scores,
        uint key [[thread_position_in_grid]]) {
    if (key >= args.score_len) return;
    float value = 0.0f;
    for (uint head = 0; head < args.q_heads; head++)
        value = max(value,
                    head_scores[(ulong)head * args.cache_len + key]);
    scores[key] = value;
}

kernel void kernel_qwen35_score_max_inplace(
        device float       *accumulator,
        device const float *value,
        uint index [[thread_position_in_grid]]) {
    accumulator[index] = max(accumulator[index], value[index]);
}

kernel void kernel_qwen35_score_add_inplace(
        device float       *accumulator,
        device const float *value,
        uint index [[thread_position_in_grid]]) {
    accumulator[index] += value[index];
}

kernel void kernel_qwen35_score_scale_inplace(
        constant float &scale,
        device float   *scores,
        uint index [[thread_position_in_grid]]) {
    scores[index] *= scale;
}
