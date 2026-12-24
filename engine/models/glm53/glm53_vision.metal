struct glm53_vision_qkv_args {
    uint rows;
    uint grid_h;
    uint grid_w;
    float eps;
};

struct glm53_vision_scatter_args {
    uint dst_row;
    uint image_row;
    uint rows;
    uint total_rows;
    uint width;
    uint hc;
};

kernel void kernel_glm53_vision_qkv_rope(
        constant glm53_vision_qkv_args &args,
        device const float             *qkv,
        device const ushort            *bias,
        device const ushort            *q_weight,
        device const ushort            *k_weight,
        device float                   *q,
        device float                   *k,
        device float                   *v,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x;
    const uint head = group.y;
    if (row >= args.rows || head >= 16u) return;
    const ulong qkv_base = (ulong)row * 3072u + (ulong)head * 64u;
    const ulong out_base = (ulong)row * 1024u + (ulong)head * 64u;
    float q0 = qkv[qkv_base + lane] + core_bf16_to_f32(bias[(ulong)head * 64u + lane]);
    float q1 = qkv[qkv_base + lane + 32u] +
               core_bf16_to_f32(bias[(ulong)head * 64u + lane + 32u]);
    float k0 = qkv[qkv_base + 1024u + lane] +
               core_bf16_to_f32(bias[1024u + (ulong)head * 64u + lane]);
    float k1 = qkv[qkv_base + 1024u + lane + 32u] +
               core_bf16_to_f32(bias[1024u + (ulong)head * 64u + lane + 32u]);
    const float qsum = simd_sum(fma(q0, q0, q1 * q1));
    const float ksum = simd_sum(fma(k0, k0, k1 * k1));
    const float qinv = rsqrt(qsum / 64.0f + args.eps);
    const float kinv = rsqrt(ksum / 64.0f + args.eps);
    q0 *= qinv * core_bf16_to_f32(q_weight[lane]);
    q1 *= qinv * core_bf16_to_f32(q_weight[lane + 32u]);
    k0 *= kinv * core_bf16_to_f32(k_weight[lane]);
    k1 *= kinv * core_bf16_to_f32(k_weight[lane + 32u]);

    const uint merge_w = args.grid_w / 2u;
    const uint group_index = row / 4u;
    const uint within = row & 3u;
    const uint py = (group_index / merge_w) * 2u + within / 2u;
    const uint px = (group_index % merge_w) * 2u + within % 2u;
    const uint freq_index = lane & 15u;
    const uint pos = lane < 16u ? py : px;
    const float inv_freq = powr(10000.0f, -(float)freq_index / 16.0f);
    const float angle = (float)pos * inv_freq;
    const float cs = cos(angle);
    const float sn = sin(angle);
    q[out_base + lane] = q0 * cs - q1 * sn;
    q[out_base + lane + 32u] = q1 * cs + q0 * sn;
    k[out_base + lane] = k0 * cs - k1 * sn;
    k[out_base + lane + 32u] = k1 * cs + k0 * sn;
    v[out_base + lane] = qkv[qkv_base + 2048u + lane] +
                         core_bf16_to_f32(bias[2048u + (ulong)head * 64u + lane]);
    v[out_base + lane + 32u] = qkv[qkv_base + 2048u + lane + 32u] +
                               core_bf16_to_f32(bias[2048u + (ulong)head * 64u + lane + 32u]);
}

kernel void kernel_glm53_vision_swiglu_bias(
        constant core_vision_rows_args &args,
        device const float              *gate,
        device const ushort             *gate_bias,
        device const float              *up,
        device const ushort             *up_bias,
        device float                    *out,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong off = (ulong)gid.y * args.width + gid.x;
    const float g = min(gate[off] + core_bf16_to_f32(gate_bias[gid.x]), 10.0f);
    const float u = clamp(up[off] + core_bf16_to_f32(up_bias[gid.x]), -10.0f, 10.0f);
    out[off] = (g / (1.0f + exp(-g))) * u;
}

kernel void kernel_glm53_vision_downsample_reorder(
        device const float *x,
        device float       *out,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= 4096u) return;
    const uint channel = d / 4u;
    const uint within = d & 3u;
    out[(ulong)row * 4096u + d] = x[((ulong)row * 4u + within) * 1024u + channel];
}

kernel void kernel_glm53_vision_layernorm_gelu(
        constant core_vision_rows_args &args,
        device const float              *x,
        device const ushort             *weight,
        device const ushort             *bias,
        device float                    *out,
        threadgroup float               *partial,
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    if (row >= args.rows) return;
    device const float *xr = x + (ulong)row * args.width;
    device float *yr = out + (ulong)row * args.width;
    float sum = 0.0f;
    for (uint d = tid; d < args.width; d += 256u) sum += xr[d];
    sum = simd_sum(sum);
    if (lane == 0u) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < nsg ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) partial[0] = v / (float)args.width;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint d = tid; d < args.width; d += 256u) {
        const float centered = xr[d] - mean;
        var = fma(centered, centered, var);
    }
    var = simd_sum(var);
    if (lane == 0u) partial[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < nsg ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) partial[0] = rsqrt(v / (float)args.width + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[0];
    const float inv_sqrt2 = 0.7071067811865475f;
    for (uint d = tid; d < args.width; d += 256u) {
        float v = (xr[d] - mean) * inv * core_bf16_to_f32(weight[d]) +
                  core_bf16_to_f32(bias[d]);
        yr[d] = 0.5f * v * (1.0f + core_vision_erf(v * inv_sqrt2));
    }
}

kernel void kernel_glm53_vision_scatter_hc(
        constant glm53_vision_scatter_args &args,
        device float                       *hc,
        device const float                 *image,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint linear_row = gid.y;
    if (d >= args.width || linear_row >= args.rows * args.hc) return;
    const uint image_delta = linear_row / args.hc;
    const uint hc_index = linear_row % args.hc;
    const ulong dst = ((ulong)(args.dst_row + image_delta) * args.hc + hc_index) *
                      args.width + d;
    const ulong src = (ulong)(args.image_row + image_delta) * args.width + d;
    if (args.dst_row + image_delta < args.total_rows) hc[dst] = image[src];
}
