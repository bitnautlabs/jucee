struct core_dsvision_rows_args {
    uint width;
    uint rows;
};

struct core_dsvision_qkv_args {
    uint rows;
    uint grid_width;
};

struct core_dsvision_align_args {
    uint grid_height;
    uint grid_width;
    uint output_rows;
};

static inline float core_dsvision_round_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) return value;
    bits += 0x00007fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}

kernel void kernel_core_dsvision_qkv_rope(
        constant core_dsvision_qkv_args &args,
        device const float                 *qkv,
        device const ushort                *bias,
        device float                       *q,
        device float                       *k,
        device float                       *v,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x;
    const uint head = group.y;
    if (row >= args.rows || head >= 16u) return;
    const ulong qkv_base = (ulong)row * 3072u + (ulong)head * 64u;
    const ulong out_base = (ulong)row * 1024u + (ulong)head * 64u;
    const float q0 = core_dsvision_round_bf16(
        qkv[qkv_base + lane] +
        core_bf16_to_f32(bias[(ulong)head * 64u + lane]));
    const float q1 = core_dsvision_round_bf16(
        qkv[qkv_base + lane + 32u] +
        core_bf16_to_f32(bias[(ulong)head * 64u + lane + 32u]));
    const float k0 = core_dsvision_round_bf16(
        qkv[qkv_base + 1024u + lane] +
        core_bf16_to_f32(bias[1024u + (ulong)head * 64u + lane]));
    const float k1 = core_dsvision_round_bf16(
        qkv[qkv_base + 1024u + lane + 32u] +
        core_bf16_to_f32(bias[1024u + (ulong)head * 64u + lane + 32u]));
    const uint y = row / args.grid_width;
    const uint x = row - y * args.grid_width;
    const uint pos = lane < 16u ? y : x;
    const uint freq_index = lane & 15u;
    const float inv_freq = powr(10000.0f, -(float)freq_index / 16.0f);
    const float angle = (float)pos * inv_freq;
    const float cs = cos(angle);
    const float sn = sin(angle);
    q[out_base + lane] = core_dsvision_round_bf16(q0 * cs - q1 * sn);
    q[out_base + lane + 32u] =
        core_dsvision_round_bf16(q1 * cs + q0 * sn);
    k[out_base + lane] = core_dsvision_round_bf16(k0 * cs - k1 * sn);
    k[out_base + lane + 32u] =
        core_dsvision_round_bf16(k1 * cs + k0 * sn);
    v[out_base + lane] = core_dsvision_round_bf16(
        qkv[qkv_base + 2048u + lane] +
        core_bf16_to_f32(bias[2048u + (ulong)head * 64u + lane]));
    v[out_base + lane + 32u] = core_dsvision_round_bf16(
        qkv[qkv_base + 2048u + lane + 32u] +
        core_bf16_to_f32(
            bias[2048u + (ulong)head * 64u + lane + 32u]));
}

kernel void kernel_core_dsvision_round_bf16(
        constant core_dsvision_rows_args &args,
        device float                       *x,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong off = (ulong)gid.y * args.width + gid.x;
    x[off] = core_dsvision_round_bf16(x[off]);
}

kernel void kernel_core_dsvision_add_residual(
        constant core_dsvision_rows_args &args,
        device float                       *x,
        device const float                 *residual,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong off = (ulong)gid.y * args.width + gid.x;
    x[off] = core_dsvision_round_bf16(x[off] + residual[off]);
}

kernel void kernel_core_dsvision41_bias_residual(
        constant core_dsvision_rows_args &args,
        device float                       *x,
        device const ushort                *bias,
        device const float                 *residual,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong off = (ulong)gid.y * args.width + gid.x;
    const float projected = core_dsvision_round_bf16(
        x[off] + core_bf16_to_f32(bias[gid.x]));
    x[off] = core_dsvision_round_bf16(projected + residual[off]);
}

static inline void core_dsvision_swiglu_split(
        constant core_dsvision_rows_args &args,
        device const float                 *gate_up,
        device float                       *out,
        uint2 gid,
        bool round_silu) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong source = (ulong)gid.y * args.width * 2u + gid.x;
    const float gate = gate_up[source];
    const float up = gate_up[source + args.width];
    float activated = gate / (1.0f + exp(-gate));
    if (round_silu) activated = core_dsvision_round_bf16(activated);
    out[(ulong)gid.y * args.width + gid.x] = core_dsvision_round_bf16(activated * up);
}

kernel void kernel_core_dsvision_swiglu_split(
        constant core_dsvision_rows_args &args,
        device const float                 *gate_up,
        device float                       *out,
        uint2 gid [[thread_position_in_grid]]) {
    core_dsvision_swiglu_split(args, gate_up, out, gid, false);
}

kernel void kernel_core_dsvision41_swiglu_split(
        constant core_dsvision_rows_args &args,
        device const float                 *gate_up,
        device float                       *out,
        uint2 gid [[thread_position_in_grid]]) {
    core_dsvision_swiglu_split(args, gate_up, out, gid, true);
}

kernel void kernel_core_dsvision_aligner_reorder(
        constant core_dsvision_align_args &args,
        device const float                  *x,
        device float                        *out,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= 9216u || row >= args.output_rows) return;
    const uint output_width = (args.grid_width + 2u) / 3u;
    const uint block_y = row / output_width;
    const uint block_x = row - block_y * output_width;
    const uint channel = d / 9u;
    const uint within = d - channel * 9u;
    const uint source_y = block_y * 3u + within / 3u;
    const uint source_x = block_x * 3u + within % 3u;
    float value = 0.0f;
    if (source_y < args.grid_height && source_x < args.grid_width) {
        const ulong source_row = (ulong)source_y * args.grid_width + source_x;
        value = x[source_row * 1024u + channel];
    }
    out[(ulong)row * 9216u + d] = value;
}

kernel void kernel_core_dsvision_gelu_bias(
        constant core_dsvision_rows_args &args,
        device const float                 *x,
        device const ushort                *bias,
        device float                       *out,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong off = (ulong)gid.y * args.width + gid.x;
    const float value = core_dsvision_round_bf16(
        x[off] + core_bf16_to_f32(bias[gid.x]));
    out[off] = core_dsvision_round_bf16(
        0.5f * value *
        (1.0f + core_vision_erf(value * 0.7071067811865475f)));
}
