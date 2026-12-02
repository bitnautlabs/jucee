struct ds4_metal_args_qwen4_vis {
    uint32_t rows;
    uint32_t width;
    uint32_t grid_w;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t mode;
    float    eps;
    float    scale;
};

kernel void kernel_qwen4_vis_patch_finish(
        constant ds4_metal_args_qwen4_vis & args,
        device const float *a0,
        device const float *a1,
        device const float *bias,
        device const float *pos,
        device float       *x,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.rows * args.width) return;
    x[gid] = a0[gid] + a1[gid] + bias[gid % args.width] + pos[gid];
}

kernel void kernel_qwen4_vis_qkv_rope(
        constant ds4_metal_args_qwen4_vis & args,
        device const float *qkv,
        device const float *bias,
        device float       *q,
        device float       *k,
        device float       *v,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    if (row >= args.rows) return;
    const uint D = args.head_dim, H = args.n_head, W = H * D;
    const uint hd = D / 2, qd = D / 4;
    const uint blk = row / 4, within = row % 4, w2 = args.grid_w / 2;
    const float hpos = (float)((blk / w2) * 2 + within / 2);
    const float wpos = (float)((blk % w2) * 2 + within % 2);
    device const float *src = qkv + (uint64_t)row * 3 * W;
    const uint64_t o = (uint64_t)row * W;
    for (uint idx = tid; idx < 2 * H * hd; idx += 256) {
        const uint part = idx / (H * hd), rem = idx % (H * hd);
        const uint h = rem / hd, i = rem % hd;
        const uint base = part * W + h * D;
        const float x0 = src[base + i] + bias[base + i];
        const float x1 = src[base + i + hd] + bias[base + i + hd];
        const uint j = i < qd ? i : i - qd;
        const float theta = (i < qd ? hpos : wpos) * pow(10000.0f, -2.0f * (float)j / (float)hd);
        const float c = cos(theta), s = sin(theta);
        device float *dst = part == 0 ? q : k;
        dst[o + h * D + i] = x0 * c - x1 * s;
        dst[o + h * D + i + hd] = x0 * s + x1 * c;
    }
    for (uint i = tid; i < W; i += 256) v[o + i] = src[2 * W + i] + bias[2 * W + i];
}

static inline float qwen4_vis_erf(float x) {
    const float sgn = x < 0.0f ? -1.0f : 1.0f;
    x = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
                            0.254829592f) * t * exp(-x * x);
    return sgn * y;
}

kernel void kernel_qwen4_vis_bias_act(
        constant ds4_metal_args_qwen4_vis & args,
        device float       *x,
        device const float *bias,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.rows * args.width) return;
    float t = x[gid] + bias[gid % args.width];
    if (args.mode == 0) {
        const float u = clamp(0.7978845608f * (t + 0.044715f * t * t * t), -30.0f, 30.0f);
        t = 0.5f * t * (1.0f + tanh(u));
    } else if (args.mode == 1) {
        t = 0.5f * t * (1.0f + qwen4_vis_erf(t * 0.70710678f));
    }
    x[gid] = t;
}
