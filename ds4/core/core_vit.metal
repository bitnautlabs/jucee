struct ds4_metal_args_core_vit_rows {
    uint32_t rows;
    uint32_t width;
    float    eps;
};

struct ds4_metal_args_core_vit {
    uint32_t rows;
    uint32_t width;
    uint32_t in_dim;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t mode;
    uint32_t grid_w;
    float    eps;
    float    theta;
};

kernel void kernel_core_vit_patch_embed(
        constant ds4_metal_args_core_vit & args,
        device const float *patches,
        device const float *weight,
        device const float *pos,
        device float       *out,
        uint gid [[thread_position_in_grid]]) {
    const uint row = gid / args.width, col = gid % args.width;
    if (row >= args.rows) return;
    device const float *p = patches + (uint64_t)row * args.in_dim;
    device const float *w = weight + (uint64_t)col * args.in_dim;
    float acc = 0.0f;
    for (uint i = 0; i < args.in_dim; i++) acc += p[i] * w[i];
    out[gid] = acc + pos[gid];
}

kernel void kernel_core_vit_layernorm(
        constant ds4_metal_args_core_vit_rows & args,
        device const float *x,
        device const float *w,
        device const float *b,
        device float       *out,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (row >= args.rows) return;
    device const float *src = x + (uint64_t)row * args.width;
    threadgroup float red[8];
    float s = 0.0f;
    for (uint i = tid; i < args.width; i += 256) s += src[i];
    s = simd_sum(s);
    if (tiisg == 0) red[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (uint i = 0; i < 8; i++) s += red[i];
    const float mean = s / (float)args.width;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    for (uint i = tid; i < args.width; i += 256) { const float d = src[i] - mean; ss += d * d; }
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < 8; i++) ss += red[i];
    const float r = rsqrt(ss / (float)args.width + args.eps);
    device float *dst = out + (uint64_t)row * args.width;
    for (uint i = tid; i < args.width; i += 256) dst[i] = (src[i] - mean) * r * w[i] + b[i];
}

kernel void kernel_core_vit_rms_norm(
        constant ds4_metal_args_core_vit_rows & args,
        device const float *x,
        device const float *w,
        device float       *out,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (row >= args.rows) return;
    device const float *src = x + (uint64_t)row * args.width;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < args.width; i += 256) ss += src[i] * src[i];
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < 8; i++) ss += red[i];
    const float r = rsqrt(ss / (float)args.width + args.eps);
    device float *dst = out + (uint64_t)row * args.width;
    for (uint i = tid; i < args.width; i += 256) dst[i] = src[i] * r * w[i];
}

kernel void kernel_core_vit_rope2d(
        constant ds4_metal_args_core_vit & args,
        device const float   *qi,
        device const float   *ki,
        device const float   *vi,
        device const float   *qb,
        device const float   *kb,
        device const float   *vb,
        device const int32_t *pos,
        device float         *q,
        device float         *k,
        device float         *v,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    if (row >= args.rows) return;
    const uint D = args.head_dim, H = args.n_head, W = H * D, hd = D / 2, qd = hd / 2;
    const float wpos = (float)pos[row * 2u], hpos = (float)pos[row * 2u + 1u];
    const uint64_t o = (uint64_t)row * W;
    for (uint idx = tid; idx < 2u * H * hd; idx += 256) {
        const uint part = idx / (H * hd), rem = idx % (H * hd);
        const uint h = rem / hd, i = rem % hd;
        const uint base = h * D;
        device const float *src = part == 0 ? qi : ki;
        device const float *bias = part == 0 ? qb : kb;
        const uint j = i < qd ? i : i - qd;
        const uint d0 = i < qd ? 2u * j : hd + 2u * j;
        const uint d1 = d0 + 1u;
        const float x0 = src[o + base + d0] + bias[base + d0];
        const float x1 = src[o + base + d1] + bias[base + d1];
        const float angle = (i < qd ? wpos : hpos) * pow(args.theta, -2.0f * (float)j / (float)hd);
        const float c = cos(angle), s = sin(angle);
        device float *dst = part == 0 ? q : k;
        dst[o + base + d0] = x0 * c - x1 * s;
        dst[o + base + d1] = x0 * s + x1 * c;
    }
    for (uint i = tid; i < W; i += 256) v[o + i] = vi[o + i] + vb[i];
}

kernel void kernel_core_vit_qkv_bias(
        constant ds4_metal_args_core_vit & args,
        device const float   *qi,
        device const float   *ki,
        device const float   *vi,
        device const float   *qb,
        device const float   *kb,
        device const float   *vb,
        device const int32_t *pos,
        device float         *q,
        device float         *k,
        device float         *v,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    (void)pos;
    if (row >= args.rows) return;
    const uint W = args.n_head * args.head_dim;
    const uint64_t o = (uint64_t)row * W;
    for (uint i = tid; i < W; i += 256) {
        q[o + i] = qi[o + i] + qb[i];
        k[o + i] = ki[o + i] + kb[i];
        v[o + i] = vi[o + i] + vb[i];
    }
}

kernel void kernel_core_vit_bias_residual(
        constant ds4_metal_args_core_vit_rows & args,
        device float       *x,
        device const float *add,
        device const float *bias,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.rows * args.width) return;
    x[gid] += add[gid] + bias[gid % args.width];
}

static inline float core_vit_erf(float x) {
    const float sgn = x < 0.0f ? -1.0f : 1.0f;
    x = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
                            0.254829592f) * t * exp(-x * x);
    return sgn * y;
}

kernel void kernel_core_vit_bias_act(
        constant ds4_metal_args_core_vit & args,
        device float       *x,
        device const float *bias,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.rows * args.width) return;
    float t = x[gid] + (args.mode == 3u ? 0.0f : bias[gid % args.width]);
    if (args.mode == 1u || args.mode == 3u) t = 0.5f * t * (1.0f + core_vit_erf(t * 0.70710678f));
    x[gid] = t;
}

kernel void kernel_core_vit_bias_gelu_tanh(
        constant ds4_metal_args_core_vit & args,
        device float       *x,
        device const float *bias,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.rows * args.width) return;
    const float t = x[gid] + (args.mode == 3u ? 0.0f : bias[gid % args.width]);
    const float c = 0.7978845608f * (t + 0.044715f * t * t * t);
    x[gid] = 0.5f * t * (1.0f + tanh(c));
}

kernel void kernel_core_vit_gather_rows(
        constant ds4_metal_args_core_vit & args,
        device const float   *src,
        device const int32_t *idx,
        device float         *dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.rows * args.width) return;
    const uint row = gid / args.width, col = gid % args.width;
    dst[gid] = src[(uint64_t)idx[row] * args.width + col];
}

kernel void kernel_core_vit_pixel_shuffle(
        constant ds4_metal_args_core_vit & args,
        device const float *src,
        device float       *dst,
        uint gid [[thread_position_in_grid]]) {
    const uint m = args.mode, mm = m * m, out_w = args.width * mm;
    const uint o = gid / out_w, r = gid % out_w;
    if (o >= args.rows) return;
    const uint c = r / mm, s = r % mm, ry = s / m, rx = s % m;
    const uint ow = args.grid_w / m, oy = o / ow, ox = o % ow;
    const uint64_t srow = (uint64_t)(oy * m + ry) * args.grid_w + (ox * m + rx);
    dst[gid] = src[srow * args.width + c];
}
