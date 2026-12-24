
struct ds4_metal_args_dsv41_rope {
    uint width, heads, rows, start, inverse, stride;
    float frequencies[32];
};

static __attribute__((noinline)) void ds41_rope_pair(constant ds4_metal_args_dsv41_rope &args, uint pos,
                                                     device float *x, ulong i, uint lane) {
    const float theta = float(pos) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const float re = x[i], im = x[i + 1u];
    x[i] = core_round_bf16(re * c - im * s);
    x[i + 1u] = core_round_bf16(re * s + im * c);
}

/* layer: own: V4.1's rotary (its frequency table) */
kernel void kernel_dsv41_rope(
        constant ds4_metal_args_dsv41_rope &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    ds41_rope_pair(args, args.start + group.y * args.stride, x,
                   ((ulong)group.y * args.heads + group.x) * args.width + args.width - 64u + 2u * lane, lane);
}

/* layer: own: V4.1's rotary (its frequency table) */
kernel void kernel_dsv41_rope_rows_at(
        constant ds4_metal_args_dsv41_rope *ropes,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    constant ds4_metal_args_dsv41_rope &args = ropes[group.y];
    ds41_rope_pair(args, args.start, x,
                   ((ulong)group.y * args.heads + group.x) * args.width + args.width - 64u + 2u * lane, lane);
}

static inline void ds41_rope_qkv_fp8_store_block(constant ds4_metal_args_dsv41_rope &args, uint pos,
                                                 device float *q, device float *kv,
                                                 device float *window_row, uint block, uint lane) {
    if (block < args.heads) {
        const float theta = float(pos) * args.frequencies[lane];
        const float c = precise::cos(theta);
        const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
        const ulong i = (ulong)block * args.width + args.width - 64u + 2u * lane;
        const float re = q[i], im = q[i + 1u];
        q[i] = core_round_bf16(re * c - im * s);
        q[i + 1u] = core_round_bf16(re * s + im * c);
        return;
    }
    const uint b = block - args.heads;
    const uint nb = args.width / 32u;
    if (b >= nb) return;
    const uint index = b * 32u + lane;
    float value;
    if (b >= nb - 2u) {
        const uint p = (b - (nb - 2u)) * 16u + (lane >> 1u);
        const float theta = float(pos) * args.frequencies[p];
        const float c = precise::cos(theta);
        const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
        const float v = kv[index];
        const float partner = simd_shuffle_xor(v, 1u);
        const float re = (lane & 1u) ? partner : v;
        const float im = (lane & 1u) ? v : partner;
        value = core_round_bf16((lane & 1u) ? (re * s + im * c) : (re * c - im * s));
    } else {
        value = core_round_bf16(kv[index]);
    }
    const float amax = simd_max(abs(value));
    const float scale = core_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
    const float result = core_round_bf16(copysign(core_e4m3fn_dequant(abs(value) / scale), value) * scale);
    kv[index] = result;
    window_row[index] = result;
}

/* layer: own: V4.1's rotary (its frequency table) and its KV cache's FP8 store */
kernel void kernel_dsv41_rope_qkv_fp8_store(
        constant ds4_metal_args_dsv41_rope &args,
        device float *q,
        device float *kv,
        device float *window_row,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    ds41_rope_qkv_fp8_store_block(args, args.start, q, kv, window_row, group.x, lane);
}

/* layer: own: V4.1's rotary (its frequency table) and its KV cache's FP8 store, each row its own session's window */
kernel void kernel_dsv41_rope_qkv_fp8_store_sessions(
        constant ds4_metal_args_dsv41_rope *ropes,
        device float *q,
        device float *kv,
        constant ulong *windows,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.y;
    constant ds4_metal_args_dsv41_rope &args = ropes[row];
    ds41_rope_qkv_fp8_store_block(args, args.start, q + (ulong)row * args.heads * args.width,
                                  kv + (ulong)row * args.width, core_row_floats(windows, row), group.x, lane);
}

/* layer: own: V4.1's rotary (its frequency table) and its KV cache's FP8 store */
kernel void kernel_dsv41_rope_qkv_fp8_store_rows(
        constant ds4_metal_args_dsv41_rope &args,
        device float *q,
        device float *kv,
        device float *window_row,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.y;
    ds41_rope_qkv_fp8_store_block(args, args.start + row * args.stride,
                                  q + (ulong)row * args.heads * args.width,
                                  kv + (ulong)row * args.width,
                                  window_row + (ulong)row * args.width, group.x, lane);
}

static inline void ds41_unrope_pair(constant ds4_metal_args_dsv41_rope &args,
                                    device float *h, uint lane) {
    const float theta = float(args.start) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const ulong i = args.width - 64u + 2u * lane;
    const float re = h[i], im = h[i + 1u];
    h[i] = core_round_bf16(re * c - im * s);
    h[i + 1u] = core_round_bf16(re * s + im * c);
}

static inline void ds41_heads_round_unrope_one(constant ds4_metal_args_dsv41_rope &args,
                                               device float *h, uint lane) {
    const uint body = args.width - 64u;
    for (uint d = lane; d < body; d += 32u) h[d] = core_round_bf16(h[d]);
    const float theta = float(args.start) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const ulong i = body + 2u * lane;
    const float re = core_round_bf16(h[i]), im = core_round_bf16(h[i + 1u]);
    h[i] = core_round_bf16(re * c - im * s);
    h[i + 1u] = core_round_bf16(re * s + im * c);
}

/* layer: own: V4.1's rotary (its frequency table) */
kernel void kernel_dsv41_heads_round_unrope(
        constant ds4_metal_args_dsv41_rope &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    ds41_heads_round_unrope_one(args, x + (ulong)group.x * args.width, lane);
}

/* layer: own: V4.1's rotary (its frequency table) */
kernel void kernel_dsv41_heads_round_unrope_rows(
        constant ds4_metal_args_dsv41_rope *ropes,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    constant ds4_metal_args_dsv41_rope &args = ropes[group.y];
    ds41_heads_round_unrope_one(args, x + ((ulong)group.y * args.heads + group.x) * args.width, lane);
}

static inline void ds41_reduce_round_unrope(int32_t nrows, device const char *htmp,
                                            device float *h, uint rid,
                                            constant ds4_metal_args_dsv41_rope &rope,
                                            ushort tiitg, ushort tiisg, ushort sgitg) {
    const short NWG_ = (short)FC_flash_attn_ext_vec_reduce_NWG;
    const short DV_ = (short)FC_flash_attn_ext_vec_reduce_DV;
    ds4_flash_attn_vec_reduce_at(nrows, htmp, (device char *)h, rid, tiisg, sgitg, NWG_, DV_);
    threadgroup_barrier(mem_flags::mem_device);
    const uint body = rope.width - 64u;
    const uint threads = 32u * (uint)NWG_;
    for (uint d = tiitg; d < body; d += threads) h[d] = core_round_bf16(h[d]);
    if (tiitg < 32u) {
        const float theta = float(rope.start) * rope.frequencies[tiitg];
        const float c = precise::cos(theta);
        const float s = rope.inverse ? -precise::sin(theta) : precise::sin(theta);
        const ulong i = body + 2u * tiitg;
        const float re = core_round_bf16(h[i]), im = core_round_bf16(h[i + 1u]);
        h[i] = core_round_bf16(re * c - im * s);
        h[i + 1u] = core_round_bf16(re * s + im * c);
    }
}

/* layer: own: V4.1's rotary (its frequency table) after the core's reduce */
kernel void kernel_dsv41_flash_reduce_round_unrope(
        constant ds4_metal_args_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        constant ds4_metal_args_dsv41_rope & rope,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    ds41_reduce_round_unrope(args.nrows, htmp, (device float *)dst + (ulong)tgpig * rope.width, tgpig, rope,
                             tiitg, tiisg, sgitg);
}

/* layer: own: V4.1's rotary (its frequency table) after the core's reduce */
kernel void kernel_dsv41_flash_reduce_round_unrope_rows(
        constant ds4_metal_args_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        constant ds4_metal_args_dsv41_rope * ropes,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constant ds4_metal_args_dsv41_rope &rope = ropes[tgpig / ropes[0].heads];
    ds41_reduce_round_unrope(args.nrows, htmp, (device float *)dst + (ulong)tgpig * rope.width, tgpig, rope,
                             tiitg, tiisg, sgitg);
}

/* layer: own: V4.1's rotary (its frequency table) after the core's reduce, each row its own session's group */
kernel void kernel_dsv41_flash_reduce_round_unrope_sessions(
        constant ds4_metal_args_flash_reduce_session * sessions,
        device  const char * htmp,
        device        char * dst,
        constant ds4_metal_args_dsv41_rope * ropes,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig / ropes[0].heads, head = tgpig % ropes[0].heads;
    constant ds4_metal_args_flash_reduce_session &s = sessions[row];
    constant ds4_metal_args_dsv41_rope &rope = ropes[row];
    ds41_reduce_round_unrope(s.nrows, htmp + s.tmp_off,
                             (device float *)dst + ((ulong)s.dst_row * ropes[0].heads + head) * rope.width,
                             s.rid0 + head, rope, tiitg, tiisg, sgitg);
}

struct ds4_metal_args_dsv41_dfly_block_attn {
    uint width;
    uint heads;
    uint slot;
    uint max_slots;
    uint has_ctx;
    float scale;
    ds4_metal_args_dsv41_rope rope;
};

static inline void dsv41_dfly_block_attn_add_impl(
        constant ds4_metal_args_dsv41_dfly_block_attn &args,
        device const float *q,
        device const float *block_kv,
        device const float *block_rel_bias,
        device const float *block_sink,
        device const float *block_gate,
        device const float *block_gate_bias,
        device float *heads,
        uint head,
        uint lane) {
    if (head >= args.heads) return;
    const uint width = args.width;
    const uint slot = args.slot;
    device const float *qh = q + (ulong)head * width;
    device float *oh = heads + (ulong)head * width;
    float logits[16];
    float peak = block_sink[head];
    for (uint j = 0; j <= slot; j++) {
        device const float *kj = block_kv + (ulong)j * width;
        float dot = 0.0f;
        for (uint d = lane; d < width; d += 32u) dot += qh[d] * kj[d];
        dot = simd_sum(dot) * args.scale + block_rel_bias[head * args.max_slots + (slot - j)];
        logits[j] = dot;
        peak = max(peak, dot);
    }
    float denom = exp(block_sink[head] - peak);
    float w[16];
    for (uint j = 0; j <= slot; j++) {
        w[j] = exp(logits[j] - peak);
        denom += w[j];
    }
    const float inv_denom = 1.0f / denom;
    for (uint j = 0; j <= slot; j++) w[j] *= inv_denom;
    const float gate = tanh(block_gate[head] + block_gate_bias[head * args.max_slots + slot]);
    for (uint d = lane; d < width; d += 32u) {
        float acc = 0.0f;
        for (uint j = 0; j <= slot; j++) acc += w[j] * block_kv[(ulong)j * width + d];
        const float base = args.has_ctx ? oh[d] : 0.0f;
        oh[d] = core_round_bf16(base + gate * acc);
    }
    threadgroup_barrier(mem_flags::mem_device);
    ds41_unrope_pair(args.rope, oh, lane);
}

/* layer: own: V4.1 DFly2's gated causal block attention and inverse rotary in attentive correction */
kernel void kernel_dsv41_dfly_block_attn_add(
        constant ds4_metal_args_dsv41_dfly_block_attn &args,
        device const float *q,
        device const float *block_kv,
        device const float *block_rel_bias,
        device const float *block_sink,
        device const float *block_gate,
        device const float *block_gate_bias,
        device float *heads,
        uint head [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    dsv41_dfly_block_attn_add_impl(args, q, block_kv, block_rel_bias, block_sink, block_gate, block_gate_bias, heads,
                                   head, lane);
}

/* layer: own: V4.1 DFly2's stop-gated causal block attention and inverse rotary in attentive correction */
kernel void kernel_dsv41_dfly_block_attn_add_gated(
        constant ds4_metal_args_dsv41_dfly_block_attn &args,
        device const float *q,
        device const float *block_kv,
        device const float *block_rel_bias,
        device const float *block_sink,
        device const float *block_gate,
        device const float *block_gate_bias,
        device float *heads,
        device const uint *stop_flag,
        uint head [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (stop_flag[0] != 0u) return;
    dsv41_dfly_block_attn_add_impl(args, q, block_kv, block_rel_bias, block_sink, block_gate, block_gate_bias, heads,
                                   head, lane);
}

struct ds4_metal_args_dsv41_engram {
    uint width;
    uint rows;
    float eps;
    uint masked;
    uint indexed;
    uint kv_base;
};

static inline ulong ds41_engram_kv_row(constant ds4_metal_args_dsv41_engram &args,
                                       device const uint *kv_row, uint token) {
    return args.indexed ? (ulong)(kv_row[token] - args.kv_base) : (ulong)token;
}

kernel void kernel_dsv41_engram_add(
        constant ds4_metal_args_dsv41_engram &args,
        device float *residual,
        device const float *kv,
        device const float *q_weight,
        device const float *k_weight,
        device const uchar *mask,
        device const uint *kv_row,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (args.masked && !mask[group.x]) return;
    const ulong row = ds41_engram_kv_row(args, kv_row, group.x);
    const ulong offset = ((ulong)group.x * 4u + group.y) * args.width;
    const ulong key_offset = (row * 5u + group.y) * args.width;
    const ulong value_offset = (row * 5u + 4u) * args.width;
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    for (uint i = lane; i < args.width; i += 32u) {
        const float h = residual[offset + i];
        const float k = core_round_bf16(kv[key_offset + i]);
        const uint wi = group.y * args.width + i;
        h2 += h * h;
        k2 += k * k;
        dot += h * (q_weight[wi] * k_weight[wi]) * k;
    }
    h2 = simd_sum(h2);
    k2 = simd_sum(k2);
    dot = simd_sum(dot) * rsqrt(h2 / args.width + args.eps) *
          rsqrt(k2 / args.width + args.eps) * rsqrt(float(args.width));
    const float gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(dot), 1.0e-6f)), dot)));
    for (uint i = lane; i < args.width; i += 32u)
        residual[offset + i] = core_round_bf16(residual[offset + i] +
            gate * core_round_bf16(kv[value_offset + i]));
}

/* layer: own: V4.1's Engram gate */
kernel void kernel_dsv41_engram_add_spread(
        constant ds4_metal_args_dsv41_engram &args,
        device float *residual,
        device const float *kv,
        device const float *q_weight,
        device const float *k_weight,
        device const uchar *mask,
        device const uint *kv_row,
        threadgroup float *sh [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    if (args.masked && !mask[group.x]) return;
    constexpr uint J = 20u;
    const ulong row = ds41_engram_kv_row(args, kv_row, group.x);
    const ulong offset = ((ulong)group.x * 4u + group.y) * args.width;
    const ulong key_offset = (row * 5u + group.y) * args.width;
    const ulong value_offset = (row * 5u + 4u) * args.width;
    const uint i0 = sg * 32u * J + lane;
    float h[J], k[J], qw[J], kw[J];
    for (uint j = 0; j < J; j++) {
        const uint i = i0 + 32u * j;
        const uint wi = group.y * args.width + i;
        h[j] = residual[offset + i];
        k[j] = core_round_bf16(kv[key_offset + i]);
        qw[j] = q_weight[wi];
        kw[j] = k_weight[wi];
    }
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    for (uint s = 0; s < 8u; s++) {
        if (sg == s) {
            if (s) { h2 = sh[lane]; k2 = sh[32u + lane]; dot = sh[64u + lane]; }
            for (uint j = 0; j < J; j++) {
                h2 += h[j] * h[j];
                k2 += k[j] * k[j];
                dot += h[j] * (qw[j] * kw[j]) * k[j];
            }
            if (s < 7u) { sh[lane] = h2; sh[32u + lane] = k2; sh[64u + lane] = dot; }
        }
        if (s < 7u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 7u) {
        h2 = simd_sum(h2);
        k2 = simd_sum(k2);
        dot = simd_sum(dot) * rsqrt(h2 / args.width + args.eps) *
              rsqrt(k2 / args.width + args.eps) * rsqrt(float(args.width));
        const float gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(dot), 1.0e-6f)), dot)));
        if (lane == 0u) sh[96] = gate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = sh[96];
    for (uint j = 0; j < J; j++) {
        const uint i = i0 + 32u * j;
        residual[offset + i] = core_round_bf16(h[j] + gate * core_round_bf16(kv[value_offset + i]));
    }
}

struct ds4_metal_args_dsv41_engram_gather {
    ulong table_offset;
    ulong table_rows;
    uint  n_cols;
    uint  n_rows;
};

static inline bool ds41_engram_decode_elem(uchar scale, uchar code, thread float &out_val) {
    const uint mag = uint(code) & 0x7fu;
    if (mag == 0x7fu || scale == 255u) return false;
    const uint sign_bit = (uint(code) & 0x80u) << 24u;
    if (mag == 0u) {
        out_val = as_type<float>(sign_bit);
        return true;
    }
    const uint e4 = mag >> 3u;
    uint m = mag & 7u;
    int e_base;
    if (e4 != 0u) {
        e_base = int(e4) - 7;
    } else {
        const uint s = clz(m) - 28u;
        m = (m << s) & 7u;
        e_base = -6 - int(s);
    }
    const int f32_exp = e_base + int(scale);
    if (f32_exp >= 255) return false;
    uint bits;
    if (f32_exp >= 1) {
        bits = sign_bit | (uint(f32_exp) << 23u) | (m << 20u);
    } else {
        const uint rshift = uint(1 - f32_exp);
        const uint sub = rshift <= 20u ? (((8u | m) << 20u) >> rshift) : 0u;
        bits = sign_bit | sub;
        bits = (bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u;
    }
    out_val = as_type<float>(bits);
    return true;
}

/* layer: own: V4.1's Engram e4m3_e8m0_32_row264 rows gathered and decoded on the GPU */
kernel void kernel_dsv41_engram_gather(
        constant ds4_metal_args_dsv41_engram_gather &args,
        device const uint  *ids,
        device const uchar *table,
        device float       *out,
        device atomic_uint *bad,
        uint2 tg   [[threadgroup_position_in_grid]],
        uint  lane [[thread_index_in_threadgroup]]) {
    const uint c = tg.x, r = tg.y;
    if (c >= args.n_cols || r >= args.n_rows) return;
    const ulong slot = ulong(r) * args.n_cols + c;
    const uint id = ids[slot];
    if (ulong(id) >= args.table_rows) {
        if (lane == 0u) atomic_store_explicit(bad, 1u, memory_order_relaxed);
        return;
    }
    device const uchar *src = table + args.table_offset + ulong(id) * 264ul;
    device float *dst = out + slot * 256ul;
    bool ok = true;
    for (uint b = 0u; b < 8u; b++) {
        const uchar scale = src[256u + b];
        const uint j = b * 32u + lane;
        float v = 0.0f;
        if (!ds41_engram_decode_elem(scale, src[j], v)) ok = false;
        dst[j] = v;
    }
    if (!ok) atomic_store_explicit(bad, 1u, memory_order_relaxed);
}

struct ds4_metal_args_dsv41_pool {
    uint width;
    uint pairs;
    uint tail;
};

static __attribute__((noinline)) void ds41_pool2_pair(constant ds4_metal_args_dsv41_pool &args,
                                                      device float *out,
                                                      device const float *kv,
                                                      device const float *scores,
                                                      device const float *previous_kv,
                                                      device const float *previous_scores,
                                                      uint2 index) {
    if (index.x >= args.width || index.y >= args.pairs) return;
    const long a = (long)index.y * 2 - args.tail;
    const ulong b = (ulong)(a + 1) * args.width + index.x;
    const float ka = a < 0 ? previous_kv[index.x] : kv[(ulong)a * args.width + index.x];
    const float sa = a < 0 ? previous_scores[index.x] : scores[(ulong)a * args.width + index.x];
    const float sb = scores[b], peak = max(sa, sb);
    const float ea = exp(sa - peak), eb = exp(sb - peak);
    out[(ulong)index.y * args.width + index.x] = core_round_bf16((ka * ea + kv[b] * eb) / (ea + eb));
}

/* layer: own: V4.1's compressor pair pooling */
kernel void kernel_dsv41_pool2(
        constant ds4_metal_args_dsv41_pool &args,
        device float *out,
        device const float *kv,
        device const float *scores,
        device const float *previous_kv,
        device const float *previous_scores,
        uint2 index [[thread_position_in_grid]]) {
    ds41_pool2_pair(args, out, kv, scores, previous_kv, previous_scores, index);
}

/* layer: own: V4.1's compressor pair pooling, each row its own session's pool state */
kernel void kernel_dsv41_pool2_sessions(
        constant ds4_metal_args_dsv41_pool *pools,
        device float *out,
        device const float *kv,
        device const float *scores,
        constant ulong *previous_kv,
        constant ulong *previous_scores,
        uint2 index [[thread_position_in_grid]]) {
    const uint row = index.y;
    constant ds4_metal_args_dsv41_pool &args = pools[row];
    device float *kept_kv = core_row_floats(previous_kv, row), *kept_scores = core_row_floats(previous_scores, row);
    const ulong at = (ulong)row * args.width;
    if (args.pairs) {
        ds41_pool2_pair(args, out + at, kv + at, scores + at, kept_kv, kept_scores, uint2(index.x, 0));
    } else if (index.x < args.width) {
        kept_kv[index.x] = kv[at + index.x];
        kept_scores[index.x] = scores[at + index.x];
    }
}

struct ds4_metal_args_dsv41_candidates {
    uint width;
    uint rows;
    uint start;
    uint ratio;
    uint mask_stride;
};

kernel void kernel_dsv41_candidate_blocks(
        constant ds4_metal_args_dsv41_candidates &args,
        device const float *scores,
        device float *blocks,
        device const float *unused,
        uint2 index [[thread_position_in_grid]]) {
    (void)unused;
    const uint count = (args.width + 7u) / 8u;
    if (index.x >= count || index.y >= args.rows) return;
    const uint visible = min(args.width, (args.start + index.y + 1u) / args.ratio);
    float best = -INFINITY;
    for (uint i = index.x * 8u; i < min(visible, (index.x + 1u) * 8u); i++)
        best = max(best, scores[(ulong)index.y * args.width + i]);
    if (visible && index.x == (visible - 1u) / 8u) best = INFINITY;
    blocks[(ulong)index.y * count + index.x] = best;
}

kernel void kernel_dsv41_candidate_filter(
        constant ds4_metal_args_dsv41_candidates &args,
        device const float *scores,
        device float *out,
        device const float *block_mask,
        uint2 index [[thread_position_in_grid]]) {
    if (index.x >= args.width || index.y >= args.rows) return;
    const ulong offset = (ulong)index.y * args.width + index.x;
    const uint stride = args.mask_stride ? args.mask_stride : (args.width + 7u) / 8u;
    const uint visible = min(args.width, (args.start + index.y + 1u) / args.ratio);
    out[offset] = index.x < visible &&
        block_mask[(ulong)index.y * stride + index.x / 8u] == 0.0f
        ? scores[offset] : -INFINITY;
}

struct ds4_metal_args_dsv41_carry {
    uint width, rows, words, format, pack, cols;
};

kernel void kernel_dsv41_carry_copy(
        constant ds4_metal_args_dsv41_carry &args,
        device uint *packed, device float *plain,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const ulong row = group.y;
    if (args.format == 2u) {
        const uint col4 = group.x * 128u + tid;
        if (col4 * 4u >= args.cols) return;
        device ushort4 *p = (device ushort4 *)(packed + row * args.words) + col4;
        device float4 *f = (device float4 *)(plain + row * args.width) + col4;
        if (args.pack) {
            const uint4 u = as_type<uint4>(*f);
            *p = ushort4(u >> 16u);
        } else {
            const ushort4 h = *p;
            *f = as_type<float4>(uint4(h) << 16u);
        }
    } else if (args.format == 3u) {
        const uint col4 = group.x * 128u + tid;
        if (col4 * 4u >= args.cols) return;
        const uint word = col4 >> 3u;
        const uint shift = (col4 & 7u) << 2u;
        if (args.pack) {
            const float4 v = *((device const float4 *)(plain + row * args.width) + col4);
            const uint b4 = (v.x == 0.0f ? 1u : 0u) | (v.y == 0.0f ? 2u : 0u) |
                            (v.z == 0.0f ? 4u : 0u) | (v.w == 0.0f ? 8u : 0u);
            uint bits = b4 << shift;
            bits |= simd_shuffle_xor(bits, 1);
            bits |= simd_shuffle_xor(bits, 2);
            bits |= simd_shuffle_xor(bits, 4);
            if ((lane & 7u) == 0u) packed[row * args.words + word] = bits;
        } else {
            const uint b4 = (packed[row * args.words + word] >> shift) & 15u;
            *((device float4 *)(plain + row * args.width) + col4) = float4(
                (b4 & 1u) ? 0.0f : -INFINITY,
                (b4 & 2u) ? 0.0f : -INFINITY,
                (b4 & 4u) ? 0.0f : -INFINITY,
                (b4 & 8u) ? 0.0f : -INFINITY);
        }
    } else if (args.format == 0u) {
        const uint col = group.x * 128u + tid;
        if (col >= args.cols) return;
        device ushort *p = (device ushort *)(packed + row * args.words);
        if (args.pack) p[col] = ushort(as_type<uint>(plain[row * args.width + col]) >> 16);
        else plain[row * args.width + col] = as_type<float>(uint(p[col]) << 16);
    } else {
        const uint col = group.x * 128u + tid;
        const uint word = col / 32u;
        if (args.pack) {
            const bool allowed = col < args.cols && plain[row * args.width + col] == 0.0f;
            const uint bits = simd_sum(allowed ? 1u << lane : 0u);
            if (!lane && word < (args.cols + 31u) / 32u) packed[row * args.words + word] = bits;
        } else if (col < args.cols) {
            const uint bits = packed[row * args.words + word];
            plain[row * args.width + col] = bits & (1u << lane) ? 0.0f : -INFINITY;
        }
    }
}

#ifdef DS4_METAL_HAS_TENSOR
kernel void kernel_dsv41_indexer_pack(
        constant uint4 &args,
        device const float *q, device const uchar *keys,
        device uint *flags, device bfloat *packed_q, device bfloat *packed_keys,
        threadgroup uint *valid [[threadgroup(0)]],
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const bool query = group < args.y;
    const uint count = query ? 32u * 128u : 64u * 128u;
    const ulong offset = query ? (ulong)group * count : (ulong)(group - args.y) * count;
    bool exact = true;
    for (uint i = tid; i < count; i += 128u) {
        const float value = query ? q[offset + i] :
            offset + i < (ulong)args.x * 128u ? core_fp4_e8m0_packed_load(keys, offset + i) : 0.0f;
        const bfloat converted = bfloat(value);
        if (query) packed_q[offset + i] = converted;
        else packed_keys[offset + i] = converted;
        exact = exact && float(converted) == value;
    }
    const bool same = simd_all(exact);
    if (!(tid % 32u)) valid[tid / 32u] = same;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) flags[group] = valid[0] && valid[1] && valid[2] && valid[3];
}

/* layer: own: V4.1's indexer over its own KV cache's packed FP4 key rows */
kernel void kernel_dsv41_indexer_scores_packed(
        constant uint4 &args, constant uint2 &range,
        device const float *q, device const float *weights,
        device const uchar *keys, device float *scores,
        device const uint *flags, device const bfloat *packed_q,
        device const bfloat *packed_keys,
        threadgroup float *scratch [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int HEADS = 32, KEYS = 64, DIM = 128;
    const uint width = args.x, token = group.y, row0 = group.x * KEYS;
    const uint visible = (args.z + token + 1u) / args.w;
    if (row0 >= visible) {
        if (tid < KEYS && row0 + tid < width)
            scores[(ulong)token * width + row0 + tid] = -INFINITY;
        return;
    }
    matmul2d<matmul2d_descriptor(HEADS, KEYS, DIM, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto result = tensor(scratch, dextents<int32_t, 2>(KEYS, HEADS));
    if (flags[range.y + token] && flags[range.x + group.x]) {
        auto query = tensor((device bfloat *)packed_q + (ulong)(range.y + token) * HEADS * DIM,
                             dextents<int32_t, 2>(DIM, HEADS));
        auto key = tensor((device bfloat *)packed_keys + (ulong)row0 * DIM,
                           dextents<int32_t, 2>(DIM, KEYS));
        auto dots = mm.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
        for (uint16_t i = 0; i < dots.get_capacity(); i++)
            if (dots.is_valid_element(i)) dots[i] = 0;
        mm.run(query, key, dots);
        dots.store(result);
    } else {
        for (uint i = tid; i < uint(HEADS * KEYS); i += 128u) {
            const uint h = i / uint(KEYS), r = i % uint(KEYS);
            float dot = 0.0f;
            if (row0 + r < width) {
                device const float *qh = q + ((ulong)token * HEADS + h) * DIM;
                for (uint d = 0; d < uint(DIM); d++)
                    dot += qh[d] * core_fp4_e8m0_packed_load(keys, (ulong)(row0 + r) * DIM + d);
            }
            scratch[h * KEYS + r] = dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < KEYS && row0 + tid < width) {
        float sum = 0;
        for (uint h = 0; h < HEADS; h++)
            sum += max(scratch[h * KEYS + tid] * (1.0f / 64.0f), 0.0f) * weights[token * HEADS + h];
        scores[(ulong)token * width + row0 + tid] = row0 + tid < visible ? sum : -INFINITY;
    }
}

/* layer: own: V4.1's indexer over its own KV cache's f32 key rows */
kernel void kernel_dsv41_indexer_pack_f32(
        constant uint4 &args,
        device const float *q, device const float *keys,
        device uint *flags, device bfloat *packed_q, device bfloat *packed_keys,
        threadgroup uint *valid [[threadgroup(0)]],
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const bool query = group < args.y;
    const uint count = query ? 32u * 128u : 64u * 128u;
    const ulong offset = query ? (ulong)group * count : (ulong)(group - args.y) * count;
    bool exact = true;
    for (uint i = tid; i < count; i += 128u) {
        const float value = query ? q[offset + i] :
            offset + i < (ulong)args.x * 128u ? keys[offset + i] : 0.0f;
        const bfloat converted = bfloat(value);
        if (query) packed_q[offset + i] = converted;
        else packed_keys[offset + i] = converted;
        exact = exact && float(converted) == value;
    }
    const bool same = simd_all(exact);
    if (!(tid % 32u)) valid[tid / 32u] = same;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) flags[group] = valid[0] && valid[1] && valid[2] && valid[3];
}

/* layer: own: V4.1's indexer over its own KV cache's f32 key rows */
kernel void kernel_dsv41_indexer_scores_packed_f32(
        constant uint4 &args, constant uint2 &range,
        device const float *q, device const float *weights,
        device const float *keys, device float *scores,
        device const uint *flags, device const bfloat *packed_q,
        device const bfloat *packed_keys,
        threadgroup float *scratch [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int HEADS = 32, KEYS = 64, DIM = 128;
    const uint width = args.x, token = group.y, row0 = group.x * KEYS;
    const uint visible = (args.z + token + 1u) / args.w;
    if (row0 >= visible) {
        if (tid < KEYS && row0 + tid < width)
            scores[(ulong)token * width + row0 + tid] = -INFINITY;
        return;
    }
    matmul2d<matmul2d_descriptor(HEADS, KEYS, DIM, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto result = tensor(scratch, dextents<int32_t, 2>(KEYS, HEADS));
    if (flags[range.y + token] && flags[range.x + group.x]) {
        auto query = tensor((device bfloat *)packed_q + (ulong)(range.y + token) * HEADS * DIM,
                             dextents<int32_t, 2>(DIM, HEADS));
        auto key = tensor((device bfloat *)packed_keys + (ulong)row0 * DIM,
                           dextents<int32_t, 2>(DIM, KEYS));
        auto dots = mm.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
        for (uint16_t i = 0; i < dots.get_capacity(); i++)
            if (dots.is_valid_element(i)) dots[i] = 0;
        mm.run(query, key, dots);
        dots.store(result);
    } else {
        auto query = tensor((device float *)q + (ulong)token * HEADS * DIM,
                             dextents<int32_t, 2>(DIM, HEADS));
        auto all_keys = tensor((device float *)keys, dextents<int32_t, 2>(DIM, int(width)));
        auto key = all_keys.slice(0, int(row0));
        auto dots = mm.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
        for (uint16_t i = 0; i < dots.get_capacity(); i++)
            if (dots.is_valid_element(i)) dots[i] = 0;
        mm.run(query, key, dots);
        dots.store(result);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < KEYS && row0 + tid < width) {
        float sum = 0;
        for (uint h = 0; h < HEADS; h++)
            sum += max(scratch[h * KEYS + tid] * (1.0f / 64.0f), 0.0f) * weights[token * HEADS + h];
        scores[(ulong)token * width + row0 + tid] = row0 + tid < visible ? sum : -INFINITY;
    }
}
#endif

struct ds4_metal_args_dsv41_moe_tiles {
    uint n_tokens;
    uint n_slots;
    uint n_total_expert;
    uint own_first;
    uint own_count;
    uint mid1_x_groups;
    uint midn_x_groups;
    uint down1_x_groups;
    uint downn_x_groups;
    uint max_tile_pairs;
};

struct ds4_metal_args_dsv41_moe {
    uint n_tokens;
    uint n_slots;
    uint in_dim;
    uint out_dim;
    uint row_bytes;
    uint expert_first;
    uint own_first;
    uint own_count;
    ulong expert_bytes;
    float swiglu_clamp;
    uint expand_hc;
    uint shared_row_bytes;
};

/* layer: own: V4.1's tiled MoE active-expert grouping for IQ2_XXS and Q2_K */
kernel void kernel_dsv41_moe_tiles_plan(
        constant ds4_metal_args_dsv41_moe_tiles &args,
        device const int *selected,
        device uint *packed_pairs,
        device uint4 *tiles,
        device uint *indirect,
        ushort tiitg [[thread_index_in_threadgroup]]) {
    threadgroup ushort counts[512];
    threadgroup ushort offsets[512];
    for (uint e = tiitg; e < args.n_total_expert; e += 32u) counts[e] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0u) {
        const uint pairs = args.n_tokens * args.n_slots;
        const int own_lo = (int)args.own_first;
        const int own_hi = own_lo + (int)args.own_count;
        for (uint p = 0u; p < pairs; p++) {
            const int e = selected[p];
            if (e >= own_lo && e < own_hi) counts[(uint)e]++;
        }
        uint cur = 0u, nt1 = 0u, ntn = 0u;
        const uint mt = args.max_tile_pairs;
        for (uint e = 0u; e < args.n_total_expert; e++) {
            const uint c = counts[e];
            offsets[e] = (ushort)cur;
            if (c == 0u) continue;
            for (uint off = 0u; off < c; off += mt) {
                const uint take = min(mt, c - off);
                if (take == 1u) tiles[nt1++] = uint4(e, cur + off, 1u, 0u);
                else tiles[256u + ntn++] = uint4(e, cur + off, take, 0u);
            }
            cur += c;
        }
        for (uint p = 0u; p < pairs; p++) {
            const int e = selected[p];
            if (e >= own_lo && e < own_hi) {
                const uint pos = (uint)offsets[(uint)e];
                offsets[(uint)e] = (ushort)(pos + 1u);
                packed_pairs[pos] = p;
            }
        }
        indirect[0] = args.mid1_x_groups;
        indirect[1] = nt1;
        indirect[2] = 1u;
        indirect[3] = args.midn_x_groups;
        indirect[4] = ntn;
        indirect[5] = 1u;
        indirect[6] = args.down1_x_groups;
        indirect[7] = nt1;
        indirect[8] = 1u;
        indirect[9] = args.downn_x_groups;
        indirect[10] = ntn;
        indirect[11] = 1u;
    }
}

static inline float dsv41_swiglu_w(float g, float u, float c, float rw) {
    if (c > 1.0e-6f) { g = min(g, c); u = clamp(u, -c, c); }
    return (g / (1.0f + exp(-g))) * u * rw;
}

/* layer: own: V4.1's single-token IQ2_XXS routed MoE gate/up/SwiGLU */
kernel void kernel_dsv41_moe_mid_iq2xxs_c1(
        constant ds4_metal_args_dsv41_moe &args,
        device const char *gate_base,
        device const char *up_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *x,
        device float *mid,
        device const float *weights,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 sgrid4[512];
    threadgroup half4 ssign4[256];
    {
        const ulong gv = ds4_metal_iq2xxs_grid[tiitg];
        sgrid4[tiitg * 2u] = half4(as_type<uchar4>((uint)(gv & 0xfffffffful)));
        sgrid4[tiitg * 2u + 1u] = half4(as_type<uchar4>((uint)(gv >> 32)));
        if (tiitg < 128u) {
            const uint ks = ds4_metal_ksigns_iq2xs[tiitg];
            ssign4[tiitg * 2u] = half4((ks &   1u) ? -1.0h : 1.0h, (ks &   2u) ? -1.0h : 1.0h,
                                       (ks &   4u) ? -1.0h : 1.0h, (ks &   8u) ? -1.0h : 1.0h);
            ssign4[tiitg * 2u + 1u] = half4((ks &  16u) ? -1.0h : 1.0h, (ks &  32u) ? -1.0h : 1.0h,
                                            (ks &  64u) ? -1.0h : 1.0h, (ks & 128u) ? -1.0h : 1.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 4u;
    if (r0 >= args.out_dim) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p0 = packed_pairs[tile.y];
    const ulong ebase = (ulong)(expert - args.expert_first) * args.expert_bytes;
    const uint nb32 = (args.in_dim / 256u) * 8u;
    const uint ix = (uint)tiisg;
    const ulong rb_h = args.row_bytes / 2u;
    device const float *x0 = x + (ulong)(p0 / args.n_slots) * args.in_dim;
    float sumg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sumu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 yl[8];
    device const float4 *y4 = (device const float4 *)(x0 + 32u * ix);
    for (uint ib32 = ix; ib32 < nb32; ib32 += 32u) {
        for (short k = 0; k < 8; ++k) yl[k] = y4[k];
        const uint ibl = ib32 >> 3u;
        const uint ib = ib32 & 7u;
        const ulong bo = ebase + (ulong)r0 * args.row_bytes + (ulong)ibl * 66u;
        device const half *dhg = (device const half *)(gate_base + bo);
        device const half *dhu = (device const half *)(up_base + bo);
        device const ushort *qg = (device const ushort *)(gate_base + bo + 2u) + 4u * ib;
        device const ushort *qu = (device const ushort *)(up_base + bo + 2u) + 4u * ib;
        for (uint row = 0u; row < 4u; ++row) {
            if (r0 + row >= args.out_dim) break;
            device const uchar *aux8g = (device const uchar *)qg;
            device const uchar *aux8u = (device const uchar *)qu;
            const uint aux32g = (uint)qg[2] | ((uint)qg[3] << 16);
            const uint aux32u = (uint)qu[2] | ((uint)qu[3] << 16);
            const float dg = float(dhg[0]) * (0.5f + float(aux32g >> 28));
            const float du = float(dhu[0]) * (0.5f + float(aux32u >> 28));
            float sg = 0.0f, su = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                const uint gig = (uint)aux8g[l] * 2u;
                const uint sig = ((aux32g >> (7u * l)) & 127u) * 2u;
                const float4 wg0 = float4(sgrid4[gig] * ssign4[sig]);
                const float4 wg1 = float4(sgrid4[gig + 1u] * ssign4[sig + 1u]);
                sg += dot(yl[2u * l], wg0) + dot(yl[2u * l + 1u], wg1);
                const uint giu = (uint)aux8u[l] * 2u;
                const uint siu = ((aux32u >> (7u * l)) & 127u) * 2u;
                const float4 wu0 = float4(sgrid4[giu] * ssign4[siu]);
                const float4 wu1 = float4(sgrid4[giu + 1u] * ssign4[siu + 1u]);
                su += dot(yl[2u * l], wu0) + dot(yl[2u * l + 1u], wu1);
            }
            sumg[row] += dg * sg;
            sumu[row] += du * su;
            dhg += rb_h; dhu += rb_h; qg += rb_h; qu += rb_h;
        }
        y4 += 256u;
    }
    float4 rg, ru;
    for (uint row = 0u; row < 4u; ++row) {
        rg[row] = simd_sum(sumg[row]);
        ru[row] = simd_sum(sumu[row]);
    }
    if (tiisg < 4u && r0 + tiisg < args.out_dim) {
        mid[(ulong)p0 * args.out_dim + r0 + tiisg] =
            dsv41_swiglu_w(rg[tiisg] * 0.25f, ru[tiisg] * 0.25f, args.swiglu_clamp, weights[p0]);
    }
}

/* layer: own: V4.1's dequant-once tiled IQ2_XXS routed MoE gate/up/SwiGLU for 2..4 tokens */
kernel void kernel_dsv41_moe_mid_iq2xxs_cn(
        constant ds4_metal_args_dsv41_moe &args,
        device const char *gate_base,
        device const char *up_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *x,
        device float *mid,
        device const float *weights,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 sgrid4[512];
    threadgroup half4 ssign4[256];
    {
        const ulong gv = ds4_metal_iq2xxs_grid[tiitg];
        sgrid4[tiitg * 2u] = half4(as_type<uchar4>((uint)(gv & 0xfffffffful)));
        sgrid4[tiitg * 2u + 1u] = half4(as_type<uchar4>((uint)(gv >> 32)));
        if (tiitg < 128u) {
            const uint ks = ds4_metal_ksigns_iq2xs[tiitg];
            ssign4[tiitg * 2u] = half4((ks &   1u) ? -1.0h : 1.0h, (ks &   2u) ? -1.0h : 1.0h,
                                       (ks &   4u) ? -1.0h : 1.0h, (ks &   8u) ? -1.0h : 1.0h);
            ssign4[tiitg * 2u + 1u] = half4((ks &  16u) ? -1.0h : 1.0h, (ks &  32u) ? -1.0h : 1.0h,
                                            (ks &  64u) ? -1.0h : 1.0h, (ks & 128u) ? -1.0h : 1.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (r0 >= args.out_dim) return;
    const uint4 tile = tiles[256u + tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const ulong ebase = (ulong)(expert - args.expert_first) * args.expert_bytes;
    const uint nb32 = (args.in_dim / 256u) * 8u;
    const uint ix = (uint)tiisg;
    const ulong rb_h = args.row_bytes / 2u;
    const uint p0 = packed_pairs[p_start];
    const uint p1 = packed_pairs[p_start + 1u];
    const uint p2 = count > 2u ? packed_pairs[p_start + 2u] : p0;
    const uint p3 = count > 3u ? packed_pairs[p_start + 3u] : p0;
    device const float *x0 = x + (ulong)(p0 / args.n_slots) * args.in_dim;
    device const float *x1 = x + (ulong)(p1 / args.n_slots) * args.in_dim;
    device const float *x2 = x + (ulong)(p2 / args.n_slots) * args.in_dim;
    device const float *x3 = x + (ulong)(p3 / args.n_slots) * args.in_dim;
    float4 sumg0 = 0.0f, sumu0 = 0.0f;
    float4 sumg1 = 0.0f, sumu1 = 0.0f;
    const bool has_r1 = r0 + 1u < args.out_dim;
    for (uint ib32 = ix; ib32 < nb32; ib32 += 32u) {
        const uint ibl = ib32 >> 3u;
        const uint ib = ib32 & 7u;
        const uint yo = ib32 * 32u;
        const ulong bo = ebase + (ulong)r0 * args.row_bytes + (ulong)ibl * 66u;
        device const half *dhg = (device const half *)(gate_base + bo);
        device const half *dhu = (device const half *)(up_base + bo);
        device const ushort *qg = (device const ushort *)(gate_base + bo + 2u) + 4u * ib;
        device const ushort *qu = (device const ushort *)(up_base + bo + 2u) + 4u * ib;
        for (uint row = 0u; row < 2u; ++row) {
            if (row == 1u && !has_r1) break;
            device const uchar *aux8g = (device const uchar *)qg;
            device const uchar *aux8u = (device const uchar *)qu;
            const uint aux32g = (uint)qg[2] | ((uint)qg[3] << 16);
            const uint aux32u = (uint)qu[2] | ((uint)qu[3] << 16);
            const float dg = float(dhg[0]) * (0.5f + float(aux32g >> 28));
            const float du = float(dhu[0]) * (0.5f + float(aux32u >> 28));
            float4 sg = 0.0f, su = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                const uint gig = (uint)aux8g[l] * 2u;
                const uint giu = (uint)aux8u[l] * 2u;
                const uint sig = ((aux32g >> (7u * l)) & 127u) * 2u;
                const uint siu = ((aux32u >> (7u * l)) & 127u) * 2u;
                const float4 wg0 = float4(sgrid4[gig] * ssign4[sig]);
                const float4 wg1 = float4(sgrid4[gig + 1u] * ssign4[sig + 1u]);
                const float4 wu0 = float4(sgrid4[giu] * ssign4[siu]);
                const float4 wu1 = float4(sgrid4[giu + 1u] * ssign4[siu + 1u]);
                const uint ylo = yo + l * 8u;
                device const float4 *xk = (device const float4 *)(x0 + ylo);
                float4 ya = xk[0], yb = xk[1];
                sg.x += dot(ya, wg0) + dot(yb, wg1);
                su.x += dot(ya, wu0) + dot(yb, wu1);
                xk = (device const float4 *)(x1 + ylo);
                ya = xk[0]; yb = xk[1];
                sg.y += dot(ya, wg0) + dot(yb, wg1);
                su.y += dot(ya, wu0) + dot(yb, wu1);
                if (count > 2u) {
                    xk = (device const float4 *)(x2 + ylo);
                    ya = xk[0]; yb = xk[1];
                    sg.z += dot(ya, wg0) + dot(yb, wg1);
                    su.z += dot(ya, wu0) + dot(yb, wu1);
                    if (count > 3u) {
                        xk = (device const float4 *)(x3 + ylo);
                        ya = xk[0]; yb = xk[1];
                        sg.w += dot(ya, wg0) + dot(yb, wg1);
                        su.w += dot(ya, wu0) + dot(yb, wu1);
                    }
                }
            }
            if (row == 0u) { sumg0 += dg * sg; sumu0 += du * su; }
            else { sumg1 += dg * sg; sumu1 += du * su; }
            dhg += rb_h; dhu += rb_h; qg += rb_h; qu += rb_h;
        }
    }
    const float c = args.swiglu_clamp;
    const float rw0 = weights[p0], rw1 = weights[p1];
    const float rw2 = count > 2u ? weights[p2] : 0.0f;
    const float rw3 = count > 3u ? weights[p3] : 0.0f;
    for (uint row = 0u; row < 2u; ++row) {
        if (row == 1u && !has_r1) break;
        const uint rr = r0 + row;
        const float4 sgv = row == 0u ? sumg0 : sumg1;
        const float4 suv = row == 0u ? sumu0 : sumu1;
        const float g0 = simd_sum(sgv.x) * 0.25f, u0 = simd_sum(suv.x) * 0.25f;
        const float g1 = simd_sum(sgv.y) * 0.25f, u1 = simd_sum(suv.y) * 0.25f;
        if (tiisg == 0u) {
            mid[(ulong)p0 * args.out_dim + rr] = dsv41_swiglu_w(g0, u0, c, rw0);
            mid[(ulong)p1 * args.out_dim + rr] = dsv41_swiglu_w(g1, u1, c, rw1);
        }
        if (count > 2u) {
            const float g2 = simd_sum(sgv.z) * 0.25f, u2 = simd_sum(suv.z) * 0.25f;
            if (tiisg == 0u) mid[(ulong)p2 * args.out_dim + rr] = dsv41_swiglu_w(g2, u2, c, rw2);
            if (count > 3u) {
                const float g3 = simd_sum(sgv.w) * 0.25f, u3 = simd_sum(suv.w) * 0.25f;
                if (tiisg == 0u) mid[(ulong)p3 * args.out_dim + rr] = dsv41_swiglu_w(g3, u3, c, rw3);
            }
        }
    }
}

/* layer: own: V4.1's single-token Q2_K routed MoE down projection */
kernel void kernel_dsv41_moe_down_q2k_c1(
        constant ds4_metal_args_dsv41_moe &args,
        device const char *down_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 4u;
    if (row0 >= args.out_dim) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p0 = packed_pairs[tile.y];
    const ulong ebase = (ulong)(expert - args.expert_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256u;
    const uint ix = (uint)tiisg / 8u, it = (uint)tiisg % 8u;
    const uint iq = it / 4u, ir = it % 4u, is = (8u * ir) / 16u;
    const ulong rb_h = args.row_bytes / 2u;
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float yl[32];
    device const float *y4 = mid + (ulong)p0 * args.in_dim + ix * 256u + 128u * iq + 8u * ir;
    for (uint ib = ix; ib < nb; ib += 4u) {
        float4 sumy = 0.0f;
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32]; sumy[1] += yl[i + 8];
            yl[i + 16] = y4[i + 64]; sumy[2] += yl[i + 16];
            yl[i + 24] = y4[i + 96]; sumy[3] += yl[i + 24];
        }
        const ulong bo = ebase + (ulong)row0 * args.row_bytes + (ulong)ib * 84u;
        device const uchar *sc = (device const uchar *)(down_base + bo) + 8u * iq + is;
        device const ushort *qs = (device const ushort *)(down_base + bo + 16u) + 16u * iq + 4u * ir;
        device const half *dh = (device const half *)(down_base + bo + 80u);
        for (uint row = 0u; row < 4u; ++row) {
            if (row0 + row >= args.out_dim) break;
            float4 acc1 = 0.0f, acc2 = 0.0f;
            for (int i = 0; i < 8; i += 2) {
                const uint qv = (uint)qs[i / 2];
                acc1[0] += yl[i + 0] * float(qv & 0x0003u);
                acc2[0] += yl[i + 1] * float(qv & 0x0300u);
                acc1[1] += yl[i + 8] * float(qv & 0x000cu);
                acc2[1] += yl[i + 9] * float(qv & 0x0c00u);
                acc1[2] += yl[i + 16] * float(qv & 0x0030u);
                acc2[2] += yl[i + 17] * float(qv & 0x3000u);
                acc1[3] += yl[i + 24] * float(qv & 0x00c0u);
                acc2[3] += yl[i + 25] * float(qv & 0xc000u);
            }
            const float dall = float(dh[0]);
            const float dmin = float(dh[1]) * (1.0f / 16.0f);
            sumf[row] += dall * ((acc1[0] + (1.0f / 256.0f) * acc2[0]) * float(sc[0] & 0xFu) +
                                 (acc1[1] + (1.0f / 256.0f) * acc2[1]) * float(sc[2] & 0xFu) * (1.0f / 4.0f) +
                                 (acc1[2] + (1.0f / 256.0f) * acc2[2]) * float(sc[4] & 0xFu) * (1.0f / 16.0f) +
                                 (acc1[3] + (1.0f / 256.0f) * acc2[3]) * float(sc[6] & 0xFu) * (1.0f / 64.0f)) -
                         dmin * (sumy[0] * float(sc[0] & 0xF0u) + sumy[1] * float(sc[2] & 0xF0u) +
                                 sumy[2] * float(sc[4] & 0xF0u) + sumy[3] * float(sc[6] & 0xF0u));
            sc += args.row_bytes; qs += rb_h; dh += rb_h;
        }
        y4 += 4u * 256u;
    }
    float4 rv;
    for (uint row = 0u; row < 4u; ++row) rv[row] = simd_sum(sumf[row]);
    if (tiisg < 4u && row0 + tiisg < args.out_dim) {
        part[(ulong)p0 * args.out_dim + row0 + tiisg] = rv[tiisg];
    }
}

/* layer: own: V4.1's dequant-once tiled Q2_K routed MoE down projection for 2..4 tokens */
kernel void kernel_dsv41_moe_down_q2k_cn(
        constant ds4_metal_args_dsv41_moe &args,
        device const char *down_base,
        device const uint *packed_pairs,
        device const uint4 *tiles,
        device const float *mid,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_dim) return;
    const uint4 tile = tiles[256u + tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const ulong ebase = (ulong)(expert - args.expert_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    const uint ix = (uint)tiisg / 8u, it = (uint)tiisg % 8u;
    const uint iq = it / 4u, ir = it % 4u, is = (8u * ir) / 16u;
    const bool has_r1 = row0 + 1u < args.out_dim;
    float sumf[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint y_off = ib * 256u + 128u * iq + 8u * ir;
        ushort qv[2][4];
        uchar sv[2][4];
        float dall[2], dmin[2];
        for (uint r = 0u; r < 2u; r++) {
            const uint rr = r == 0u || !has_r1 ? row0 : row0 + 1u;
            device const uchar *blk = (device const uchar *)(down_base + ebase + (ulong)rr * args.row_bytes + (ulong)ib * 84u);
            device const uchar *sc = blk + 8u * iq + is;
            device const ushort *qsp = (device const ushort *)(blk + 16u) + 16u * iq + 4u * ir;
            qv[r][0] = qsp[0]; qv[r][1] = qsp[1]; qv[r][2] = qsp[2]; qv[r][3] = qsp[3];
            sv[r][0] = sc[0]; sv[r][1] = sc[2]; sv[r][2] = sc[4]; sv[r][3] = sc[6];
            dall[r] = float(*(device const half *)(blk + 80u));
            dmin[r] = float(*(device const half *)(blk + 82u)) * (1.0f / 16.0f);
        }
        for (uint j = 0u; j < count; j++) {
            device const float *y4 = mid + (ulong)pairs[j] * args.in_dim + y_off;
            float yl[32];
            float4 sumy = 0.0f;
            for (short i = 0; i < 8; ++i) {
                yl[i + 0] = y4[i + 0]; sumy[0] += yl[i + 0];
                yl[i + 8] = y4[i + 32]; sumy[1] += yl[i + 8];
                yl[i + 16] = y4[i + 64]; sumy[2] += yl[i + 16];
                yl[i + 24] = y4[i + 96]; sumy[3] += yl[i + 24];
            }
            for (uint r = 0u; r < 2u; r++) {
                float4 acc1 = 0.0f, acc2 = 0.0f;
                for (int i = 0; i < 8; i += 2) {
                    const uint q = (uint)qv[r][i / 2];
                    acc1[0] += yl[i + 0] * float(q & 0x0003u);
                    acc2[0] += yl[i + 1] * float(q & 0x0300u);
                    acc1[1] += yl[i + 8] * float(q & 0x000cu);
                    acc2[1] += yl[i + 9] * float(q & 0x0c00u);
                    acc1[2] += yl[i + 16] * float(q & 0x0030u);
                    acc2[2] += yl[i + 17] * float(q & 0x3000u);
                    acc1[3] += yl[i + 24] * float(q & 0x00c0u);
                    acc2[3] += yl[i + 25] * float(q & 0xc000u);
                }
                sumf[r][j] += dall[r] * ((acc1[0] + (1.0f / 256.0f) * acc2[0]) * float(sv[r][0] & 0xFu) +
                                         (acc1[1] + (1.0f / 256.0f) * acc2[1]) * float(sv[r][1] & 0xFu) * (1.0f / 4.0f) +
                                         (acc1[2] + (1.0f / 256.0f) * acc2[2]) * float(sv[r][2] & 0xFu) * (1.0f / 16.0f) +
                                         (acc1[3] + (1.0f / 256.0f) * acc2[3]) * float(sv[r][3] & 0xFu) * (1.0f / 64.0f)) -
                              dmin[r] * (sumy[0] * float(sv[r][0] & 0xF0u) + sumy[1] * float(sv[r][1] & 0xF0u) +
                                         sumy[2] * float(sv[r][2] & 0xF0u) + sumy[3] * float(sv[r][3] & 0xF0u));
            }
        }
    }
    for (uint r = 0u; r < 2u; r++) {
        if (r == 1u && !has_r1) break;
        const uint rr = row0 + r;
        for (uint j = 0u; j < count; j++) {
            const float v = simd_sum(sumf[r][j]);
            if (tiisg == 0u) part[(ulong)pairs[j] * args.out_dim + rr] = v;
        }
    }
}

/* layer: own: V4.1's Q8_0 shared expert down projection over 2..16 tokens */
kernel void kernel_dsv41_moe_shared_down_q8(
        constant ds4_metal_args_dsv41_moe &args,
        device const char *shared_down_base,
        device const float *shared_mid,
        device float *shared_out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 4u;
    if (row0 >= args.out_dim) return;
    const uint nb = args.in_dim / 32u;
    const uint ib0 = (uint)tiisg / 4u;
    const uint iq = ((uint)tiisg % 4u) * 8u;
    for (uint tok0 = 0u; tok0 < args.n_tokens; tok0 += 8u) {
        const uint cnt = min(8u, args.n_tokens - tok0);
        for (uint r = 0u; r < 4u; r++) {
            const uint rr = row0 + r;
            if (rr >= args.out_dim) break;
            device const block_q8_0 *br = (device const block_q8_0 *)(shared_down_base + (ulong)rr * args.shared_row_bytes);
            float4 acc0 = 0.0f, acc1 = 0.0f;
            for (uint ib = ib0; ib < nb; ib += 8u) {
                const uint yo = ib * 32u + iq;
                const float d = float(br[ib].d);
                device const char2 *q = (device const char2 *)(br[ib].qs + iq);
                const float4 wa = float4(float2(q[0]), float2(q[1]));
                const float4 wb = float4(float2(q[2]), float2(q[3]));
                device const float *sm = shared_mid + (ulong)tok0 * args.in_dim + yo;
                device const float4 *y4 = (device const float4 *)sm;
                acc0.x += d * (dot(y4[0], wa) + dot(y4[1], wb));
                if (cnt > 1u) {
                    y4 = (device const float4 *)(sm + args.in_dim);
                    acc0.y += d * (dot(y4[0], wa) + dot(y4[1], wb));
                    if (cnt > 2u) {
                        y4 = (device const float4 *)(sm + 2u * args.in_dim);
                        acc0.z += d * (dot(y4[0], wa) + dot(y4[1], wb));
                        if (cnt > 3u) {
                            y4 = (device const float4 *)(sm + 3u * args.in_dim);
                            acc0.w += d * (dot(y4[0], wa) + dot(y4[1], wb));
                            if (cnt > 4u) {
                                y4 = (device const float4 *)(sm + 4u * args.in_dim);
                                acc1.x += d * (dot(y4[0], wa) + dot(y4[1], wb));
                                if (cnt > 5u) {
                                    y4 = (device const float4 *)(sm + 5u * args.in_dim);
                                    acc1.y += d * (dot(y4[0], wa) + dot(y4[1], wb));
                                    if (cnt > 6u) {
                                        y4 = (device const float4 *)(sm + 6u * args.in_dim);
                                        acc1.z += d * (dot(y4[0], wa) + dot(y4[1], wb));
                                        if (cnt > 7u) {
                                            y4 = (device const float4 *)(sm + 7u * args.in_dim);
                                            acc1.w += d * (dot(y4[0], wa) + dot(y4[1], wb));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            const float v0 = simd_sum(acc0.x);
            if (tiisg == 0u) shared_out[(ulong)tok0 * args.out_dim + rr] = core_round_bf16(v0);
            if (cnt > 1u) {
                const float v1 = simd_sum(acc0.y);
                if (tiisg == 0u) shared_out[(ulong)(tok0 + 1u) * args.out_dim + rr] = core_round_bf16(v1);
                if (cnt > 2u) {
                    const float v2 = simd_sum(acc0.z);
                    if (tiisg == 0u) shared_out[(ulong)(tok0 + 2u) * args.out_dim + rr] = core_round_bf16(v2);
                    if (cnt > 3u) {
                        const float v3 = simd_sum(acc0.w);
                        if (tiisg == 0u) shared_out[(ulong)(tok0 + 3u) * args.out_dim + rr] = core_round_bf16(v3);
                        if (cnt > 4u) {
                            const float v4 = simd_sum(acc1.x);
                            if (tiisg == 0u) shared_out[(ulong)(tok0 + 4u) * args.out_dim + rr] = core_round_bf16(v4);
                            if (cnt > 5u) {
                                const float v5 = simd_sum(acc1.y);
                                if (tiisg == 0u) shared_out[(ulong)(tok0 + 5u) * args.out_dim + rr] = core_round_bf16(v5);
                                if (cnt > 6u) {
                                    const float v6 = simd_sum(acc1.z);
                                    if (tiisg == 0u) shared_out[(ulong)(tok0 + 6u) * args.out_dim + rr] = core_round_bf16(v6);
                                    if (cnt > 7u) {
                                        const float v7 = simd_sum(acc1.w);
                                        if (tiisg == 0u) shared_out[(ulong)(tok0 + 7u) * args.out_dim + rr] = core_round_bf16(v7);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/* layer: own: V4.1's routed MoE slot reduction with optional shared add and HC expand */
kernel void kernel_dsv41_moe_reduce_expand_rows(
        constant ds4_metal_args_dsv41_moe &args,
        device const float *part,
        device const int *selected,
        device float *out_routed,
        device const float *shared,
        device const float *after_attn,
        device const float *split,
        device float *residual,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint d = tgpig.x * 256u + (uint)tiitg;
    const uint tok = tgpig.y;
    if (d >= args.out_dim || tok >= args.n_tokens) return;
    const int own_lo = (int)args.own_first;
    const int own_hi = own_lo + (int)args.own_count;
    float sum = 0.0f;
    for (uint s = 0u; s < args.n_slots; s++) {
        const uint p = tok * args.n_slots + s;
        const int e = selected[p];
        if (e >= own_lo && e < own_hi) sum += part[(ulong)p * args.out_dim + d];
    }
    if (!args.expand_hc) {
        out_routed[(ulong)tok * args.out_dim + d] = sum;
        return;
    }
    const float block_v = core_round_bf16(sum + shared[(ulong)tok * args.out_dim + d]);
    const ulong hc_base = (ulong)tok * 4u * args.out_dim + d;
    const float r0 = after_attn[hc_base + 0u * args.out_dim];
    const float r1 = after_attn[hc_base + 1u * args.out_dim];
    const float r2 = after_attn[hc_base + 2u * args.out_dim];
    const float r3 = after_attn[hc_base + 3u * args.out_dim];
    device const float *sp = split + (ulong)tok * 24u;
    device const float *post = sp + 4u;
    device const float *comb = sp + 8u;
    for (uint h = 0u; h < 4u; h++) {
        float acc = block_v * post[h];
        acc += comb[h + 0u] * r0;
        acc += comb[h + 4u] * r1;
        acc += comb[h + 8u] * r2;
        acc += comb[h + 12u] * r3;
        residual[hc_base + (ulong)h * args.out_dim] = core_round_bf16(acc);
    }
}

#ifdef DS4_METAL_HAS_TENSOR
struct ds4_metal_args_dsv41_attn_nax_row {
    uint n_raw;
    uint raw_start;
    uint n_comp;
    uint comp_rows;
    uint batch_row;
    uint pos;
    uint n_tiles;
    uint n_raw_tiles;
    uint new_kv_count;
};

struct ds4_metal_args_dsv41_attn_nax {
    uint rows;
    uint n_head;
    uint raw_cap;
    uint comp_format;
    uint max_tiles;
    uint do_back;
    uint inverse;
    uint pad0;
    ulong comp_row_stride;
    float scale;
    float frequencies[32];
};

constant half k_dsv41_nax_fp4_lut[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

static inline device const uchar *dsv41_nax_row_ptr(
        device const float *raw_kv,
        device const char *comp_kv,
        device const float *new_kv,
        ulong comp_row_stride,
        bool is_raw,
        int slot) {
    if (slot == -1) return nullptr;
    if (is_raw) {
        if (slot < -1) return (device const uchar *)(new_kv + (ulong)(uint)(-2 - slot) * 512u);
        return (device const uchar *)(raw_kv + (ulong)(uint)slot * 512u);
    }
    return (device const uchar *)(comp_kv + (ulong)(uint)slot * comp_row_stride);
}

static inline half4 dsv41_nax_load_fp4_packed_h4(device const uchar *row, uint blk_idx, uint sub4) {
    if (!row) return half4(0.0h);
    device const uchar *block = row + blk_idx * 9u;
    const uint c0 = block[1u + sub4 * 2u];
    const uint c1 = block[2u + sub4 * 2u];
    const half sc = core_e4m3fn_half_bits(block[0]);
    return half4(k_dsv41_nax_fp4_lut[c0 & 0xfu], k_dsv41_nax_fp4_lut[c0 >> 4u],
                 k_dsv41_nax_fp4_lut[c1 & 0xfu], k_dsv41_nax_fp4_lut[c1 >> 4u]) * sc;
}

static inline half4 dsv41_nax_load_ptr_h4(device const uchar *row, uint comp_format, bool is_raw, uint col4) {
    if (!row) return half4(0.0h);
    if (is_raw || comp_format == 0u) return half4(((device const float4 *)row)[col4]);
    if (comp_format == 1u) return ((device const half4 *)row)[col4];
    if (comp_format == 2u) return dsv41_nax_load_fp4_packed_h4(row, col4 >> 2u, col4 & 3u);
    return core_fp4_e4m3_split_load_h4(row, col4);
}

/* layer: faster than core: V4.1's 64-head MLA shares one 512-wide KV cache across all heads on Metal 4 tensor units */
template <uint KT>
kernel void kernel_dsv41_attention_nax_dec_impl(
        constant ds4_metal_args_dsv41_attn_nax &args,
        constant ds4_metal_args_dsv41_attn_nax_row *row_args,
        device const float *q,
        constant ulong *raw_kvs,
        constant ulong *comp_kvs,
        constant ulong *comp_ids_ptrs,
        device const float *new_kv,
        device float *part,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    constexpr uint G = 16u, KS = 32u, NQ = 8u, DS = 64u, DV = 64u;
    const uint tile = tg.x, group0 = tg.y * G, row = tg.z;
    if (row >= args.rows) return;
    constant ds4_metal_args_dsv41_attn_nax_row &ra = row_args[row];
    if (tile >= ra.n_tiles) return;

    threadgroup float Sp[NQ * G * KS];
    threadgroup half Ph[G * KS];
    threadgroup int kpos[KS];
    threadgroup float row_m[G];
    threadgroup float row_l[G];
    threadgroup float row_keep[G];
    threadgroup uint open_flag;

    const bool is_raw = tile < ra.n_raw_tiles;
    const uint base_k = is_raw ? tile * KT : (tile - ra.n_raw_tiles) * KT;
    const uint limit_k = is_raw ? ra.n_raw : ra.n_comp;
    device const float *raw_kv = core_row_floats(raw_kvs, row);
    device const char *comp_kv = core_row_bytes(comp_kvs, row);
    device const int *comp_ids = (device const int *)core_row_bytes(comp_ids_ptrs, row);

    const short2 fc = ds4_core_frag_coord(lane);
    const uint r0 = (uint)fc.y, r1 = r0 + 8u, fn = (uint)fc.x;
    const uint local_a = group0 + r0, local_b = group0 + r1;
    const bool live_a = local_a < args.n_head, live_b = local_b < args.n_head;
    device const float *qa_ptr = q + ((ulong)ra.batch_row * args.n_head + (live_a ? local_a : 0u)) * 512u;
    device const float *qb_ptr = q + ((ulong)ra.batch_row * args.n_head + (live_b ? local_b : 0u)) * 512u;

    vec<half, 8> q_frag[4];
    FOR_UNROLL (short s = 0; s < 4; s++) {
        const uint d = (uint)sg * DS + 16u * (uint)s + fn;
        const half4 ha = live_a ? half4(*(device const float4 *)(qa_ptr + d)) : half4(0.0h);
        const half4 hb = live_b ? half4(*(device const float4 *)(qb_ptr + d)) : half4(0.0h);
        FOR_UNROLL (short j = 0; j < 4; j++) {
            q_frag[s][j] = ha[j];
            q_frag[s][4 + j] = hb[j];
        }
    }

    vec<float, 8> O[2][2];
    FOR_UNROLL (short c = 0; c < 2; c++) FOR_UNROLL (short b = 0; b < 2; b++) O[c][b] = 0.0f;
    if (sg == 0u && lane < G) {
        row_m[lane] = -FLT_MAX;
        row_l[lane] = 0.0f;
    }

    const uint old_raw_limit = ra.n_raw - ra.new_kv_count;
    const bool fast_fp4 = !is_raw && args.comp_format == 2u;
    const uint sub4 = fn >> 2u;
    for (uint sub = 0u; sub < (KT / KS); sub++) {
        const uint sub_k0 = base_k + sub * KS;
        if (sub_k0 >= limit_k) break;
        if (sg == 0u) {
            const uint k = sub_k0 + (uint)lane;
            int slot = -1;
            if (is_raw) {
                if (k < ra.n_raw) {
                    slot = k >= old_raw_limit ? -(int)(2u + (k - old_raw_limit))
                                              : (int)((ra.raw_start + k) % args.raw_cap);
                }
            } else if (k < ra.n_comp) {
                const int id = comp_ids[k];
                slot = (id >= 0 && (uint)id < ra.comp_rows) ? id : -1;
            }
            kpos[lane] = slot;
            const bool any = simd_any(slot != -1);
            if (lane == 0u) open_flag = any ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (open_flag == 0u) {
            if (sub + 1u < (KT / KS)) threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        device const uchar *pa = dsv41_nax_row_ptr(raw_kv, comp_kv, new_kv, args.comp_row_stride, is_raw, kpos[r0]);
        device const uchar *pb = dsv41_nax_row_ptr(raw_kv, comp_kv, new_kv, args.comp_row_stride, is_raw, kpos[r1]);
        device const uchar *pc = dsv41_nax_row_ptr(raw_kv, comp_kv, new_kv, args.comp_row_stride, is_raw, kpos[16u + r0]);
        device const uchar *pd = dsv41_nax_row_ptr(raw_kv, comp_kv, new_kv, args.comp_row_stride, is_raw, kpos[16u + r1]);
        vec<half, 8> kb0[4], kb1[4];
        vec<float, 8> S0 = 0.0f, S1 = 0.0f;
        if (fast_fp4) {
            FOR_UNROLL (short s = 0; s < 4; s++) {
                const uint blk = (uint)sg * 4u + (uint)s;
                const half4 xa = dsv41_nax_load_fp4_packed_h4(pa, blk, sub4);
                const half4 xb = dsv41_nax_load_fp4_packed_h4(pb, blk, sub4);
                const half4 xc = dsv41_nax_load_fp4_packed_h4(pc, blk, sub4);
                const half4 xd = dsv41_nax_load_fp4_packed_h4(pd, blk, sub4);
                vec<half, 8> b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    b0[j] = xa[j]; b0[4 + j] = xb[j];
                    b1[j] = xc[j]; b1[4 + j] = xd[j];
                }
                kb0[s] = b0;
                kb1[s] = b1;
                ds4_core_frag_mma_t<true>(S0, S1, q_frag[s], b0, b1);
            }
        } else {
            FOR_UNROLL (short s = 0; s < 4; s++) {
                const uint col4 = ((uint)sg * DS + 16u * (uint)s + fn) >> 2u;
                const half4 xa = dsv41_nax_load_ptr_h4(pa, args.comp_format, is_raw, col4);
                const half4 xb = dsv41_nax_load_ptr_h4(pb, args.comp_format, is_raw, col4);
                const half4 xc = dsv41_nax_load_ptr_h4(pc, args.comp_format, is_raw, col4);
                const half4 xd = dsv41_nax_load_ptr_h4(pd, args.comp_format, is_raw, col4);
                vec<half, 8> b0, b1;
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    b0[j] = xa[j]; b0[4 + j] = xb[j];
                    b1[j] = xc[j]; b1[4 + j] = xd[j];
                }
                kb0[s] = b0;
                kb1[s] = b1;
                ds4_core_frag_mma_t<true>(S0, S1, q_frag[s], b0, b1);
            }
        }
        threadgroup float *sp = Sp + (uint)sg * (G * KS);
        FOR_UNROLL (short j = 0; j < 4; j++) {
            sp[r0 * KS + fn + (uint)j] = S0[j];
            sp[r1 * KS + fn + (uint)j] = S0[4 + j];
            sp[r0 * KS + 16u + fn + (uint)j] = S1[j];
            sp[r1 * KS + 16u + fn + (uint)j] = S1[4 + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < G * 8u) {
            const uint head = (uint)tid >> 3u;
            const uint k0 = ((uint)tid & 7u) * 4u;
            float sv[4], mx = -FLT_MAX;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const uint at = head * KS + k0 + (uint)j;
                const float v = (((Sp[0u * (G * KS) + at] + Sp[1u * (G * KS) + at]) +
                                  (Sp[2u * (G * KS) + at] + Sp[3u * (G * KS) + at])) +
                                 ((Sp[4u * (G * KS) + at] + Sp[5u * (G * KS) + at]) +
                                  (Sp[6u * (G * KS) + at] + Sp[7u * (G * KS) + at]))) * args.scale;
                sv[j] = kpos[k0 + (uint)j] != -1 ? v : -FLT_MAX;
                mx = max(mx, sv[j]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            const float old_m = row_m[head];
            const float new_m = max(old_m, mx);
            const float keep = (old_m > -1.0e38f && new_m > -1.0e38f) ? precise::exp(old_m - new_m) : 0.0f;
            float sum = 0.0f;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const float pr = (new_m > -1.0e38f && sv[j] > -1.0e38f) ? precise::exp(sv[j] - new_m) : 0.0f;
                const half h = (half)pr;
                Ph[head * KS + k0 + (uint)j] = h;
                sum += (float)h;
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            sum += simd_shuffle_xor(sum, 4);
            if (((uint)tid & 7u) == 0u) {
                row_m[head] = new_m;
                row_keep[head] = keep;
                row_l[head] = fma(row_l[head], keep, sum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sub > 0u) {
            const float k0 = row_keep[r0], k1 = row_keep[r1];
            FOR_UNROLL (short c = 0; c < 2; c++) FOR_UNROLL (short b = 0; b < 2; b++) {
                FOR_UNROLL (short j = 0; j < 4; j++) {
                    O[c][b][j] *= k0;
                    O[c][b][4 + j] *= k1;
                }
            }
        }
        FOR_UNROLL (short h = 0; h < 2; h++) {
            const uint kk = 16u * (uint)h;
            const half4 pha = *(threadgroup const half4 *)(Ph + r0 * KS + kk + fn);
            const half4 phb = *(threadgroup const half4 *)(Ph + r1 * KS + kk + fn);
            vec<half, 8> ahi;
            FOR_UNROLL (short j = 0; j < 4; j++) { ahi[j] = pha[j]; ahi[4 + j] = phb[j]; }
            FOR_UNROLL (short c = 0; c < 2; c++) {
                const vec<half, 8> b0 = h == 0 ? kb0[2 * c] : kb1[2 * c];
                const vec<half, 8> b1 = h == 0 ? kb0[2 * c + 1] : kb1[2 * c + 1];
                ds4_core_frag_mma_t<false>(O[c][0], O[c][1], ahi, b0, b1);
            }
        }
        if (sub + 1u < (KT / KS)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float m0 = row_m[r0], m1 = row_m[r1];
    const float l0 = row_l[r0], l1 = row_l[r1];
    const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    device float *pp_a = part + (((ulong)row * args.n_head + (live_a ? local_a : 0u)) * args.max_tiles + tile) * 260u;
    device float *pp_b = part + (((ulong)row * args.n_head + (live_b ? local_b : 0u)) * args.max_tiles + tile) * 260u;
    if (sg == 0u && fn == 0u) {
        if (live_a) { pp_a[0] = m0; pp_a[1] = l0; }
        if (live_b) { pp_b[0] = m1; pp_b[1] = l1; }
    }
    device half *pa_h = (device half *)(pp_a + 4u);
    device half *pb_h = (device half *)(pp_b + 4u);
    FOR_UNROLL (short c = 0; c < 2; c++) FOR_UNROLL (short b = 0; b < 2; b++) {
        const uint d = (uint)sg * DV + 32u * (uint)c + 16u * (uint)b + fn;
        if (live_a) *(device half4 *)(pa_h + d) = half4(float4(O[c][b][0], O[c][b][1], O[c][b][2], O[c][b][3]) * inv_l0);
        if (live_b) *(device half4 *)(pb_h + d) = half4(float4(O[c][b][4], O[c][b][5], O[c][b][6], O[c][b][7]) * inv_l1);
    }
}

template [[host_name("kernel_dsv41_attention_nax_dec")]]
kernel void kernel_dsv41_attention_nax_dec_impl<128u>(
        constant ds4_metal_args_dsv41_attn_nax &, constant ds4_metal_args_dsv41_attn_nax_row *,
        device const float *, constant ulong *, constant ulong *, constant ulong *,
        device const float *, device float *, uint3, ushort, ushort, ushort);
template [[host_name("kernel_dsv41_attention_nax_dec_kt64")]]
kernel void kernel_dsv41_attention_nax_dec_impl<64u>(
        constant ds4_metal_args_dsv41_attn_nax &, constant ds4_metal_args_dsv41_attn_nax_row *,
        device const float *, constant ulong *, constant ulong *, constant ulong *,
        device const float *, device float *, uint3, ushort, ushort, ushort);
template [[host_name("kernel_dsv41_attention_nax_dec_kt32")]]
kernel void kernel_dsv41_attention_nax_dec_impl<32u>(
        constant ds4_metal_args_dsv41_attn_nax &, constant ds4_metal_args_dsv41_attn_nax_row *,
        device const float *, constant ulong *, constant ulong *, constant ulong *,
        device const float *, device float *, uint3, ushort, ushort, ushort);

/* layer: faster than core: V4.1's NAX MLA merge fuses sinks, BF16 rounding and inverse RoPE in one 512-dim pass */
kernel void kernel_dsv41_attention_nax_merge(
        constant ds4_metal_args_dsv41_attn_nax &args,
        constant ds4_metal_args_dsv41_attn_nax_row *row_args,
        device const float *sinks,
        device const float *part,
        device float *heads,
        uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    const uint head = tg.x, row = tg.z;
    if (head >= args.n_head || row >= args.rows) return;
    constant ds4_metal_args_dsv41_attn_nax_row &ra = row_args[row];
    const uint n_tiles = ra.n_tiles;
    threadgroup float w[64];
    threadgroup float fc_sh;

    device const float *pp = part + ((ulong)row * args.n_head + head) * args.max_tiles * 260u;
    if (sg == 0u) {
        float mx = -FLT_MAX;
        for (uint t = (uint)lane; t < n_tiles; t += 32u) mx = max(mx, pp[(ulong)t * 260u]);
        mx = simd_max(mx);
        float s = 0.0f;
        for (uint t = (uint)lane; t < n_tiles; t += 32u) {
            const float mt = pp[(ulong)t * 260u];
            const float lt = pp[(ulong)t * 260u + 1u];
            const float wt = (mx > -1.0e38f && mt > -1.0e38f) ? precise::exp(mt - mx) : 0.0f;
            w[t] = wt * lt;
            s = fma(wt, lt, s);
        }
        s = simd_sum(s);
        if (lane == 0u) {
            const float sink = sinks[head];
            const float mf = max(mx, sink);
            const float keep = mx > -1.0e38f ? precise::exp(mx - mf) : 0.0f;
            const float denom = fma(s, keep, precise::exp(sink - mf));
            fc_sh = denom == 0.0f ? 0.0f : precise::divide(keep, denom);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d = (uint)tid * 4u;
    float4 a = float4(0.0f);
    for (uint t = 0u; t < n_tiles; t++) {
        device const half *ph = (device const half *)(pp + (ulong)t * 260u + 4u);
        a = fma(float4(w[t]), float4(*(device const half4 *)(ph + d)), a);
    }
    a *= fc_sh;
    if (args.do_back) {
        a = float4(core_round_bf16(a.x), core_round_bf16(a.y), core_round_bf16(a.z), core_round_bf16(a.w));
        if (d >= 448u) {
            const uint p0 = (d - 448u) >> 1u;
            const float th0 = float(ra.pos) * args.frequencies[p0];
            const float c0 = precise::cos(th0);
            const float s0 = args.inverse ? -precise::sin(th0) : precise::sin(th0);
            const float r0x = core_round_bf16(a.x * c0 - a.y * s0);
            const float r0y = core_round_bf16(a.x * s0 + a.y * c0);
            const float th1 = float(ra.pos) * args.frequencies[p0 + 1u];
            const float c1 = precise::cos(th1);
            const float s1 = args.inverse ? -precise::sin(th1) : precise::sin(th1);
            const float r1x = core_round_bf16(a.z * c1 - a.w * s1);
            const float r1y = core_round_bf16(a.z * s1 + a.w * c1);
            a = float4(r0x, r0y, r1x, r1y);
        }
    }
    *(device float4 *)(heads + ((ulong)ra.batch_row * args.n_head + head) * 512u + d) = a;
}
#endif

struct ds4_metal_args_dsv41_hc_collapse {
    uint  n_embd;
    uint  n4c;
    float norm_eps;
    uint  pad0;
};

/* layer: faster than core: V4.1's folded HC seam collapse and RMSNorm keeps collapsed float4s in registers with 5 buffers */
kernel void kernel_dsv41_hc_prev_pre_collapse_rbf16(
        constant ds4_metal_args_dsv41_hc_collapse &args,
        device const float4 *x,
        device const float4 *pre_prev,
        device float4 *collapse_dst,
        device const float4 *norm_weight,
        device float4 *norm_dst,
        uint tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sum_shmem[32];
    const float4 pre = pre_prev[0];
    const uint n4c = args.n4c;
    device const float4 *x0 = x;
    device const float4 *x1 = x + n4c;
    device const float4 *x2 = x + 2u * n4c;
    device const float4 *x3 = x + 3u * n4c;

    float4 c_reg[2][2];
    float vsum[2] = { 0.0f, 0.0f };
    FOR_UNROLL (short v = 0; v < 2; ++v) {
        FOR_UNROLL (short it = 0; it < 2; ++it) {
            const uint e = tid + 512u * (uint)v + 1024u * (uint)it;
            float4 c = float4(0.0f);
            if (e < n4c) {
                float4 acc = 0.0f;
                acc += x0[e] * pre.x;
                acc += x1[e] * pre.y;
                acc += x2[e] * pre.z;
                acc += x3[e] * pre.w;
                c = float4(ds4_round_bf16(acc.x), ds4_round_bf16(acc.y),
                           ds4_round_bf16(acc.z), ds4_round_bf16(acc.w));
                collapse_dst[e] = c;
                vsum[v] += dot(c, c);
            }
            c_reg[v][it] = c;
        }
    }
    sum_shmem[sgitg] = simd_sum(vsum[0]);
    sum_shmem[sgitg + 16u] = simd_sum(vsum[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sumf = simd_sum(sum_shmem[tiisg]);
    const float scale = 1.0f / sqrt(sumf / (float)args.n_embd + args.norm_eps);
    FOR_UNROLL (short v = 0; v < 2; ++v) {
        FOR_UNROLL (short it = 0; it < 2; ++it) {
            const uint e = tid + 512u * (uint)v + 1024u * (uint)it;
            if (e < n4c) {
                norm_dst[e] = ds4_store_value<true>((c_reg[v][it] * scale) * norm_weight[e]);
            }
        }
    }
}

struct ds4_metal_args_dsv41_router_select {
    uint  n_expert;
    uint  has_bias;
    float scale;
    uint  n_used;
};

static __attribute__((noinline)) float4 dsv41_router_softplus4(float4 x) {
    const float4 ex = exp(x);
    const float4 em = min(ex, (float4)0.03125f);
    const float4 poly = em * (1.0f - em * (0.5f - em * (1.0f / 3.0f - 0.25f * em)));
    return select(select(log(1.0f + ex), poly, ex < (float4)0.03125f), x, x > 20.0f);
}

static __attribute__((noinline)) float dsv41_router_softplus1(float x) {
    const float ex = exp(x);
    const float em = min(ex, 0.03125f);
    const float poly = em * (1.0f - em * (0.5f - em * (1.0f / 3.0f - 0.25f * em)));
    return select(select(log(1.0f + ex), poly, ex < 0.03125f), x, x > 20.0f);
}

static __attribute__((noinline)) float dsv41_router_div(float p, float denom) {
    return p / denom;
}

static inline bool dsv41_router_sort_swaps(int lo_ix, float lo, int hi_ix, float hi, bool desc, int width) {
    return desc ? (lo_ix >= width || (hi_ix < width && lo < hi))
                : (hi_ix >= width || (lo_ix < width && lo > hi));
}

/* layer: faster than core: V4.1 W10 1-warp zero-barrier register top-6 router select with exact bitonic tie fallback */
kernel void kernel_dsv41_router_select_top6_rows(
        constant ds4_metal_args_dsv41_router_select &args,
        device const float *logits,
        device float *probs,
        device const float *bias,
        device int32_t *selected,
        device float *weights,
        uint row [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint NW = 512u;
    constexpr uint E = 16u;
    const uint width = args.n_expert;
    logits += (ulong)row * width;
    probs += (ulong)row * width;
    selected += (ulong)row * 6u;
    weights += (ulong)row * 6u;

    float p_reg[E];
    float sc_reg[E];
    int ix_reg[E];
    bool live[E];

    if ((width & 3u) == 0u) {
        const uint n4 = width >> 2u;
        device const float4 *l4 = (device const float4 *)logits;
        device float4 *p4 = (device float4 *)probs;
        device const float4 *b4 = (device const float4 *)bias;
        FOR_UNROLL (uint g = 0u; g < 4u; ++g) {
            const uint c4 = (uint)lane + 32u * g;
            float4 pv = 0.0f, sv = 0.0f;
            if (c4 < n4) {
                const float4 sp = dsv41_router_softplus4(l4[c4]);
                pv = sqrt(sp);
                p4[c4] = pv;
                sv = args.has_bias ? (pv + b4[c4]) : pv;
            }
            FOR_UNROLL (uint j = 0u; j < 4u; ++j) {
                const uint k = g * 4u + j;
                const uint col = c4 * 4u + j;
                p_reg[k] = pv[j];
                sc_reg[k] = sv[j];
                ix_reg[k] = (int)col;
                live[k] = col < width;
            }
        }
    } else {
        FOR_UNROLL (uint k = 0u; k < E; ++k) {
            const uint col = (uint)lane + 32u * k;
            float pv = 0.0f, sv = 0.0f;
            if (col < width) {
                const float sp = dsv41_router_softplus1(logits[col]);
                pv = sqrt(sp);
                probs[col] = pv;
                sv = args.has_bias ? (pv + bias[col]) : pv;
            }
            p_reg[k] = pv;
            sc_reg[k] = sv;
            ix_reg[k] = (int)col;
            live[k] = col < width;
        }
    }

    int32_t sel_ix = 0;
    float sel_p = 0.0f;
    float sixth_sc = -INFINITY;
    bool any_tie = false;

    FOR_UNROLL (uint pass = 0u; pass < 6u; ++pass) {
        float my_max = -INFINITY;
        FOR_UNROLL (uint k = 0u; k < E; ++k) {
            if (live[k]) my_max = max(my_max, sc_reg[k]);
        }
        const float g_max = simd_max(my_max);
        uint eq = 0u;
        int win_i = 0;
        uint win_p_bits = 0u;
        int win_k = -1;
        FOR_UNROLL (uint k = 0u; k < E; ++k) {
            if (live[k] && sc_reg[k] == g_max) {
                eq++;
                win_i = ix_reg[k];
                win_p_bits = as_type<uint>(p_reg[k]);
                win_k = (int)k;
            }
        }
        const uint total_eq = simd_sum(eq);
        if (total_eq != 1u) {
            any_tie = true;
        } else {
            const int chosen_ix = simd_sum(eq ? win_i : 0);
            const float chosen_p = as_type<float>(simd_sum(eq ? win_p_bits : 0u));
            if (lane == pass) {
                sel_ix = chosen_ix;
                sel_p = chosen_p;
            }
            if (win_k >= 0) live[win_k] = false;
            sixth_sc = g_max;
        }
    }

    if (!any_tie) {
        float rem_max = -INFINITY;
        FOR_UNROLL (uint k = 0u; k < E; ++k) {
            if (live[k]) rem_max = max(rem_max, sc_reg[k]);
        }
        if (simd_max(rem_max) == sixth_sc) any_tie = true;
    }

    if (any_tie) {
        threadgroup float sh_sc[NW];
        threadgroup ushort sh_ix[NW];
        threadgroup float sh_p[NW];
        FOR_UNROLL (uint k = 0u; k < E; ++k) {
            const uint col = (uint)ix_reg[k];
            if (col < NW) {
                sh_sc[col] = col < width ? sc_reg[k] : 0.0f;
                sh_ix[col] = (ushort)col;
                sh_p[col] = col < width ? p_reg[k] : 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 2; k <= (int)NW; k *= 2) {
            for (int j = k / 2; j > 0; j /= 2) {
                for (int col = (int)lane; col < (int)NW; col += 32) {
                    const int ixj = col ^ j;
                    if (ixj > col) {
                        const int a = (int)sh_ix[col];
                        const int b = (int)sh_ix[ixj];
                        const bool desc = (col & k) == 0;
                        if (dsv41_router_sort_swaps(a, sh_sc[a], b, sh_sc[b], desc, (int)width)) {
                            sh_ix[col] = (ushort)b;
                            sh_ix[ixj] = (ushort)a;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (lane < 6u) {
            sel_ix = (int32_t)sh_ix[lane];
            sel_p = sh_p[sel_ix];
        }
    }

    const float p = lane < 6u ? sel_p : 0.0f;
    const float sumf = simd_sum(p);
    const float denom = clamp(sumf, 6.103515625e-5f, INFINITY);
    if (lane < 6u) {
        selected[lane] = sel_ix;
        weights[lane] = dsv41_router_div(p, denom) * args.scale;
    }
}
