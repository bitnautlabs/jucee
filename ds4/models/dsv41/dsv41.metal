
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

static __attribute__((noinline)) void ds41_rope_qkv_fp8_store_row(constant ds4_metal_args_dsv41_rope &args,
                                                                  device float *q, device float *kv,
                                                                  device float *window_row, uint head, uint lane) {
    const float theta = float(args.start) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const bool is_kv = head == args.heads;
    device float *x = is_kv ? kv : q;
    const ulong i = (is_kv ? 0ul : (ulong)head) * args.width + args.width - 64u + 2u * lane;
    const float re = x[i], im = x[i + 1u];
    x[i] = core_round_bf16(re * c - im * s);
    x[i + 1u] = core_round_bf16(re * s + im * c);
    if (!is_kv) return;
    threadgroup_barrier(mem_flags::mem_device);
    for (uint b = 0; b < args.width / 32u; b++) {
        const uint index = b * 32u + lane;
        const float value = core_round_bf16(kv[index]);
        const float amax = simd_max(abs(value));
        const float scale = core_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        const float result = core_round_bf16(copysign(core_e4m3fn_dequant(abs(value) / scale), value) * scale);
        kv[index] = result;
        window_row[index] = result;
    }
}

/* layer: own: V4.1's rotary (its frequency table) and its KV cache's FP8 store */
kernel void kernel_dsv41_rope_qkv_fp8_store(
        constant ds4_metal_args_dsv41_rope &args,
        device float *q,
        device float *kv,
        device float *window_row,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    ds41_rope_qkv_fp8_store_row(args, q, kv, window_row, group.x, lane);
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
    ds41_rope_qkv_fp8_store_row(args, q + (ulong)row * args.heads * args.width, kv + (ulong)row * args.width,
                                core_row_floats(windows, row), group.x, lane);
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
    q += (ulong)row * args.heads * args.width;
    kv += (ulong)row * args.width;
    window_row += (ulong)row * args.width;
    const float theta = float(args.start + row * args.stride) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const bool is_kv = group.x == args.heads;
    device float *x = is_kv ? kv : q;
    const ulong i = (is_kv ? 0ul : (ulong)group.x) * args.width + args.width - 64u + 2u * lane;
    const float re = x[i], im = x[i + 1u];
    x[i] = core_round_bf16(re * c - im * s);
    x[i + 1u] = core_round_bf16(re * s + im * c);
    if (!is_kv) return;
    threadgroup_barrier(mem_flags::mem_device);
    for (uint b = 0; b < args.width / 32u; b++) {
        const uint index = b * 32u + lane;
        const float value = core_round_bf16(kv[index]);
        const float amax = simd_max(abs(value));
        const float scale = core_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        const float result = core_round_bf16(copysign(core_e4m3fn_dequant(abs(value) / scale), value) * scale);
        kv[index] = result;
        window_row[index] = result;
    }
}

static __attribute__((noinline)) void ds41_round_head(device float *h, uint width, uint tid, uint threads) {
    for (uint d = tid; d < width; d += threads) h[d] = core_round_bf16(h[d]);
}

static __attribute__((noinline)) void ds41_unrope_pair(constant ds4_metal_args_dsv41_rope &args,
                                                       device float *h, uint lane) {
    const float theta = float(args.start) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const ulong i = args.width - 64u + 2u * lane;
    const float re = h[i], im = h[i + 1u];
    h[i] = core_round_bf16(re * c - im * s);
    h[i + 1u] = core_round_bf16(re * s + im * c);
}

/* layer: own: V4.1's rotary (its frequency table) */
kernel void kernel_dsv41_heads_round_unrope(
        constant ds4_metal_args_dsv41_rope &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    device float *h = x + (ulong)group.x * args.width;
    ds41_round_head(h, args.width, lane, 32u);
    threadgroup_barrier(mem_flags::mem_device);
    ds41_unrope_pair(args, h, lane);
}

/* layer: own: V4.1's rotary (its frequency table) */
kernel void kernel_dsv41_heads_round_unrope_rows(
        constant ds4_metal_args_dsv41_rope *ropes,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    constant ds4_metal_args_dsv41_rope &args = ropes[group.y];
    device float *h = x + ((ulong)group.y * args.heads + group.x) * args.width;
    ds41_round_head(h, args.width, lane, 32u);
    threadgroup_barrier(mem_flags::mem_device);
    ds41_unrope_pair(args, h, lane);
}

static __attribute__((noinline)) void ds41_reduce_round_unrope(int32_t nrows, device const char *htmp,
                                                               device float *h, uint rid,
                                                               constant ds4_metal_args_dsv41_rope &rope,
                                                               ushort tiitg, ushort tiisg, ushort sgitg) {
    ds4_flash_attn_vec_reduce_at(nrows, htmp, (device char *)h, rid, tiisg, sgitg,
                                 (short)FC_flash_attn_ext_vec_reduce_NWG,
                                 (short)FC_flash_attn_ext_vec_reduce_DV);
    threadgroup_barrier(mem_flags::mem_device);
    ds41_round_head(h, rope.width, tiitg, 32u * (uint)FC_flash_attn_ext_vec_reduce_NWG);
    threadgroup_barrier(mem_flags::mem_device);
    if (tiitg < 32u) ds41_unrope_pair(rope, h, tiitg);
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
    const uint col = group.x * 128u + tid;
    const ulong row = group.y;
    if (args.format == 0u) {
        if (col >= args.cols) return;
        device ushort *p = (device ushort *)(packed + row * args.words);
        if (args.pack) p[col] = ushort(as_type<uint>(plain[row * args.width + col]) >> 16);
        else plain[row * args.width + col] = as_type<float>(uint(p[col]) << 16);
    } else {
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
