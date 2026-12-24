template <unsigned STRIDE>
inline void ergo_unpack_eight(threadgroup float *dst, device const unsigned char *block,
                              unsigned type, unsigned lane) {
    if (type == 16) {
        unsigned sub = lane / 4, entry = lane % 4;
        device const unsigned short *q = (device const unsigned short *)(block + 2 + 8 * sub);
        unsigned fields = q[2] | ((unsigned)q[3] << 16);
        uint64_t grid = ds4_metal_iq2xxs_grid[block[2 + 8 * sub + entry]];
        unsigned signs = ds4_metal_ksigns_iq2xs[(fields >> (7 * entry)) & 127];
        float scale = float(as_type<half>(*(device const unsigned short *)block)) * ((fields >> 28) + 0.5f) * 0.25f;
        for (unsigned j = 0; j < 8; j++) {
            float v = scale * ((grid >> (8 * j)) & 255);
            dst[j * STRIDE] = signs & (1u << j) ? -v : v;
        }
    } else if (type == 39) {
        float d = ds4_metal_e8m0_to_f32(block[0]);
        unsigned base = (lane & 1u) * 8u;
        bool hi = (lane & 2u) != 0u;
        for (unsigned j = 0; j < 8; j++) {
            uchar q = block[1 + base + j];
            dst[j * STRIDE] = d * ds4_metal_mxfp4_values[hi ? (q >> 4) : (q & 0xfu)];
        }
    } else if (type == 8) {
        float d = float(as_type<half>(*(device const unsigned short *)block));
        for (unsigned j = 0; j < 8; j++)
            dst[j * STRIDE] = d * (float)(char)block[2 + lane * 8 + j];
    } else {
        unsigned g = lane / 2, start = 16 + 32 * (g / 8) + 16 * (g % 2) + 8 * (lane % 2);
        unsigned shift = 2 * ((g / 2) % 4);
        float scale = float(as_type<half>(*(device const unsigned short *)(block + 80))) * (block[g] & 15);
        float bias = float(as_type<half>(*(device const unsigned short *)(block + 82))) * (block[g] >> 4);
        for (unsigned j = 0; j < 8; j++)
            dst[j * STRIDE] = scale * ((block[start + j] >> shift) & 3) - bias;
    }
}

inline void ergo_dot1(device float *out, device const unsigned char *row,
                      device const float *x, unsigned type, unsigned width, unsigned lane) {
    float sum = 0.0f;
    if (type == 30) {
        device const unsigned short *w = (device const unsigned short *)row;
        for (unsigned i = lane; i < width; i += 32)
            sum += as_type<float>((uint)w[i] << 16) * x[i];
    } else if (type == 16) {
        unsigned sub = lane / 4, entry = lane % 4;
        for (unsigned base = 0; base < width; base += 256, row += 66) {
            device const unsigned short *words = (device const unsigned short *)(row + 2 + 8 * sub);
            unsigned fields = words[2] | ((unsigned)words[3] << 16);
            unsigned signs = ds4_metal_ksigns_iq2xs[(fields >> (7 * entry)) & 127];
            uint64_t grid = ds4_metal_iq2xxs_grid[row[2 + 8 * sub + entry]];
            float partial = 0.0f;
            for (unsigned k = 0; k < 8; k++) {
                float v = (float)((grid >> (8 * k)) & 255);
                if (signs & (1u << k))
                    v = -v;
                partial += v * x[base + lane * 8 + k];
            }
            float d =
                float(as_type<half>(*(device const unsigned short *)row)) * (0.5f + (float)(fields >> 28)) * 0.25f;
            sum += partial * d;
        }
    } else if (type == 39) {
        unsigned ix = lane / 8, it = lane % 8;
        unsigned nb = width / 32;
        for (unsigned ib = ix; ib < nb; ib += 4) {
            device const uchar *b = row + (ulong)ib * 17ul;
            device const float *y = x + (ulong)ib * 32ul + (ulong)it * 2ul;
            float d = ds4_metal_e8m0_to_f32(b[0]);
            uint q0 = b[1 + it * 2], q1 = b[2 + it * 2];
            sum += d * (y[0] * ds4_metal_mxfp4_values[q0 & 0xfu] +
                        y[1] * ds4_metal_mxfp4_values[q1 & 0xfu] +
                        y[16] * ds4_metal_mxfp4_values[q0 >> 4] +
                        y[17] * ds4_metal_mxfp4_values[q1 >> 4]);
        }
    } else if (type == 8) {
        for (unsigned base = 0; base < width; base += 32, row += 34) {
            float d = float(as_type<half>(*(device const unsigned short *)row));
            sum += d * (float)(char)row[2 + lane] * x[base + lane];
        }
    } else {
        unsigned group = lane / 2, offset = (lane % 2) * 8;
        unsigned q = 16 + 32 * (group / 8) + 16 * (group % 2) + offset;
        unsigned shift = 2 * ((group / 2) % 4);
        for (unsigned base = 0; base < width; base += 256, row += 84) {
            float scale = float(as_type<half>(*(device const unsigned short *)(row + 80))) * (row[group] & 15);
            float minval = float(as_type<half>(*(device const unsigned short *)(row + 82))) * (row[group] >> 4);
            for (unsigned k = 0; k < 8; k++) {
                float v = scale * ((row[q + k] >> shift) & 3) - minval;
                sum += v * x[base + lane * 8 + k];
            }
        }
    }
    float value = simd_sum(sum);
    if (!lane)
        *out = value;
}

// layer: own: Ergo projections keep activations in F32 (ReLU2 exceeds FP16 max) and support BF16/Q8_0/IQ2_XXS/Q2_K/MXFP4 with slices
kernel void kernel_ergo_project(device float *out [[buffer(0)]],
                                device const unsigned char *weight [[buffer(1)]],
                                device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    unsigned row = group.x * 4 + simd;
    if (row < p[2]) {
        ulong woff = (ulong)row * p[3] + (p[0] == 30 ? (ulong)p[7] * 2ul : 0ul);
        ergo_dot1(out + (ulong)group.y * p[5] + p[6] + row,
                  weight + woff,
                  x + (ulong)group.y * p[1],
                  p[0], p[1], lane);
    }
}

enum ds4_ergo_metal_op {
    ERGO_M_NORM = 0,
    ERGO_M_MIX = 1,
    ERGO_M_RELU2 = 2,
    ERGO_M_GATHER = 3,
    ERGO_M_ROUTE = 4,
    ERGO_M_SUM = 5,
    ERGO_M_PREP = 6,
    ERGO_M_ATTN = 7
};

struct ds4_ergo_metal_args {
    uint op, dim, rows, heads, kv_heads, head_dim, pos, cap, window, used, expert;
    uint kv0, kv_stride;
    float eps, theta;
};

inline float ergo_bf(float x) {
    uint u = as_type<uint>(x);
    return as_type<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

inline ushort ergo_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    return (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float ergo_bf16_to_f32(ushort h) {
    return as_type<float>((uint)h << 16);
}

inline void ergo_row(constant ds4_ergo_metal_args &p, device float *out, device float *aux,
                     device const float *x, device const float *w, device const float *v,
                     device const int *map, unsigned row, unsigned lane) {
    unsigned dim = p.dim;
    size_t off = (size_t)row * dim;
    if (p.op == ERGO_M_NORM || p.op == ERGO_M_MIX || p.op == ERGO_M_ROUTE) {
        uint route_expert = p.expert;
        if (p.op == ERGO_M_ROUTE && p.used) {
            int ex = map[row];
            if (ex < 0 || (p.kv_stride && (ex < (int)p.kv0 || ex >= (int)(p.kv0 + p.kv_stride)))) {
                if (p.used == 1u) {
                    for (unsigned i = lane; i < dim; i += 32)
                        out[off + i] = 0.0f;
                }
                return;
            }
            route_expert = (uint)ex;
        }
        float sum = 0.0f;
        for (unsigned i = lane; i < dim; i += 32) {
            float a = x[off + i];
            if (p.op == ERGO_M_MIX || p.op == ERGO_M_ROUTE || p.used)
                a = ergo_bf(a);
            sum += a * a;
        }
        float inv = rsqrt(simd_sum(sum) / dim + p.eps);
        size_t scale = p.op == ERGO_M_ROUTE ? (size_t)route_expert * dim : 0;
        for (unsigned i = lane; i < dim; i += 32) {
            float a = x[off + i];
            float norm = (p.op == ERGO_M_NORM && !p.used ? a : ergo_bf(a)) * inv * w[scale + i];
            if (p.op == ERGO_M_MIX) {
                float g = v[i], branch = 1.0f / (1.0f + exp(-g));
                out[off + i] = norm * branch + aux[off + i] * sqrt((1.0f + branch) / (1.0f + exp(g)));
            } else if (p.op == ERGO_M_ROUTE) {
                if (p.used) {
                    out[off + i] = ergo_bf(norm) * ergo_bf(v[row] * p.theta);
                } else {
                    unsigned route = (unsigned)map[2 * row + 1];
                    out[(size_t)route * dim + i] = ergo_bf(norm) * v[route];
                }
            } else {
                out[off + i] = ergo_bf(norm);
            }
        }
    } else if (p.op == ERGO_M_RELU2 || p.op == ERGO_M_GATHER || p.op == ERGO_M_SUM) {
        for (unsigned i = lane; i < dim; i += 32) {
            if (p.op == ERGO_M_RELU2) {
                float a = fmax(ergo_bf(x[off + i]), 0.0f);
                out[off + i] = ergo_bf(a * a);
            } else if (p.op == ERGO_M_GATHER) {
                out[off + i] = x[(size_t)map[2 * row] * dim + i];
            } else if (p.expert == 2) {
                out[off + i] = ergo_bf(ergo_bf(x[off + i]) + v[off + i]);
            } else if (p.expert == 1) {
                float sum = 0.0f;
                for (unsigned s = 0; s < p.used; s++) {
                    if (map[(size_t)row * p.used + s])
                        sum += x[(off * p.used) + (size_t)s * dim + i];
                }
                out[off + i] = sum;
            } else if (p.expert == 3) {
                float sum = 0.0f;
                for (unsigned s = 0; s < p.used; s++)
                    sum += x[(off * p.used) + (size_t)s * dim + i];
                out[off + i] = sum;
            } else if (p.expert == 4) {
                float sum = 0.0f;
                for (unsigned s = 0; s < p.used; s++) {
                    if (map[(size_t)row * p.used + s] >= 0)
                        sum += x[(off * p.used) + (size_t)s * dim + i];
                }
                out[off + i] = sum;
            } else {
                float sum = 0.0f;
                for (unsigned s = 0; s < p.used; s++)
                    sum += x[(off * p.used) + (size_t)s * dim + i];
                out[off + i] = ergo_bf(ergo_bf(sum) + v[off + i]);
            }
        }
    } else if (p.op == ERGO_M_PREP) {
        unsigned heads = p.heads + 2 * p.kv_heads, token = row / heads, h = row % heads;
        unsigned d = p.head_dim, pos = p.pos + token;
        bool key = h >= p.heads && h < p.heads + p.kv_heads;
        bool value = h >= p.heads + p.kv_heads;
        unsigned kh = h < p.heads ? 0 : (h - p.heads) % p.kv_heads;
        size_t src = (size_t)row * d;
        if (p.used) {
            unsigned b = p.used > 1u ? p.used : (p.rows / heads);
            unsigned srow = p.used > 1u ? p.expert : token;
            if (value) src = ((size_t)b * (p.heads + p.kv_heads) + (size_t)srow * p.kv_heads + kh) * d;
            else if (key) src = ((size_t)b * p.heads + (size_t)srow * p.kv_heads + kh) * d;
            else src = ((size_t)srow * p.heads + h) * d;
        }
        unsigned kvs = p.kv_stride ? p.kv_stride : p.kv_heads;
        size_t cached = (((size_t)value * kvs + (p.kv0 + kh)) * p.cap + (pos % p.cap)) * d;
        device ushort *aux16 = (device ushort *)aux;
        if (value) {
            for (unsigned i = lane; i < d; i += 32)
                aux16[cached + i] = ergo_f32_to_bf16(x[src + i]);
            return;
        }
        float sum = 0.0f;
        for (unsigned i = lane; i < d; i += 32) {
            float a = ergo_bf(x[src + i]);
            sum += a * a;
        }
        float inv = rsqrt(simd_sum(sum) / d + p.eps);
        device const float *scale = key ? v : w;
        device float *qdest = out + ((size_t)token * p.heads + h) * d;
        for (unsigned i = lane; i < d / 2; i += 32) {
            float a = ergo_bf(ergo_bf(x[src + 2 * i]) * inv * scale[2 * i]);
            float b = ergo_bf(ergo_bf(x[src + 2 * i + 1]) * inv * scale[2 * i + 1]);
            float ra = a, rb = b;
            if (p.window) {
                device const float *cs = (device const float *)map + (size_t)token * d + 2 * i;
                float c = cs[0], s = cs[1];
                ra = ergo_bf(a * c - b * s);
                rb = ergo_bf(b * c + a * s);
            }
            if (key) {
                aux16[cached + 2 * i] = (ushort)(as_type<uint>(ra) >> 16);
                aux16[cached + 2 * i + 1] = (ushort)(as_type<uint>(rb) >> 16);
            } else {
                qdest[2 * i] = ra;
                qdest[2 * i + 1] = rb;
            }
        }
    } else {
        unsigned token = row / p.heads, h = row % p.heads, d = p.head_dim, pos = p.pos + token;
        unsigned kh = h / (p.heads / p.kv_heads),
                 first = p.window && pos + 1 > p.window ? pos + 1 - p.window : 0;
        unsigned kvs = p.kv_stride ? p.kv_stride : p.kv_heads;
        size_t qoff = (size_t)row * d, kbase = (size_t)(p.kv0 + kh) * p.cap * d, span = (size_t)kvs * p.cap * d;
        device const ushort *aux16 = (device const ushort *)aux;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float denom = 0.0f, maximum = -1.0e30f;
        for (unsigned i = lane; i < d; i += 32)
            q[i / 32] = x[qoff + i];
        for (unsigned j = first; j <= pos; j++) {
            size_t k = kbase + (size_t)(j % p.cap) * d;
            float dot = 0.0f;
            for (unsigned i = lane; i < d; i += 32)
                dot += q[i / 32] * ergo_bf16_to_f32(aux16[k + i]);
            float score = simd_sum(dot) * rsqrt((float)d);
            float next = fmax(maximum, score), a = exp(maximum - next), b = exp(score - next);
            denom = denom * a + b;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] = acc[i / 32] * a + b * ergo_bf16_to_f32(aux16[span + k + i]);
            maximum = next;
        }
        for (unsigned i = lane; i < d; i += 32)
            out[qoff + i] = ergo_bf(acc[i / 32] / denom);
    }
}

// layer: own: Ergo row operations enforce exact BF16 boundaries, gated residual mix, ReLU2, per-expert norm, and BF16-KV attention
kernel void kernel_ergo_rows(constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                             device float *aux [[buffer(2)]], device const float *x [[buffer(3)]],
                             device const float *w [[buffer(4)]], device const float *v [[buffer(5)]],
                             device const int *map [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 4 + simd;
    if (row < p.rows)
        ergo_row(p, out, aux, x, w, v, map, row, lane);
}

inline float4 ergo_bf4(float4 v) {
    return float4(ergo_bf(v.x), ergo_bf(v.y), ergo_bf(v.z), ergo_bf(v.w));
}

inline float4 ergo_bf16_u4_to_f4(ushort4 h) {
    return float4(as_type<float>((uint)h.x << 16), as_type<float>((uint)h.y << 16),
                  as_type<float>((uint)h.z << 16), as_type<float>((uint)h.w << 16));
}

inline float2 ergo_bf16_u2_to_f2(ushort2 h) {
    return float2(as_type<float>((uint)h.x << 16), as_type<float>((uint)h.y << 16));
}

// layer: own: Wide 256-thread vectorized Ergo RMSNorm, gated residual mix, and per-expert scaled RMSNorm with exact BF16 rounding
kernel void kernel_ergo_norm_wide(constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                                  device float *aux [[buffer(2)]], device const float *x [[buffer(3)]],
                                  device const float *w [[buffer(4)]], device const float *v [[buffer(5)]],
                                  device const int *map [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    unsigned dim4 = p.dim / 4u;
    size_t off4 = (size_t)row * dim4;
    device float4 *out4 = (device float4 *)out;
    device const float4 *aux4 = (device const float4 *)aux;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *w4 = (device const float4 *)w;
    device const float4 *v4 = (device const float4 *)v;

    uint route_expert = p.expert;
    if (p.op == ERGO_M_ROUTE && p.used) {
        int ex = map[row];
        if (ex < 0 || (p.kv_stride && (ex < (int)p.kv0 || ex >= (int)(p.kv0 + p.kv_stride)))) {
            if (p.used == 1u) {
                for (unsigned i = tid; i < dim4; i += 256u)
                    out4[off4 + i] = float4(0.0f);
            }
            return;
        }
        route_expert = (uint)ex;
    }

    bool bf_in = (p.op == ERGO_M_MIX || p.op == ERGO_M_ROUTE || p.used);
    threadgroup float partials[8];
    size_t scale4 = p.op == ERGO_M_ROUTE ? (size_t)route_expert * dim4 : 0;

    float sum = 0.0f;
    for (unsigned i = tid; i < dim4; i += 256u) {
        float4 a = x4[off4 + i];
        if (bf_in) a = ergo_bf4(a);
        sum += dot(a, a);
    }
    float sg = simd_sum(sum);
    if (!lane) partials[simd] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < 8u ? partials[lane] : 0.0f);
    float inv = rsqrt(total / (float)p.dim + p.eps);

    if (p.op == ERGO_M_MIX) {
        for (unsigned i = tid; i < dim4; i += 256u) {
            float4 a = ergo_bf4(x4[off4 + i]);
            float4 norm = a * inv * w4[i];
            float4 g = v4[i];
            float4 branch = 1.0f / (1.0f + exp(-g));
            out4[off4 + i] = norm * branch + aux4[off4 + i] * sqrt((1.0f + branch) / (1.0f + exp(g)));
        }
    } else if (p.op == ERGO_M_ROUTE) {
        float prob_s = p.used ? ergo_bf(v[row] * p.theta) : v[(unsigned)map[2 * row + 1]];
        size_t dst4 = p.used ? off4 : (size_t)(unsigned)map[2 * row + 1] * dim4;
        for (unsigned i = tid; i < dim4; i += 256u) {
            float4 a = ergo_bf4(x4[off4 + i]);
            float4 norm = a * inv * w4[scale4 + i];
            out4[dst4 + i] = ergo_bf4(norm) * prob_s;
        }
    } else {
        for (unsigned i = tid; i < dim4; i += 256u) {
            float4 a = x4[off4 + i];
            if (p.used) a = ergo_bf4(a);
            out4[off4 + i] = ergo_bf4(a * inv * w4[i]);
        }
    }
}

// layer: own: Grid-parallel vectorized Ergo ReLU2 and routed expert reduction with exact BF16 rounding
kernel void kernel_ergo_elem_wide(constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                                  device float *aux [[buffer(2)]], device const float *x [[buffer(3)]],
                                  device const float *w [[buffer(4)]], device const float *v [[buffer(5)]],
                                  device const int *map [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    (void)aux;
    (void)w;
    unsigned dim4 = p.dim / 4u;
    unsigned i = group.x * 256u + tid;
    unsigned row = group.y;
    if (i >= dim4 || row >= p.rows) return;
    size_t off4 = (size_t)row * dim4;
    device float4 *out4 = (device float4 *)out;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *v4 = (device const float4 *)v;
    if (p.op == ERGO_M_RELU2) {
        float4 a = fmax(ergo_bf4(x4[off4 + i]), float4(0.0f));
        out4[off4 + i] = ergo_bf4(a * a);
    } else if (p.expert == 2u) {
        out4[off4 + i] = ergo_bf4(ergo_bf4(x4[off4 + i]) + v4[off4 + i]);
    } else if (p.expert == 1u) {
        float4 sum = float4(0.0f);
        for (unsigned s = 0; s < p.used; s++) {
            if (map[(size_t)row * p.used + s])
                sum += x4[off4 * p.used + (size_t)s * dim4 + i];
        }
        out4[off4 + i] = sum;
    } else if (p.expert == 3u) {
        float4 sum = float4(0.0f);
        for (unsigned s = 0; s < p.used; s++)
            sum += x4[off4 * p.used + (size_t)s * dim4 + i];
        out4[off4 + i] = sum;
    } else if (p.expert == 4u) {
        float4 sum = float4(0.0f);
        for (unsigned s = 0; s < p.used; s++) {
            if (map[(size_t)row * p.used + s] >= 0)
                sum += x4[off4 * p.used + (size_t)s * dim4 + i];
        }
        out4[off4 + i] = sum;
    } else {
        float4 sum = float4(0.0f);
        for (unsigned s = 0; s < p.used; s++)
            sum += x4[off4 * p.used + (size_t)s * dim4 + i];
        out4[off4 + i] = ergo_bf4(ergo_bf4(sum) + v4[off4 + i]);
    }
}

// layer: own: Split-K FlashDecoding kernel for Ergo BF16-KV ring-buffer SWA-512 and global NoPE attention
kernel void kernel_ergo_attn_decode_part(constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                                         device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
                                         device float *scratch [[buffer(4)]],
                                         uint3 group [[threadgroup_position_in_grid]],
                                         uint3 n_groups [[threadgroups_per_grid]],
                                         uint simd [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    uint h = group.x, token = group.y, split = group.z, n_splits = n_groups.z;
    uint d = p.head_dim;
    uint row = token * p.heads + h;
    uint pos = p.pos + token;
    uint kh = h / (p.heads / p.kv_heads);
    uint first = p.window && pos + 1u > p.window ? pos + 1u - p.window : 0u;
    uint kvs = p.kv_stride ? p.kv_stride : p.kv_heads;
    uint kv_len = pos - first + 1u;
    uint chunk = (kv_len + n_splits - 1u) / n_splits;
    uint s_lo = first + split * chunk;
    uint s_hi = min(pos + 1u, s_lo + chunk);
    size_t qoff = (size_t)row * d;
    size_t kbase = (size_t)(p.kv0 + kh) * p.cap * d;
    size_t span = (size_t)kvs * p.cap * d;
    float inv_sqrt_d = rsqrt((float)d);

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 128];

    if (d == 128u) {
        float4 qv = *(device const float4 *)(qbuf + qoff + lane * 4u);
        float4 acc = float4(0.0f);
        float denom = 0.0f, maximum = -1.0e30f;
        for (uint j = s_lo + simd; j < s_hi; j += 4u) {
            size_t k = kbase + (size_t)(j % p.cap) * 128u;
            ushort4 ku = *(device const ushort4 *)(kv + k + lane * 4u);
            float4 kf = ergo_bf16_u4_to_f4(ku);
            float score = simd_sum(dot(qv, kf)) * inv_sqrt_d;
            float next = fmax(maximum, score);
            float a = exp(maximum - next), b = exp(score - next);
            denom = denom * a + b;
            ushort4 vu = *(device const ushort4 *)(kv + span + k + lane * 4u);
            acc = acc * a + b * ergo_bf16_u4_to_f4(vu);
            maximum = next;
        }
        if (!lane) {
            tg_m[simd] = maximum;
            tg_l[simd] = denom;
        }
        tg_o[simd * 128u + lane * 4u + 0u] = acc.x;
        tg_o[simd * 128u + lane * 4u + 1u] = acc.y;
        tg_o[simd * 128u + lane * 4u + 2u] = acc.z;
        tg_o[simd * 128u + lane * 4u + 3u] = acc.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float m = -1.0e30f;
            for (uint s = 0u; s < 4u; s++)
                if (tg_l[s] > 0.0f) m = fmax(m, tg_m[s]);
            float l = 0.0f;
            float4 o = float4(0.0f);
            for (uint s = 0u; s < 4u; s++) {
                if (tg_l[s] > 0.0f) {
                    float sc = exp(tg_m[s] - m);
                    l += tg_l[s] * sc;
                    float4 sv = float4(tg_o[s * 128u + lane * 4u + 0u], tg_o[s * 128u + lane * 4u + 1u],
                                       tg_o[s * 128u + lane * 4u + 2u], tg_o[s * 128u + lane * 4u + 3u]);
                    o += sv * sc;
                }
            }
            if (n_splits == 1u) {
                *(device float4 *)(out + qoff + lane * 4u) = ergo_bf4(o / l);
            } else {
                device float *dst = scratch + ((size_t)row * n_splits + split) * 130u;
                if (!lane) { dst[0] = m; dst[1] = l; }
                dst[2u + lane * 4u + 0u] = o.x;
                dst[2u + lane * 4u + 1u] = o.y;
                dst[2u + lane * 4u + 2u] = o.z;
                dst[2u + lane * 4u + 3u] = o.w;
            }
        }
    } else {
        float2 qv = *(device const float2 *)(qbuf + qoff + lane * 2u);
        float2 acc = float2(0.0f);
        float denom = 0.0f, maximum = -1.0e30f;
        for (uint j = s_lo + simd; j < s_hi; j += 4u) {
            size_t k = kbase + (size_t)(j % p.cap) * 64u;
            ushort2 ku = *(device const ushort2 *)(kv + k + lane * 2u);
            float2 kf = ergo_bf16_u2_to_f2(ku);
            float score = simd_sum(dot(qv, kf)) * inv_sqrt_d;
            float next = fmax(maximum, score);
            float a = exp(maximum - next), b = exp(score - next);
            denom = denom * a + b;
            ushort2 vu = *(device const ushort2 *)(kv + span + k + lane * 2u);
            acc = acc * a + b * ergo_bf16_u2_to_f2(vu);
            maximum = next;
        }
        if (!lane) {
            tg_m[simd] = maximum;
            tg_l[simd] = denom;
        }
        tg_o[simd * 64u + lane * 2u + 0u] = acc.x;
        tg_o[simd * 64u + lane * 2u + 1u] = acc.y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float m = -1.0e30f;
            for (uint s = 0u; s < 4u; s++)
                if (tg_l[s] > 0.0f) m = fmax(m, tg_m[s]);
            float l = 0.0f;
            float2 o = float2(0.0f);
            for (uint s = 0u; s < 4u; s++) {
                if (tg_l[s] > 0.0f) {
                    float sc = exp(tg_m[s] - m);
                    l += tg_l[s] * sc;
                    float2 sv = float2(tg_o[s * 64u + lane * 2u + 0u], tg_o[s * 64u + lane * 2u + 1u]);
                    o += sv * sc;
                }
            }
            if (n_splits == 1u) {
                float2 r = o / l;
                *(device float2 *)(out + qoff + lane * 2u) = float2(ergo_bf(r.x), ergo_bf(r.y));
            } else {
                device float *dst = scratch + ((size_t)row * n_splits + split) * 66u;
                if (!lane) { dst[0] = m; dst[1] = l; }
                dst[2u + lane * 2u + 0u] = o.x;
                dst[2u + lane * 2u + 1u] = o.y;
            }
        }
    }
}

// layer: own: Split-K log-sum-exp combine for Ergo BF16-KV FlashDecoding with exact BF16 output rounding
kernel void kernel_ergo_attn_decode_reduce(constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                                           device const float *scratch [[buffer(2)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    uint h = group.x, token = group.y;
    uint d = p.head_dim;
    uint n_splits = p.used;
    uint row = token * p.heads + h;
    size_t qoff = (size_t)row * d;
    uint stride = d + 2u;
    device const float *base = scratch + (size_t)row * n_splits * stride;
    float m = -1.0e30f;
    for (uint sp = 0u; sp < n_splits; sp++) {
        float ls = base[sp * stride + 1u];
        if (ls > 0.0f) m = fmax(m, base[sp * stride]);
    }
    if (d == 128u) {
        float l = 0.0f;
        float4 o = float4(0.0f);
        for (uint sp = 0u; sp < n_splits; sp++) {
            float ls = base[sp * stride + 1u];
            if (ls > 0.0f) {
                float sc = exp(base[sp * stride] - m);
                l += ls * sc;
                device const float *vp = base + sp * stride + 2u + lane * 4u;
                o += float4(vp[0], vp[1], vp[2], vp[3]) * sc;
            }
        }
        *(device float4 *)(out + qoff + lane * 4u) = ergo_bf4(o / l);
    } else {
        float l = 0.0f;
        float2 o = float2(0.0f);
        for (uint sp = 0u; sp < n_splits; sp++) {
            float ls = base[sp * stride + 1u];
            if (ls > 0.0f) {
                float sc = exp(base[sp * stride] - m);
                l += ls * sc;
                device const float *vp = base + sp * stride + 2u + lane * 2u;
                o += float2(vp[0], vp[1]) * sc;
            }
        }
        float2 r = o / l;
        *(device float2 *)(out + qoff + lane * 2u) = float2(ergo_bf(r.x), ergo_bf(r.y));
    }
}

template <uint D, uint BT>
static inline void ergo_attn_decode_gqa_part_body(
        constant ds4_ergo_metal_args &p, device float *out,
        device const ushort *kv, device const float *qbuf, device float *scratch,
        threadgroup bfloat *tg_k, threadgroup bfloat *tg_v,
        uint3 group, uint3 n_groups, ushort tid, ushort sg, ushort lane) {
    constexpr uint NSG = 8u;
    constexpr uint TK = 16u;
    constexpr uint NPT = D / 32u;
    constexpr uint D4 = D / 4u;
    constexpr uint ROWS_PER_STEP = 256u / D4;
    typedef vec<float, NPT> fvec;
    typedef vec<bfloat, NPT> bfvec;

    const uint b = p.rows / p.heads;
    const uint gqa = p.heads / p.kv_heads;
    const uint tok0 = group.x * BT;
    const uint bt = min(BT, b - tok0);
    const uint kh = group.y % p.kv_heads;
    const uint q_group = group.y / p.kv_heads;
    const uint split = group.z;
    const uint n_splits = n_groups.z;
    const uint g_local = q_group * NSG + (uint)sg;
    const bool active_q = g_local < gqa;
    const uint h = kh * gqa + min(g_local, gqa - 1u);
    const float scale_log2 = rsqrt((float)D) * M_LOG2E_F;

    fvec qv[BT];
    fvec acc[BT];
    float m[BT];
    float l[BT];
#pragma unroll
    for (uint t = 0u; t < BT; t++) {
        if (active_q && t < bt) {
            const uint row = (tok0 + t) * p.heads + h;
            device const fvec *qp = (device const fvec *)(qbuf + (size_t)row * D);
            qv[t] = qp[lane] * scale_log2;
        } else {
            qv[t] = fvec(0.0f);
        }
        acc[t] = fvec(0.0f);
        m[t] = -INFINITY;
        l[t] = 0.0f;
    }

    const uint pos_first = p.pos + tok0;
    const uint group_last = p.pos + tok0 + bt - 1u;
    const uint group_first = p.window != 0u && pos_first + 1u > p.window ? pos_first + 1u - p.window : 0u;
    const uint first_last = p.window != 0u && group_last + 1u > p.window ? group_last + 1u - p.window : 0u;
    const uint group_len = group_last - group_first + 1u;
    const uint raw_chunk = (group_len + n_splits - 1u) / n_splits;
    const uint chunk = n_splits > 1u ? ((raw_chunk + TK - 1u) / TK) * TK : group_len;
    const uint s_lo = group_first + split * chunk;
    const uint s_hi = min(group_last + 1u, s_lo + chunk);

    const uint kvs = p.kv_stride ? p.kv_stride : p.kv_heads;
    const size_t kbase = (size_t)(p.kv0 + kh) * p.cap * D;
    const size_t span = (size_t)kvs * p.cap * D;
    device const bfloat4 *k4 = (device const bfloat4 *)(kv + kbase);
    device const bfloat4 *v4 = (device const bfloat4 *)(kv + span + kbase);

    threadgroup bfloat4 *tgk4 = (threadgroup bfloat4 *)tg_k;
    threadgroup bfloat4 *tgv4 = (threadgroup bfloat4 *)tg_v;

    const uint load_row0 = (uint)tid / D4;
    const uint load_col4 = (uint)tid % D4;
    uint cur_slot = s_lo < s_hi ? s_lo % p.cap : 0u;

    for (uint t0 = s_lo; t0 < s_hi; t0 += TK) {
        const uint tk = min(TK, s_hi - t0);
#pragma unroll
        for (uint rs = 0u; rs < TK; rs += ROWS_PER_STEP) {
            const uint k_in = rs + load_row0;
            if (k_in < tk) {
                uint slot = cur_slot + k_in;
                if (slot >= p.cap) slot = p.cap >= TK ? slot - p.cap : slot % p.cap;
                const size_t src4 = (size_t)slot * D4 + load_col4;
                const uint dst4 = k_in * D4 + load_col4;
                tgk4[dst4] = k4[src4];
                tgv4[dst4] = v4[src4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            const bool need_mask = (t0 < first_last) || (t0 + tk - 1u > pos_first);
#pragma unroll
            for (uint t = 0u; t < BT; t++) {
                if (t < bt) {
                    const uint my_pos = p.pos + tok0 + t;
                    const uint my_first = p.window != 0u && my_pos + 1u > p.window ? my_pos + 1u - p.window : 0u;
                    const fvec qt = qv[t];
                    float mt = m[t];
                    float lt = l[t];
                    fvec at = acc[t];
                    for (uint sub = 0u; sub < tk; sub += 8u) {
                        const uint st = min(8u, tk - sub);
                        float sc[8];
                        float tile_max = -INFINITY;
                        if (st == 8u && !need_mask) {
#pragma unroll
                            for (uint k = 0u; k < 8u; k++) {
                                threadgroup const bfvec *kp = (threadgroup const bfvec *)(tg_k + (sub + k) * D);
                                const float s = simd_sum(dot(qt, fvec(kp[lane])));
                                sc[k] = s;
                                tile_max = max(tile_max, s);
                            }
                        } else {
#pragma unroll
                            for (uint k = 0u; k < 8u; k++) {
                                if (k < st) {
                                    const uint kj = t0 + sub + k;
                                    if (need_mask && (kj < my_first || kj > my_pos)) {
                                        sc[k] = -INFINITY;
                                    } else {
                                        threadgroup const bfvec *kp = (threadgroup const bfvec *)(tg_k + (sub + k) * D);
                                        const float s = simd_sum(dot(qt, fvec(kp[lane])));
                                        sc[k] = s;
                                        tile_max = max(tile_max, s);
                                    }
                                } else {
                                    sc[k] = -INFINITY;
                                }
                            }
                        }
                        if (tile_max > -INFINITY) {
                            const float m_new = max(mt, tile_max);
                            const float corr = lt > 0.0f ? exp2(mt - m_new) : 0.0f;
                            at *= corr;
                            lt *= corr;
                            mt = m_new;
                            if (st == 8u && !need_mask) {
#pragma unroll
                                for (uint k = 0u; k < 8u; k++) {
                                    const float w = exp2(sc[k] - m_new);
                                    lt += w;
                                    threadgroup const bfvec *vp = (threadgroup const bfvec *)(tg_v + (sub + k) * D);
                                    at = fma(fvec(w), fvec(vp[lane]), at);
                                }
                            } else {
#pragma unroll
                                for (uint k = 0u; k < 8u; k++) {
                                    if (k < st && sc[k] > -INFINITY) {
                                        const float w = exp2(sc[k] - m_new);
                                        lt += w;
                                        threadgroup const bfvec *vp = (threadgroup const bfvec *)(tg_v + (sub + k) * D);
                                        at = fma(fvec(w), fvec(vp[lane]), at);
                                    }
                                }
                            }
                        }
                    }
                    m[t] = mt;
                    l[t] = lt;
                    acc[t] = at;
                }
            }
        }
        cur_slot += TK;
        if (cur_slot >= p.cap) cur_slot = p.cap >= TK ? cur_slot - p.cap : cur_slot % p.cap;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        const uint stride = D + 2u;
#pragma unroll
        for (uint t = 0u; t < BT; t++) {
            if (t < bt) {
                const uint row = (tok0 + t) * p.heads + h;
                if (n_splits == 1u) {
                    const float inv = l[t] > 0.0f ? 1.0f / l[t] : 0.0f;
                    const fvec r = acc[t] * inv;
                    if (D == 128u) {
                        *(device float4 *)(out + (size_t)row * D + (uint)lane * 4u) = ergo_bf4(float4(r[0], r[1], r[2], r[3]));
                    } else {
                        *(device float2 *)(out + (size_t)row * D + (uint)lane * 2u) = float2(ergo_bf(r[0]), ergo_bf(r[1]));
                    }
                } else {
                    device float *dst = scratch + ((size_t)row * n_splits + split) * stride;
                    if (lane == 0u) {
                        dst[0] = l[t] > 0.0f ? m[t] * M_LN2_F : -1.0e30f;
                        dst[1] = l[t];
                    }
                    const fvec a = acc[t];
#pragma unroll
                    for (uint i = 0u; i < NPT; i++) dst[2u + (uint)lane * NPT + i] = a[i];
                }
            }
        }
    }
}

// layer: own: GQA-grouped Split-K FlashDecoding for Ergo BF16-KV ring-buffer SWA-512 and global NoPE (D=64, BT=1)
kernel void kernel_ergo_attn_decode_gqa_part_d64_b1(
        constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
        device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
        device float *scratch [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
        uint3 n_groups [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat tg_k[16u * 64u];
    alignas(16) threadgroup bfloat tg_v[16u * 64u];
    ergo_attn_decode_gqa_part_body<64u, 1u>(p, out, kv, qbuf, scratch, tg_k, tg_v, group, n_groups, tid, sg, lane);
}

// layer: own: GQA-grouped Split-K FlashDecoding for Ergo BF16-KV ring-buffer SWA-512 and global NoPE (D=64, BT=4)
kernel void kernel_ergo_attn_decode_gqa_part_d64_b4(
        constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
        device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
        device float *scratch [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
        uint3 n_groups [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat tg_k[16u * 64u];
    alignas(16) threadgroup bfloat tg_v[16u * 64u];
    ergo_attn_decode_gqa_part_body<64u, 4u>(p, out, kv, qbuf, scratch, tg_k, tg_v, group, n_groups, tid, sg, lane);
}

// layer: own: GQA-grouped Split-K FlashDecoding for Ergo BF16-KV ring-buffer SWA-512 and global NoPE (D=128, BT=1)
kernel void kernel_ergo_attn_decode_gqa_part_d128_b1(
        constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
        device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
        device float *scratch [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
        uint3 n_groups [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat tg_k[16u * 128u];
    alignas(16) threadgroup bfloat tg_v[16u * 128u];
    ergo_attn_decode_gqa_part_body<128u, 1u>(p, out, kv, qbuf, scratch, tg_k, tg_v, group, n_groups, tid, sg, lane);
}

// layer: own: GQA-grouped Split-K FlashDecoding for Ergo BF16-KV ring-buffer SWA-512 and global NoPE (D=128, BT=4)
kernel void kernel_ergo_attn_decode_gqa_part_d128_b4(
        constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
        device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
        device float *scratch [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
        uint3 n_groups [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat tg_k[16u * 128u];
    alignas(16) threadgroup bfloat tg_v[16u * 128u];
    ergo_attn_decode_gqa_part_body<128u, 4u>(p, out, kv, qbuf, scratch, tg_k, tg_v, group, n_groups, tid, sg, lane);
}

// layer: own: Threadgroup-tiled FlashAttention for Ergo BF16-KV ring-buffer SWA-512 and global NoPE prefill
kernel void kernel_ergo_attn_prefill(constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                                     device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint b = p.rows / p.heads;
    uint h = group.y;
    uint d = p.head_dim;
    uint kh = h / (p.heads / p.kv_heads);
    uint kvs = p.kv_stride ? p.kv_stride : p.kv_heads;
    uint tok0 = group.x * 8u;
    uint tok_end = min(b, tok0 + 8u);
    uint my_tok = tok0 + simd;
    bool valid = my_tok < b;
    uint my_pos = p.pos + my_tok;
    uint my_first = p.window && my_pos + 1u > p.window ? my_pos + 1u - p.window : 0u;
    uint first_pos = p.pos + tok0;
    uint tile_first = p.window && first_pos + 1u > p.window ? first_pos + 1u - p.window : 0u;
    uint tile_last = p.pos + tok_end - 1u;
    size_t kbase = (size_t)(p.kv0 + kh) * p.cap * d;
    size_t span = (size_t)kvs * p.cap * d;
    size_t qoff = ((size_t)my_tok * p.heads + h) * d;
    float inv_sqrt_d = rsqrt((float)d);

    alignas(8) threadgroup ushort tg_k[16 * 128];
    alignas(8) threadgroup ushort tg_v[16 * 128];

    if (d == 128u) {
        float4 qv = valid ? *(device const float4 *)(qbuf + qoff + lane * 4u) : float4(0.0f);
        float4 acc = float4(0.0f);
        float denom = 0.0f, maximum = -1.0e30f;
        for (uint j0 = tile_first; j0 <= tile_last; j0 += 16u) {
            uint j_cnt = min(16u, tile_last - j0 + 1u);
            for (uint idx = tid; idx < j_cnt * 32u; idx += 256u) {
                uint t = idx >> 5u;
                uint l = idx & 31u;
                size_t k = kbase + (size_t)((j0 + t) % p.cap) * 128u;
                *(threadgroup ushort4 *)(tg_k + t * 128u + l * 4u) = *(device const ushort4 *)(kv + k + l * 4u);
                *(threadgroup ushort4 *)(tg_v + t * 128u + l * 4u) = *(device const ushort4 *)(kv + span + k + l * 4u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid) {
                for (uint t = 0u; t < j_cnt; t++) {
                    uint j = j0 + t;
                    if (j < my_first || j > my_pos) continue;
                    ushort4 ku = *(threadgroup const ushort4 *)(tg_k + t * 128u + lane * 4u);
                    float score = simd_sum(dot(qv, ergo_bf16_u4_to_f4(ku))) * inv_sqrt_d;
                    float next = fmax(maximum, score);
                    float a = exp(maximum - next), bv = exp(score - next);
                    denom = denom * a + bv;
                    ushort4 vu = *(threadgroup const ushort4 *)(tg_v + t * 128u + lane * 4u);
                    acc = acc * a + bv * ergo_bf16_u4_to_f4(vu);
                    maximum = next;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid)
            *(device float4 *)(out + qoff + lane * 4u) = ergo_bf4(acc / denom);
    } else {
        float2 qv = valid ? *(device const float2 *)(qbuf + qoff + lane * 2u) : float2(0.0f);
        float2 acc = float2(0.0f);
        float denom = 0.0f, maximum = -1.0e30f;
        for (uint j0 = tile_first; j0 <= tile_last; j0 += 16u) {
            uint j_cnt = min(16u, tile_last - j0 + 1u);
            for (uint idx = tid; idx < j_cnt * 32u; idx += 256u) {
                uint t = idx >> 5u;
                uint l = idx & 31u;
                size_t k = kbase + (size_t)((j0 + t) % p.cap) * 64u;
                *(threadgroup ushort2 *)(tg_k + t * 64u + l * 2u) = *(device const ushort2 *)(kv + k + l * 2u);
                *(threadgroup ushort2 *)(tg_v + t * 64u + l * 2u) = *(device const ushort2 *)(kv + span + k + l * 2u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid) {
                for (uint t = 0u; t < j_cnt; t++) {
                    uint j = j0 + t;
                    if (j < my_first || j > my_pos) continue;
                    ushort2 ku = *(threadgroup const ushort2 *)(tg_k + t * 64u + lane * 2u);
                    float score = simd_sum(dot(qv, ergo_bf16_u2_to_f2(ku))) * inv_sqrt_d;
                    float next = fmax(maximum, score);
                    float a = exp(maximum - next), bv = exp(score - next);
                    denom = denom * a + bv;
                    ushort2 vu = *(threadgroup const ushort2 *)(tg_v + t * 64u + lane * 2u);
                    acc = acc * a + bv * ergo_bf16_u2_to_f2(vu);
                    maximum = next;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid) {
            float2 r = acc / denom;
            *(device float2 *)(out + qoff + lane * 2u) = float2(ergo_bf(r.x), ergo_bf(r.y));
        }
    }
}

// layer: own: Metal 3 simdgroup_float8x8 FlashAttention for Ergo BF16-KV ring-buffer SWA-512 and global NoPE prefill (head_dim 128)
kernel void kernel_ergo_attn_prefill_m3(constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                                        device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        ushort simd [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    constexpr uint DP = 132u;
    constexpr uint BKV = 32u;
    constexpr uint SP = 36u;
    const uint b = p.rows / p.heads;
    const uint h = group.y;
    const uint kh = h / (p.heads / p.kv_heads);
    const uint kvs = p.kv_stride ? p.kv_stride : p.kv_heads;
    const uint tok0 = group.x * 32u;
    if (tok0 >= b) return;
    const uint tok_end = min(b, tok0 + 32u);
    const uint sg_tok0 = tok0 + (uint)simd * 8u;
    const uint sg_tok_end = min(b, sg_tok0 + 8u);
    const bool sg_valid = sg_tok0 < b;
    const uint first_pos = p.pos + tok0;
    const uint tile_first = p.window && first_pos + 1u > p.window ? first_pos + 1u - p.window : 0u;
    const uint tile_last = p.pos + tok_end - 1u;
    const uint sg_first_pos = p.pos + sg_tok0;
    const uint sg_first = p.window && sg_first_pos + 1u > p.window ? sg_first_pos + 1u - p.window : 0u;
    const uint sg_last = sg_valid ? p.pos + sg_tok_end - 1u : 0u;
    const size_t kbase = (size_t)(p.kv0 + kh) * p.cap * D;
    const size_t span = (size_t)kvs * p.cap * D;
    const float inv_sqrt_d = rsqrt((float)D);

    alignas(16) threadgroup float tg_kv[BKV * DP];
    alignas(16) threadgroup float tg_s[4][8u * SP];
    alignas(16) threadgroup float tg_d[4][64u];

    for (uint idx = (uint)tid; idx < 32u * 32u; idx += 128u) {
        const uint rr = idx >> 5u;
        const uint c4 = (idx & 31u) * 4u;
        const uint tok = tok0 + rr;
        float4 qv = float4(0.0f);
        if (tok < b) {
            const size_t qoff = ((size_t)tok * p.heads + h) * D;
            qv = *(device const float4 *)(qbuf + qoff + c4);
        }
        *(threadgroup float4 *)(tg_kv + rr * DP + c4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 Qr[16], O[16];
#pragma unroll
    for (uint t = 0u; t < 16u; t++) {
        simdgroup_load(Qr[t], tg_kv + ((uint)simd * 8u) * DP + t * 8u, DP, ulong2(0, 0), false);
        O[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    threadgroup float *S = tg_s[simd];
    threadgroup float *Dg = tg_d[simd];
    for (uint i = (uint)lane; i < 64u; i += 32u) Dg[i] = 0.0f;
    const uint sr = (uint)lane >> 2u;
    const uint c0 = ((uint)lane & 3u) * 8u;
    const uint my_tok = sg_tok0 + sr;
    const bool r_live = my_tok < b;
    const uint my_pos = p.pos + my_tok;
    const uint my_first = p.window && my_pos + 1u > p.window ? my_pos + 1u - p.window : 0u;
    float max_s = -3.0e38f;
    float sum_s = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j0 = tile_first; j0 <= tile_last; j0 += BKV) {
        const uint j_cnt = min(BKV, tile_last - j0 + 1u);
        for (uint idx = (uint)tid; idx < BKV * 32u; idx += 128u) {
            const uint t = idx >> 5u;
            const uint c4 = (idx & 31u) * 4u;
            float4 kv_f = float4(0.0f);
            if (t < j_cnt) {
                const size_t k = kbase + (size_t)((j0 + t) % p.cap) * D + c4;
                kv_f = ergo_bf16_u4_to_f4(*(device const ushort4 *)(kv + k));
            }
            *(threadgroup float4 *)(tg_kv + t * DP + c4) = kv_f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool sg_active = sg_valid && j0 <= sg_last && j0 + j_cnt > sg_first;
        if (sg_active) {
#pragma unroll
            for (uint jb = 0u; jb < 4u; jb++) {
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
#pragma unroll
                for (uint t = 0u; t < 16u; t++) {
                    simdgroup_float8x8 kt;
                    simdgroup_load(kt, tg_kv + (jb * 8u) * DP + t * 8u, DP, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, Qr[t], kt, acc);
                }
                simdgroup_store(acc, S + jb * 8u, SP, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = (uint)tid; idx < BKV * 32u; idx += 128u) {
            const uint t = idx >> 5u;
            const uint c4 = (idx & 31u) * 4u;
            float4 vv_f = float4(0.0f);
            if (t < j_cnt) {
                const size_t k = kbase + (size_t)((j0 + t) % p.cap) * D + c4;
                vv_f = ergo_bf16_u4_to_f4(*(device const ushort4 *)(kv + span + k));
            }
            *(threadgroup float4 *)(tg_kv + t * DP + c4) = vv_f;
        }

        bool pv_needed = false;
        if (sg_active) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float sc[8];
            float bm = -3.0e38f;
#pragma unroll
            for (uint c = 0u; c < 8u; c++) {
                const uint t = c0 + c;
                const uint kj = j0 + t;
                const bool ok = r_live && t < j_cnt && kj >= my_first && kj <= my_pos;
                const float v = ok ? S[sr * SP + t] * inv_sqrt_d : -3.0e38f;
                sc[c] = v;
                bm = fmax(bm, v);
            }
            bm = fmax(bm, simd_shuffle_xor(bm, 1));
            bm = fmax(bm, simd_shuffle_xor(bm, 2));
            float alpha = 1.0f;
            if (bm > -1.0e30f) {
                const float mn = fmax(max_s, bm);
                alpha = max_s > -1.0e30f ? exp(max_s - mn) : 0.0f;
                float rs = 0.0f;
#pragma unroll
                for (uint c = 0u; c < 8u; c++) {
                    const uint t = c0 + c;
                    const uint kj = j0 + t;
                    const bool ok = r_live && t < j_cnt && kj >= my_first && kj <= my_pos;
                    const float pv = ok ? exp(sc[c] - mn) : 0.0f;
                    S[sr * SP + t] = pv;
                    rs += pv;
                }
                rs += simd_shuffle_xor(rs, 1);
                rs += simd_shuffle_xor(rs, 2);
                sum_s = sum_s * alpha + rs;
                max_s = mn;
            } else {
#pragma unroll
                for (uint c = 0u; c < 8u; c++) S[sr * SP + c0 + c] = 0.0f;
            }
            pv_needed = simd_any(bm > -1.0e30f);
            if (simd_any(alpha != 1.0f)) {
                if ((lane & 3u) == 0u) Dg[sr * 8u + sr] = alpha;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 dg;
                simdgroup_load(dg, Dg, 8u, ulong2(0, 0), false);
#pragma unroll
                for (uint t = 0u; t < 16u; t++) simdgroup_multiply(O[t], dg, O[t]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pv_needed) {
#pragma unroll
            for (uint jb = 0u; jb < 4u; jb++) {
                simdgroup_float8x8 pm;
                simdgroup_load(pm, S + jb * 8u, SP, ulong2(0, 0), false);
#pragma unroll
                for (uint t = 0u; t < 16u; t++) {
                    simdgroup_float8x8 vt;
                    simdgroup_load(vt, tg_kv + (jb * 8u) * DP + t * 8u, DP, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O[t], pm, vt, O[t]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_valid) {
        if ((lane & 3u) == 0u) Dg[sr * 8u + sr] = sum_s > 0.0f ? 1.0f / sum_s : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dg;
        simdgroup_load(dg, Dg, 8u, ulong2(0, 0), false);
        threadgroup float *Os = tg_kv + (uint)simd * (8u * DP);
#pragma unroll
        for (uint t = 0u; t < 16u; t++) {
            simdgroup_multiply(O[t], dg, O[t]);
            simdgroup_store(O[t], Os + t * 8u, DP, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = 0u; rr < 8u; rr++) {
            const uint tok = sg_tok0 + rr;
            if (tok < b) {
                const size_t qoff = ((size_t)tok * p.heads + h) * D;
                *(device float4 *)(out + qoff + (uint)lane * 4u) =
                    ergo_bf4(*(threadgroup const float4 *)(Os + rr * DP + (uint)lane * 4u));
            }
        }
    }
}

#ifdef DS4_METAL_HAS_TENSOR
// layer: own: NAX FlashAttention for Ergo BF16-KV ring-buffer SWA-512 and global NoPE prefill (head_dim 128)
kernel void kernel_ergo_attn_prefill_nax(constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                                         device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         ushort simd [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]],
                                         ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint D = 128u;
    constexpr uint DP = 136u;
    constexpr uint BKV = 32u;
    const uint b = p.rows / p.heads;
    const uint h = group.y;
    const uint kh = h / (p.heads / p.kv_heads);
    const uint kvs = p.kv_stride ? p.kv_stride : p.kv_heads;
    const uint tok0 = group.x * 64u;
    if (tok0 >= b) return;
    const uint tok_end = min(b, tok0 + 64u);
    const uint sg_tok0 = tok0 + (uint)simd * 16u;
    const uint sg_tok_end = min(b, sg_tok0 + 16u);
    const bool sg_valid = sg_tok0 < b;
    const uint first_pos = p.pos + tok0;
    const uint tile_first = p.window && first_pos + 1u > p.window ? first_pos + 1u - p.window : 0u;
    const uint tile_last = p.pos + tok_end - 1u;
    const uint sg_first_pos = p.pos + sg_tok0;
    const uint sg_first = p.window && sg_first_pos + 1u > p.window ? sg_first_pos + 1u - p.window : 0u;
    const uint sg_last = sg_valid ? p.pos + sg_tok_end - 1u : 0u;
    const size_t kbase = (size_t)(p.kv0 + kh) * p.cap * D;
    const size_t span = (size_t)kvs * p.cap * D;
    const float inv_sqrt_d = rsqrt((float)D);

    const ushort qid = lane >> 2;
    const ushort fm = (qid & 4u) | ((lane >> 1) & 3u);
    const ushort fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const ushort fcol = 2u * fn;

    const uint my_tok[2] = { sg_tok0 + (uint)fm, sg_tok0 + (uint)fm + 8u };
    const uint my_pos[2] = { p.pos + my_tok[0], p.pos + my_tok[1] };
    const uint my_first[2] = {
        p.window && my_pos[0] + 1u > p.window ? my_pos[0] + 1u - p.window : 0u,
        p.window && my_pos[1] + 1u > p.window ? my_pos[1] + 1u - p.window : 0u,
    };
    const size_t qoff[2] = {
        ((size_t)min(my_tok[0], b - 1u) * p.heads + h) * D,
        ((size_t)min(my_tok[1], b - 1u) * p.heads + h) * D,
    };

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;

    bfloat q_reg[4][16];
    if (sg_valid) {
#pragma unroll
        for (short cc = 0; cc < 4; ++cc) {
            const uint d0 = 32u * (uint)cc + (uint)fcol;
            const bfloat4 q0l = bfloat4(*(device const float4 *)(qbuf + qoff[0] + d0));
            const bfloat4 q0h = bfloat4(*(device const float4 *)(qbuf + qoff[0] + d0 + 4u));
            const bfloat4 q1l = bfloat4(*(device const float4 *)(qbuf + qoff[1] + d0));
            const bfloat4 q1h = bfloat4(*(device const float4 *)(qbuf + qoff[1] + d0 + 4u));
#pragma unroll
            for (short j = 0; j < 4; ++j) {
                q_reg[cc][j]      = q0l[j];
                q_reg[cc][4 + j]  = q1l[j];
                q_reg[cc][8 + j]  = q0h[j];
                q_reg[cc][12 + j] = q1h[j];
            }
        }
    }

    auto o0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
#pragma unroll
    for (short i = 0; i < 16; ++i) {
        o0[i] = 0.0f;
        o1[i] = 0.0f;
        o2[i] = 0.0f;
        o3[i] = 0.0f;
    }
    float max_s[2] = { -3.0e38f, -3.0e38f };
    float sum_s[2] = { 0.0f, 0.0f };

    alignas(16) threadgroup bfloat tg_k[BKV * DP];
    alignas(16) threadgroup bfloat tg_v[BKV * DP];

    for (uint j0 = tile_first; j0 <= tile_last; j0 += BKV) {
        const uint j_cnt = min(BKV, tile_last - j0 + 1u);
        for (uint idx = (uint)tid; idx < BKV * 16u; idx += 128u) {
            const uint t = idx >> 4u;
            const uint c8 = (idx & 15u) * 8u;
            if (t < j_cnt) {
                const size_t k = kbase + (size_t)((j0 + t) % p.cap) * D + c8;
                *(threadgroup uint4 *)(tg_k + t * DP + c8) = *(device const uint4 *)(kv + k);
                *(threadgroup uint4 *)(tg_v + t * DP + c8) = *(device const uint4 *)(kv + span + k);
            } else {
                *(threadgroup uint4 *)(tg_k + t * DP + c8) = uint4(0u);
                *(threadgroup uint4 *)(tg_v + t * DP + c8) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_valid && j0 <= sg_last && j0 + j_cnt > sg_first) {
            auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
#pragma unroll
            for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
#pragma unroll
            for (short cc = 0; cc < 4; ++cc) {
                const uint d0 = 32u * (uint)cc + (uint)fcol;
                const bfloat4 k0l = *(threadgroup const bfloat4 *)(tg_k + ((uint)fm) * DP + d0);
                const bfloat4 k0h = *(threadgroup const bfloat4 *)(tg_k + ((uint)fm) * DP + d0 + 4u);
                const bfloat4 k1l = *(threadgroup const bfloat4 *)(tg_k + ((uint)fm + 8u) * DP + d0);
                const bfloat4 k1h = *(threadgroup const bfloat4 *)(tg_k + ((uint)fm + 8u) * DP + d0 + 4u);
                const bfloat4 k2l = *(threadgroup const bfloat4 *)(tg_k + ((uint)fm + 16u) * DP + d0);
                const bfloat4 k2h = *(threadgroup const bfloat4 *)(tg_k + ((uint)fm + 16u) * DP + d0 + 4u);
                const bfloat4 k3l = *(threadgroup const bfloat4 *)(tg_k + ((uint)fm + 24u) * DP + d0);
                const bfloat4 k3h = *(threadgroup const bfloat4 *)(tg_k + ((uint)fm + 24u) * DP + d0 + 4u);
#pragma unroll
                for (short i = 0; i < 16; ++i) qa_ct[i] = q_reg[cc][i];
#pragma unroll
                for (short j = 0; j < 4; ++j) {
                    kb_ct[j]      = k0l[j];
                    kb_ct[4 + j]  = k1l[j];
                    kb_ct[8 + j]  = k2l[j];
                    kb_ct[12 + j] = k3l[j];
                    kb_ct[16 + j] = k0h[j];
                    kb_ct[20 + j] = k1h[j];
                    kb_ct[24 + j] = k2h[j];
                    kb_ct[28 + j] = k3h[j];
                }
                qk_op.run(qa_ct, kb_ct, s_ct);
            }

            vec<float, 8> s[2];
#pragma unroll
            for (short i = 0; i < 8; ++i) {
                s[0][i] = s_ct[i] * inv_sqrt_d;
                s[1][i] = s_ct[8 + i] * inv_sqrt_d;
            }
            bool kmask[2][2][4];
#pragma unroll
            for (short r = 0; r < 2; ++r) {
                const bool r_live = my_tok[r] < b;
#pragma unroll
                for (short f = 0; f < 2; ++f) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) {
                        const uint t = 16u * (uint)f + (uint)fn + (uint)j;
                        const uint kj = j0 + t;
                        const bool ok = r_live && t < j_cnt && kj >= my_first[r] && kj <= my_pos[r];
                        kmask[r][f][j] = ok;
                        if (!ok) s[f][4 * r + j] = -3.0e38f;
                    }
                }
            }

            float factor[2] = { 1.0f, 1.0f };
#pragma unroll
            for (short r = 0; r < 2; ++r) {
                float m = -3.0e38f;
#pragma unroll
                for (short f = 0; f < 2; ++f) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) m = fmax(m, s[f][4 * r + j]);
                }
                m = fmax(m, simd_shuffle_xor(m, 1));
                m = fmax(m, simd_shuffle_xor(m, 8));
                if (m > -1.0e30f) {
                    const float m_new = fmax(max_s[r], m);
                    const float corr = exp(max_s[r] - m_new);
                    float rs = 0.0f;
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            const float pv = kmask[r][f][j] ? exp(s[f][4 * r + j] - m_new) : 0.0f;
                            s[f][4 * r + j] = pv;
                            rs += pv;
                        }
                    }
                    rs += simd_shuffle_xor(rs, 1);
                    rs += simd_shuffle_xor(rs, 8);
                    sum_s[r] = sum_s[r] * corr + rs;
                    max_s[r] = m_new;
                    factor[r] = corr;
                } else {
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) s[f][4 * r + j] = 0.0f;
                    }
                }
            }

            if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
#pragma unroll
                for (short hh = 0; hh < 2; ++hh) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) {
                        o0[8 * hh + j] *= factor[0];
                        o0[8 * hh + 4 + j] *= factor[1];
                        o1[8 * hh + j] *= factor[0];
                        o1[8 * hh + 4 + j] *= factor[1];
                        o2[8 * hh + j] *= factor[0];
                        o2[8 * hh + 4 + j] *= factor[1];
                        o3[8 * hh + j] *= factor[0];
                        o3[8 * hh + 4 + j] *= factor[1];
                    }
                }
            }

#pragma unroll
            for (short i = 0; i < 8; ++i) {
                pa_ct[i] = bfloat(s[0][i]);
                pa_ct[8 + i] = bfloat(s[1][i]);
            }
#pragma unroll
            for (short cc = 0; cc < 4; ++cc) {
                const uint d0 = 32u * (uint)cc + (uint)fcol;
                const bfloat4 v0l = *(threadgroup const bfloat4 *)(tg_v + ((uint)fm) * DP + d0);
                const bfloat4 v0h = *(threadgroup const bfloat4 *)(tg_v + ((uint)fm) * DP + d0 + 4u);
                const bfloat4 v1l = *(threadgroup const bfloat4 *)(tg_v + ((uint)fm + 8u) * DP + d0);
                const bfloat4 v1h = *(threadgroup const bfloat4 *)(tg_v + ((uint)fm + 8u) * DP + d0 + 4u);
                const bfloat4 v2l = *(threadgroup const bfloat4 *)(tg_v + ((uint)fm + 16u) * DP + d0);
                const bfloat4 v2h = *(threadgroup const bfloat4 *)(tg_v + ((uint)fm + 16u) * DP + d0 + 4u);
                const bfloat4 v3l = *(threadgroup const bfloat4 *)(tg_v + ((uint)fm + 24u) * DP + d0);
                const bfloat4 v3h = *(threadgroup const bfloat4 *)(tg_v + ((uint)fm + 24u) * DP + d0 + 4u);
#pragma unroll
                for (short j = 0; j < 4; ++j) {
                    vb_ct[j]      = v0l[j];
                    vb_ct[4 + j]  = v1l[j];
                    vb_ct[8 + j]  = v0h[j];
                    vb_ct[12 + j] = v1h[j];
                    vb_ct[16 + j] = v2l[j];
                    vb_ct[20 + j] = v3l[j];
                    vb_ct[24 + j] = v2h[j];
                    vb_ct[28 + j] = v3h[j];
                }
                if (cc == 0) pv_op.run(pa_ct, vb_ct, o0);
                else if (cc == 1) pv_op.run(pa_ct, vb_ct, o1);
                else if (cc == 2) pv_op.run(pa_ct, vb_ct, o2);
                else pv_op.run(pa_ct, vb_ct, o3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_valid) {
#pragma unroll
        for (short r = 0; r < 2; ++r) {
            if (my_tok[r] >= b) continue;
            const float rr = sum_s[r] > 0.0f ? 1.0f / sum_s[r] : 0.0f;
#pragma unroll
            for (short cc = 0; cc < 4; ++cc) {
                const uint d0 = 32u * (uint)cc + (uint)fcol;
                float4 e0, e1;
                if (cc == 0) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) { e0[j] = o0[4 * r + j]; e1[j] = o0[8 + 4 * r + j]; }
                } else if (cc == 1) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) { e0[j] = o1[4 * r + j]; e1[j] = o1[8 + 4 * r + j]; }
                } else if (cc == 2) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) { e0[j] = o2[4 * r + j]; e1[j] = o2[8 + 4 * r + j]; }
                } else {
#pragma unroll
                    for (short j = 0; j < 4; ++j) { e0[j] = o3[4 * r + j]; e1[j] = o3[8 + 4 * r + j]; }
                }
                *(device float4 *)(out + qoff[r] + d0) = ergo_bf4(e0 * rr);
                *(device float4 *)(out + qoff[r] + d0 + 4u) = ergo_bf4(e1 * rr);
            }
        }
    }
}

// layer: own: Ergo BF16 matmul keeps activations in bfloat and F32 accumulator so ReLU2 values above 65504 do not overflow FP16
kernel void kernel_ergo_bf16_mm(device float *out [[buffer(0)]], device bfloat *weights [[buffer(1)]],
                                device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 64, N = 32, K = 32;
    int width = (int)p[1], full_width = (int)(p[3] / 2u), batch = (int)p[4];
    int out_stride = (int)p[5], out_col0 = (int)p[6], k_off = (int)p[7];
    int row = (int)group.x * M, token = (int)group.y * N, live = min(N, batch - token);
    threadgroup bfloat activation[N * K];
    auto a = tensor(activation, dextents<int32_t, 2>(K, N));
    auto w = tensor(weights + (size_t)row * full_width + k_off,
                    dextents<int32_t, 2>(width, M), array<int, 2>({1, full_width}));
    matmul2d<matmul2d_descriptor(N, M, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>>
        mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++)
        if (acc.is_valid_element(i))
            acc[i] = 0.0f;
    for (int k = 0; k < width; k += K) {
        for (int at = (int)tid; at < N * K; at += 128) {
            int t = at / K;
            activation[at] = t < live ? bfloat(x[(size_t)(token + t) * width + k + at % K]) : bfloat(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tile = w.slice(k, 0);
        mm.run(a, tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto dest = tensor(out + (size_t)token * out_stride + out_col0 + row,
                       dextents<int32_t, 2>(M, live), array<int, 2>({1, out_stride}));
    acc.store(dest);
}

// layer: own: Ergo quantized matmul unpacks Q8_0, IQ2_XXS, Q2_K, and MXFP4 into F32 tiles with F32 activations for ReLU2 range safety
kernel void kernel_ergo_quant_mm(device float *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                 device float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 64, N = 32, K = 32;
    int width = (int)p[1], stride = (int)p[3], batch = (int)p[4];
    int out_stride = (int)p[5], out_col0 = (int)p[6];
    int row = (int)group.x * M, token = (int)group.y * N, live = min(N, batch - token);
    threadgroup float tile[M * K];
    auto a = tensor(x + (size_t)token * width, dextents<int32_t, 2>(width, live));
    auto w = tensor(tile, dextents<int32_t, 2>(K, M));
    matmul2d<matmul2d_descriptor(N, M, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>>
        mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++)
        if (acc.is_valid_element(i))
            acc[i] = 0.0f;
    for (int k = 0; k < width; k += K) {
        for (unsigned at = tid; at < (unsigned)(M * K / 8); at += 128) {
            unsigned r = at / (K / 8), col = (unsigned)k + (at % (K / 8)) * 8, lane = (col / 8) % 32;
            device const uchar *packed = weights + (size_t)(row + (int)r) * stride;
            if (p[0] == 39) {
                ergo_unpack_eight<1>(tile + at * 8, packed + (col / 32) * 17, 39, lane & 3);
            } else if (p[0] == 8) {
                ergo_unpack_eight<1>(tile + at * 8, packed + (col / 32) * 34, 8, lane & 3);
            } else {
                unsigned block_size = p[0] == 16 ? 66 : 84;
                ergo_unpack_eight<1>(tile + at * 8, packed + (col / 256) * block_size, p[0], lane);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto current = a.slice(k, 0);
        mm.run(current, w, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto dest = tensor(out + (size_t)token * out_stride + out_col0 + row,
                       dextents<int32_t, 2>(M, live), array<int, 2>({1, out_stride}));
    acc.store(dest);
}

struct ergo_stage_q8_0_int8 {
    float d;
    char4 q[4];
    void fetch(device const block_q8_0 *xb, short il) thread {
        device const ushort *p = (device const ushort *)(xb->qs + 16 * il);
        if (il == 0) d = (float)xb->d;
        FOR_UNROLL (short i = 0; i < 4; i++) {
            const ushort u0 = p[i * 2], u1 = p[i * 2 + 1];
            q[i] = char4((int8_t)(u0 & 0xFF), (int8_t)(u0 >> 8),
                         (int8_t)(u1 & 0xFF), (int8_t)(u1 >> 8));
        }
    }
    void store(threadgroup bfloat4 *dst) const thread {
        dst[0] = (bfloat4)q[0];
        dst[1] = (bfloat4)q[1];
        dst[2] = (bfloat4)q[2];
        dst[3] = (bfloat4)q[3];
    }
};

// layer: own: Ergo double-buffered NAX Q8_0 matmul with bfloat activations and exact per-block float scales for ReLU2 range safety
template <bool SPLIT>
kernel void kernel_ergo_q8_0_bf16_staged_t(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        constant int      & k_part,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BKP = BK + 8;
    constexpr int SM = 16;
    constexpr int NC = BK / 16;
    constexpr int TILE = BN * BKP;
    constexpr int DTILE = 2 * BN;
    alignas(16) threadgroup bfloat Ws[2 * TILE];
    alignas(16) threadgroup float Ds[2 * DTILE];

    const int im = SPLIT ? 0 : (int)tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;
    const int r1 = (int)tgpig.x * BM;
    const int r0 = (int)tgpig.y * BN;
    const int k0 = SPLIT ? (int)tgpig.z * k_part : 0;
    const int k1 = SPLIT ? k0 + k_part : args.ne00;
    const uint64_t offset0 = (uint64_t)(i12 / args.r2) * args.nb02 + (uint64_t)(i13 / args.r3) * args.nb03;
    device const char *wrow = srcA + offset0 + args.nb01 * (uint64_t)r0;

    const int lrow = (int)tiitg / NC;
    const int lc16 = (int)tiitg % NC;
    const short il = (short)(lc16 & 1);
    const int blk_half = lc16 >> 1;
    device const block_q8_0 *wl0 = (device const block_q8_0 *)(wrow + args.nb01 * (uint64_t)lrow);
    device const block_q8_0 *wl1 = (device const block_q8_0 *)(wrow + args.nb01 * (uint64_t)(lrow + 32));
    const int wd0 = lrow * BKP + lc16 * 16;
    const int wd1 = (lrow + 32) * BKP + lc16 * 16;
    ergo_stage_q8_0_int8 st0, st1;

    const int ntok = args.ne1;
    const int sm = SM * (int)sgitg;
    const int rows = min(SM, ntok - r1 - sm);
    const short2 fc = ds4_core_frag_coord(lane);
    const int ldx = (int)(args.nb11 / sizeof(bfloat));
    device const bfloat *xb = (device const bfloat *)(srcB + args.nb12 * (uint64_t)i12 + args.nb13 * (uint64_t)i13);
    const int t0 = min(r1 + sm + fc.y, ntok - 1);
    const int t1 = min(r1 + sm + fc.y + 8, ntok - 1);
    device const bfloat *x0 = xb + (uint64_t)t0 * (uint64_t)ldx + fc.x;
    device const bfloat *x1 = xb + (uint64_t)t1 * (uint64_t)ldx + fc.x;

    vec<float, 8> acc[BN / 16];
    FOR_UNROLL (short j = 0; j < BN / 16; j++) acc[j] = 0.0f;
    vec<bfloat, 4> a_cur[NC][2];
    vec<bfloat, 4> a_next[NC][2];

    {
        const int kb = (k0 >> 5) + blk_half;
        st0.fetch(wl0 + kb, il);
        st1.fetch(wl1 + kb, il);
        st0.store((threadgroup bfloat4 *)(Ws + wd0));
        st1.store((threadgroup bfloat4 *)(Ws + wd1));
        if (il == 0) {
            Ds[blk_half * BN + lrow] = st0.d;
            Ds[blk_half * BN + lrow + 32] = st1.d;
        }
    }
    if (rows > 0) {
        FOR_UNROLL (short s = 0; s < NC; s++) {
            a_cur[s][0] = *(device const vec<bfloat, 4> *)(x0 + k0 + s * 16);
            a_cur[s][1] = *(device const vec<bfloat, 4> *)(x1 + k0 + s * 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = k0, it = 0; k < k1; k += BK, it++) {
        const bool more = k + BK < k1;
        if (more) {
            const int kb = ((k + BK) >> 5) + blk_half;
            st0.fetch(wl0 + kb, il);
            st1.fetch(wl1 + kb, il);
        }
        if (rows > 0) {
            const int kn = more ? k + BK : k;
            FOR_UNROLL (short s = 0; s < NC; s++) {
                a_next[s][0] = *(device const vec<bfloat, 4> *)(x0 + kn + s * 16);
                a_next[s][1] = *(device const vec<bfloat, 4> *)(x1 + kn + s * 16);
            }
            threadgroup const bfloat *ws = Ws + (it & 1) * TILE + fc.y * BKP + fc.x;
            threadgroup const float *ds_base = Ds + (it & 1) * DTILE;
            FOR_UNROLL (short bi = 0; bi < 2; bi++) {
                threadgroup const float *ds = ds_base + bi * BN;
                vec<bfloat, 8> a0, a1;
                FOR_UNROLL (short c = 0; c < 4; c++) {
                    a0[c] = a_cur[bi * 2][0][c];
                    a0[4 + c] = a_cur[bi * 2][1][c];
                    a1[c] = a_cur[bi * 2 + 1][0][c];
                    a1[4 + c] = a_cur[bi * 2 + 1][1][c];
                }
                FOR_UNROLL (short j = 0; j < BN / 16; j += 2) {
                    vec<float, 8> blk0 = 0.0f, blk1 = 0.0f;
                    FOR_UNROLL (short hs = 0; hs < 2; hs++) {
                        const short s = bi * 2 + hs;
                        threadgroup const bfloat *p0 = ws + (j * 16) * BKP + s * 16;
                        threadgroup const bfloat *p1 = p0 + 16 * BKP;
                        vec<bfloat, 8> b0, b1;
                        FOR_UNROLL (short c = 0; c < 4; c++) {
                            b0[c] = p0[c];
                            b0[4 + c] = p0[8 * BKP + c];
                            b1[c] = p1[c];
                            b1[4 + c] = p1[8 * BKP + c];
                        }
                        ds4_core_frag_mma<bfloat>(blk0, blk1, hs == 0 ? a0 : a1, b0, b1);
                    }
                    const float4 sc0 = *(threadgroup const float4 *)(ds + j * 16 + fc.x);
                    const float4 sc1 = *(threadgroup const float4 *)(ds + (j + 1) * 16 + fc.x);
                    FOR_UNROLL (short c = 0; c < 4; c++) {
                        acc[j][c] = fma(blk0[c], sc0[c], acc[j][c]);
                        acc[j][4 + c] = fma(blk0[4 + c], sc0[c], acc[j][4 + c]);
                        acc[j + 1][c] = fma(blk1[c], sc1[c], acc[j + 1][c]);
                        acc[j + 1][4 + c] = fma(blk1[4 + c], sc1[c], acc[j + 1][4 + c]);
                    }
                }
            }
            FOR_UNROLL (short s = 0; s < NC; s++) {
                a_cur[s][0] = a_next[s][0];
                a_cur[s][1] = a_next[s][1];
            }
        }
        if (more) {
            const int nxt = (it + 1) & 1;
            threadgroup bfloat *wn = Ws + nxt * TILE;
            st0.store((threadgroup bfloat4 *)(wn + wd0));
            st1.store((threadgroup bfloat4 *)(wn + wd1));
            if (il == 0) {
                const int db = nxt * DTILE + blk_half * BN;
                Ds[db + lrow] = st0.d;
                Ds[db + lrow + 32] = st1.d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rows <= 0) return;
    const int M = args.ne0;
    device float *dst_batch;
    uint64_t ldd;
    if (SPLIT) {
        dst_batch = (device float *)dst + (uint64_t)tgpig.z * (uint64_t)ntok * (uint64_t)M;
        ldd = (uint64_t)M;
    } else {
        dst_batch = args.dst_nb1
            ? (device float *)dst + (uint64_t)im * args.dst_nb2
            : (device float *)dst + (uint64_t)im * (uint64_t)ntok * (uint64_t)M;
        ldd = args.dst_nb1 ? args.dst_nb1 : (uint64_t)M;
    }
    const bool row0 = fc.y < rows;
    const bool row1 = fc.y + 8 < rows;
    device float *d = dst_batch + (uint64_t)(r1 + sm + fc.y) * ldd + r0 + fc.x;
    FOR_UNROLL (short j = 0; j < BN / 16; j++) {
        FOR_UNROLL (short c = 0; c < 4; c++) {
            if (row0) d[j * 16 + c] = acc[j][c];
            if (row1) d[8 * ldd + j * 16 + c] = acc[j][4 + c];
        }
    }
}

typedef decltype(kernel_ergo_q8_0_bf16_staged_t<false>) ergo_q8_0_bf16_staged_fn_t;
// layer: own: Ergo double-buffered NAX Q8_0 matmul with bfloat activations and exact per-block float scales for ReLU2 range safety
template [[host_name("kernel_ergo_q8_0_bf16_staged")]] kernel ergo_q8_0_bf16_staged_fn_t kernel_ergo_q8_0_bf16_staged_t<false>;
// layer: own: Ergo split-K NAX Q8_0 matmul with bfloat activations and exact per-block float scales for ReLU2 range safety
template [[host_name("kernel_ergo_q8_0_bf16_staged_split")]] kernel ergo_q8_0_bf16_staged_fn_t kernel_ergo_q8_0_bf16_staged_t<true>;

template <uint D>
static inline void ergo_attn_decode_nax_part_body(
        constant ds4_ergo_metal_args &p, device float *out,
        device const ushort *kv, device const float *qbuf, device float *scratch,
        threadgroup bfloat *tg_q, threadgroup bfloat *tg_kv,
        uint3 group, uint3 n_groups, ushort tid, ushort simd, ushort lane) {
    constexpr uint BKV = 32u;
    constexpr uint NC = D / 32u;
    constexpr uint VEC8 = D / 8u;
    const uint b = p.rows / p.heads;
    const uint gqa = p.heads / p.kv_heads;
    const uint total_q = b * gqa;
    const uint q_base = group.x * 64u;
    if (q_base >= total_q) return;
    const uint kh = group.y;
    const uint split = group.z;
    const uint n_splits = n_groups.z;
    const uint sg_q0 = q_base + (uint)simd * 16u;
    const bool sg_valid = sg_q0 < total_q;
    const float scale_log2 = rsqrt((float)D) * M_LOG2E_F;

    const ushort qid = lane >> 2;
    const ushort fm = (qid & 4u) | ((lane >> 1) & 3u);
    const ushort fn = ((qid & 2u) | (lane & 1u)) * 4u;

    const uint my_q[2] = { sg_q0 + (uint)fm, sg_q0 + (uint)fm + 8u };
    const bool my_live[2] = { my_q[0] < total_q, my_q[1] < total_q };
    const uint my_tok[2] = {
        my_live[0] ? my_q[0] / gqa : 0u,
        my_live[1] ? my_q[1] / gqa : 0u,
    };
    const uint my_head[2] = {
        my_live[0] ? kh * gqa + (my_q[0] % gqa) : 0u,
        my_live[1] ? kh * gqa + (my_q[1] % gqa) : 0u,
    };
    const uint my_pos[2] = { p.pos + my_tok[0], p.pos + my_tok[1] };
    const uint my_first[2] = {
        p.window != 0u && my_pos[0] + 1u > p.window ? my_pos[0] + 1u - p.window : 0u,
        p.window != 0u && my_pos[1] + 1u > p.window ? my_pos[1] + 1u - p.window : 0u,
    };
    const uint my_row[2] = { my_tok[0] * p.heads + my_head[0], my_tok[1] * p.heads + my_head[1] };
    const size_t qoff[2] = { (size_t)my_row[0] * D, (size_t)my_row[1] * D };

    for (uint idx = (uint)tid; idx < 64u * VEC8; idx += 128u) {
        const uint qr = idx / VEC8;
        const uint c8 = (idx % VEC8) * 8u;
        const uint qi = q_base + qr;
        if (qi < total_q) {
            const uint tk = qi / gqa;
            const uint h = kh * gqa + (qi % gqa);
            const size_t src = ((size_t)tk * p.heads + h) * D + c8;
            *(threadgroup bfloat4 *)(tg_q + qr * D + c8) = bfloat4(*(device const float4 *)(qbuf + src));
            *(threadgroup bfloat4 *)(tg_q + qr * D + c8 + 4u) = bfloat4(*(device const float4 *)(qbuf + src + 4u));
        } else {
            *(threadgroup uint4 *)(tg_q + qr * D + c8) = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kvs = p.kv_stride ? p.kv_stride : p.kv_heads;
    const size_t kbase = (size_t)(p.kv0 + kh) * p.cap * D;
    const size_t span = (size_t)kvs * p.cap * D;
    device const bfloat *k_head = (device const bfloat *)(kv + kbase);
    device const bfloat *v_head = (device const bfloat *)(kv + span + kbase);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, D, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto tQ = tensor(tg_q + (uint)simd * 16u * D, dextents<int32_t, 2>((int32_t)D, 16));
    auto tKV = tensor(tg_kv, dextents<int32_t, 2>((int32_t)D, (int32_t)BKV));
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    auto tV_dummy = tensor((device bfloat *)v_head, dextents<int32_t, 2>((int32_t)D, (int32_t)BKV));
    auto s_ct = qk_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tV_dummy), float>();
    auto p_dst = qk_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tV_dummy), bfloat>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<pa_t, decltype(tV_dummy), float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pa_t, decltype(tV_dummy), float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pa_t, decltype(tV_dummy), float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pa_t, decltype(tV_dummy), float>();
#pragma unroll
    for (short i = 0; i < 16; ++i) {
        o0[i] = 0.0f;
        o1[i] = 0.0f;
        if (NC > 2u) {
            o2[i] = 0.0f;
            o3[i] = 0.0f;
        }
    }
    float max_s[2] = { -INFINITY, -INFINITY };
    float sum_s[2] = { 0.0f, 0.0f };

    const uint tok_lo = q_base / gqa;
    const uint tok_hi = min(b - 1u, (q_base + 63u) / gqa);
    const uint pos_lo = p.pos + tok_lo;
    const uint group_last = p.pos + tok_hi;
    const uint group_first = p.window != 0u && pos_lo + 1u > p.window ? pos_lo + 1u - p.window : 0u;
    const uint first_hi = p.window != 0u && group_last + 1u > p.window ? group_last + 1u - p.window : 0u;
    const uint group_len = group_last - group_first + 1u;
    const uint raw_chunk = (group_len + n_splits - 1u) / n_splits;
    const uint chunk = n_splits > 1u ? ((raw_chunk + BKV - 1u) / BKV) * BKV : group_len;
    const uint s_lo = group_first + split * chunk;
    const uint s_hi = min(group_last + 1u, s_lo + chunk);

    uint cur_slot = s_lo < s_hi ? s_lo % p.cap : 0u;
    for (uint j0 = s_lo; j0 < s_hi; j0 += BKV) {
        const uint j_cnt = min(BKV, s_hi - j0);
        const bool fast_tile = (j_cnt == BKV) && (cur_slot + BKV <= p.cap);

        if (fast_tile) {
            if (sg_valid) {
                auto tK = tensor((device bfloat *)(k_head + (uint64_t)cur_slot * D),
                                 dextents<int32_t, 2>((int32_t)D, (int32_t)BKV));
                qk_op.run(tQ, tK, s_ct);
            }
        } else {
            for (uint idx = (uint)tid; idx < BKV * VEC8; idx += 128u) {
                const uint t = idx / VEC8;
                const uint c8 = (idx % VEC8) * 8u;
                if (t < j_cnt) {
                    uint slot = cur_slot + t;
                    if (slot >= p.cap) slot = p.cap >= BKV ? slot - p.cap : slot % p.cap;
                    *(threadgroup uint4 *)(tg_kv + t * D + c8) = *(device const uint4 *)(k_head + (uint64_t)slot * D + c8);
                } else {
                    *(threadgroup uint4 *)(tg_kv + t * D + c8) = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_valid) qk_op.run(tQ, tKV, s_ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = (uint)tid; idx < BKV * VEC8; idx += 128u) {
                const uint t = idx / VEC8;
                const uint c8 = (idx % VEC8) * 8u;
                if (t < j_cnt) {
                    uint slot = cur_slot + t;
                    if (slot >= p.cap) slot = p.cap >= BKV ? slot - p.cap : slot % p.cap;
                    *(threadgroup uint4 *)(tg_kv + t * D + c8) = *(device const uint4 *)(v_head + (uint64_t)slot * D + c8);
                } else {
                    *(threadgroup uint4 *)(tg_kv + t * D + c8) = uint4(0u);
                }
            }
        }

        if (sg_valid) {
            vec<float, 8> s[2];
#pragma unroll
            for (short i = 0; i < 8; ++i) {
                s[0][i] = s_ct[i] * scale_log2;
                s[1][i] = s_ct[8 + i] * scale_log2;
            }
            const bool need_mask = (j_cnt < BKV) || (j0 < first_hi) || (j0 + BKV - 1u > pos_lo);
            bool kmask[2][2][4];
            if (!need_mask) {
#pragma unroll
                for (short r = 0; r < 2; ++r) {
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            kmask[r][f][j] = my_live[r];
                            if (!my_live[r]) s[f][4 * r + j] = -INFINITY;
                        }
                    }
                }
            } else {
#pragma unroll
                for (short r = 0; r < 2; ++r) {
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            const uint t = 16u * (uint)f + (uint)fn + (uint)j;
                            const uint kj = j0 + t;
                            const bool ok = my_live[r] && t < j_cnt && kj >= my_first[r] && kj <= my_pos[r];
                            kmask[r][f][j] = ok;
                            if (!ok) s[f][4 * r + j] = -INFINITY;
                        }
                    }
                }
            }

            float factor[2] = { 1.0f, 1.0f };
#pragma unroll
            for (short r = 0; r < 2; ++r) {
                float m = -INFINITY;
#pragma unroll
                for (short f = 0; f < 2; ++f) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) m = fmax(m, s[f][4 * r + j]);
                }
                m = fmax(m, simd_shuffle_xor(m, 1));
                m = fmax(m, simd_shuffle_xor(m, 8));
                if (m > -INFINITY) {
                    const float m_new = fmax(max_s[r], m);
                    const float corr = sum_s[r] > 0.0f ? exp2(max_s[r] - m_new) : 0.0f;
                    float rs = 0.0f;
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            const float pv = kmask[r][f][j] ? exp2(s[f][4 * r + j] - m_new) : 0.0f;
                            s[f][4 * r + j] = pv;
                            rs += pv;
                        }
                    }
                    rs += simd_shuffle_xor(rs, 1);
                    rs += simd_shuffle_xor(rs, 8);
                    sum_s[r] = sum_s[r] * corr + rs;
                    max_s[r] = m_new;
                    factor[r] = corr;
                } else {
#pragma unroll
                    for (short f = 0; f < 2; ++f) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) s[f][4 * r + j] = 0.0f;
                    }
                }
            }

            if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
#pragma unroll
                for (short hh = 0; hh < 2; ++hh) {
#pragma unroll
                    for (short j = 0; j < 4; ++j) {
                        o0[8 * hh + j] *= factor[0];
                        o0[8 * hh + 4 + j] *= factor[1];
                        o1[8 * hh + j] *= factor[0];
                        o1[8 * hh + 4 + j] *= factor[1];
                        if (NC > 2u) {
                            o2[8 * hh + j] *= factor[0];
                            o2[8 * hh + 4 + j] *= factor[1];
                            o3[8 * hh + j] *= factor[0];
                            o3[8 * hh + 4 + j] *= factor[1];
                        }
                    }
                }
            }

#pragma unroll
            for (short i = 0; i < 8; ++i) {
                p_dst[i] = bfloat(s[0][i]);
                p_dst[8 + i] = bfloat(s[1][i]);
            }
            pa_ct = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(p_dst);
        }

        if (fast_tile) {
            if (sg_valid) {
                auto tV = tensor((device bfloat *)(v_head + (uint64_t)cur_slot * D),
                                 dextents<int32_t, 2>((int32_t)D, (int32_t)BKV));
                auto v0 = tV.slice(0, 0);
                auto v1 = tV.slice(32, 0);
                pv_op.run(pa_ct, v0, o0);
                pv_op.run(pa_ct, v1, o1);
                if (NC > 2u) {
                    auto v2 = tV.slice(64, 0);
                    auto v3 = tV.slice(96, 0);
                    pv_op.run(pa_ct, v2, o2);
                    pv_op.run(pa_ct, v3, o3);
                }
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_valid) {
                auto v0 = tKV.slice(0, 0);
                auto v1 = tKV.slice(32, 0);
                pv_op.run(pa_ct, v0, o0);
                pv_op.run(pa_ct, v1, o1);
                if (NC > 2u) {
                    auto v2 = tKV.slice(64, 0);
                    auto v3 = tKV.slice(96, 0);
                    pv_op.run(pa_ct, v2, o2);
                    pv_op.run(pa_ct, v3, o3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cur_slot += BKV;
        if (cur_slot >= p.cap) cur_slot = p.cap >= BKV ? cur_slot - p.cap : cur_slot % p.cap;
    }

    if (sg_valid) {
        const uint stride = D + 2u;
#pragma unroll
        for (short r = 0; r < 2; ++r) {
            if (!my_live[r]) continue;
            if (n_splits == 1u) {
                const float rr = sum_s[r] > 0.0f ? 1.0f / sum_s[r] : 0.0f;
#pragma unroll
                for (short cc = 0; cc < (short)NC; ++cc) {
                    const uint d0 = 32u * (uint)cc + (uint)fn;
                    const uint d1 = d0 + 16u;
                    float4 e0, e1;
                    if (cc == 0) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) { e0[j] = o0[4 * r + j]; e1[j] = o0[8 + 4 * r + j]; }
                    } else if (cc == 1) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) { e0[j] = o1[4 * r + j]; e1[j] = o1[8 + 4 * r + j]; }
                    } else if (cc == 2) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) { e0[j] = o2[4 * r + j]; e1[j] = o2[8 + 4 * r + j]; }
                    } else {
#pragma unroll
                        for (short j = 0; j < 4; ++j) { e0[j] = o3[4 * r + j]; e1[j] = o3[8 + 4 * r + j]; }
                    }
                    *(device float4 *)(out + qoff[r] + d0) = ergo_bf4(e0 * rr);
                    *(device float4 *)(out + qoff[r] + d1) = ergo_bf4(e1 * rr);
                }
            } else {
                device float *dst = scratch + ((size_t)my_row[r] * n_splits + split) * stride;
                if (fn == 0u) {
                    dst[0] = sum_s[r] > 0.0f ? max_s[r] * M_LN2_F : -1.0e30f;
                    dst[1] = sum_s[r];
                }
#pragma unroll
                for (short cc = 0; cc < (short)NC; ++cc) {
                    const uint d0 = 32u * (uint)cc + (uint)fn;
                    const uint d1 = d0 + 16u;
                    if (cc == 0) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            dst[2u + d0 + j] = o0[4 * r + j];
                            dst[2u + d1 + j] = o0[8 + 4 * r + j];
                        }
                    } else if (cc == 1) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            dst[2u + d0 + j] = o1[4 * r + j];
                            dst[2u + d1 + j] = o1[8 + 4 * r + j];
                        }
                    } else if (cc == 2) {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            dst[2u + d0 + j] = o2[4 * r + j];
                            dst[2u + d1 + j] = o2[8 + 4 * r + j];
                        }
                    } else {
#pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            dst[2u + d0 + j] = o3[4 * r + j];
                            dst[2u + d1 + j] = o3[8 + 4 * r + j];
                        }
                    }
                }
            }
        }
    }
}

// layer: own: NAX GQA Split-K FlashDecoding for Ergo BF16-KV ring-buffer verify attention (D=64)
kernel void kernel_ergo_attn_decode_nax_part_d64(
        constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
        device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
        device float *scratch [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
        uint3 n_groups [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat tg_q[64u * 64u];
    alignas(16) threadgroup bfloat tg_kv[32u * 64u];
    ergo_attn_decode_nax_part_body<64u>(p, out, kv, qbuf, scratch, tg_q, tg_kv, group, n_groups, tid, simd, lane);
}

// layer: own: NAX GQA Split-K FlashDecoding for Ergo BF16-KV ring-buffer verify attention (D=128)
kernel void kernel_ergo_attn_decode_nax_part_d128(
        constant ds4_ergo_metal_args &p [[buffer(0)]], device float *out [[buffer(1)]],
        device const ushort *kv [[buffer(2)]], device const float *qbuf [[buffer(3)]],
        device float *scratch [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
        uint3 n_groups [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat tg_q[64u * 128u];
    alignas(16) threadgroup bfloat tg_kv[32u * 128u];
    ergo_attn_decode_nax_part_body<128u>(p, out, kv, qbuf, scratch, tg_q, tg_kv, group, n_groups, tid, simd, lane);
}
#endif

struct ds4_ergo_attn_row_desc {
    uint64_t kv_addr;
    uint pos;
    uint cap;
    uint kv0;
    uint kv_stride;
};

struct ds4_ergo_attn_batch_args {
    uint n_rows;
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint window;
    uint split_qkv;
    float eps;
    uint pad0;
    ds4_ergo_attn_row_desc rows[16];
};

// layer: own: Multi-session Ergo Q/K norm, sliding RoPE, and BF16 KV cache store in one dispatch
kernel void kernel_ergo_prep_batch(
        constant ds4_ergo_attn_batch_args &args [[buffer(0)]],
        device float *q_out [[buffer(1)]],
        device const float *qkv_in [[buffer(2)]],
        device const float *q_norm [[buffer(3)]],
        device const float *k_norm [[buffer(4)]],
        device const float *rope_in [[buffer(5)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint r = group.y;
    const uint total_heads = args.heads + 2u * args.kv_heads;
    const uint h = group.x * 4u + simd;
    if (r >= args.n_rows || h >= total_heads) return;
    const ds4_ergo_attn_row_desc desc = args.rows[r];
    const uint d = args.head_dim;
    const bool key = h >= args.heads && h < args.heads + args.kv_heads;
    const bool value = h >= args.heads + args.kv_heads;
    const uint kh = h < args.heads ? 0u : (h - args.heads) % args.kv_heads;
    size_t src;
    if (args.split_qkv) {
        if (value) src = ((size_t)args.n_rows * (args.heads + args.kv_heads) + (size_t)r * args.kv_heads + kh) * d;
        else if (key) src = ((size_t)args.n_rows * args.heads + (size_t)r * args.kv_heads + kh) * d;
        else src = ((size_t)r * args.heads + h) * d;
    } else {
        src = ((size_t)r * total_heads + h) * d;
    }
    const uint kvs = desc.kv_stride ? desc.kv_stride : args.kv_heads;
    const size_t cached = (((size_t)value * kvs + (desc.kv0 + kh)) * desc.cap + (desc.pos % desc.cap)) * d;
    device ushort *aux16 = reinterpret_cast<device ushort *>(desc.kv_addr);
    if (value) {
        for (uint i = lane; i < d; i += 32u)
            aux16[cached + i] = ergo_f32_to_bf16(qkv_in[src + i]);
        return;
    }
    float sum = 0.0f;
    for (uint i = lane; i < d; i += 32u) {
        float a = ergo_bf(qkv_in[src + i]);
        sum += a * a;
    }
    const float inv = rsqrt(simd_sum(sum) / (float)d + args.eps);
    device const float *scale = key ? k_norm : q_norm;
    device float *qdest = q_out + ((size_t)r * args.heads + h) * d;
    for (uint i = lane; i < d / 2u; i += 32u) {
        float a = ergo_bf(ergo_bf(qkv_in[src + 2u * i]) * inv * scale[2u * i]);
        float b = ergo_bf(ergo_bf(qkv_in[src + 2u * i + 1u]) * inv * scale[2u * i + 1u]);
        float ra = a, rb = b;
        if (args.window) {
            device const float *cs = rope_in + (size_t)r * d + 2u * i;
            float c = cs[0], s = cs[1];
            ra = ergo_bf(a * c - b * s);
            rb = ergo_bf(b * c + a * s);
        }
        if (key) {
            aux16[cached + 2u * i] = (ushort)(as_type<uint>(ra) >> 16);
            aux16[cached + 2u * i + 1u] = (ushort)(as_type<uint>(rb) >> 16);
        } else {
            qdest[2u * i] = ra;
            qdest[2u * i + 1u] = rb;
        }
    }
}

template <uint D>
static inline void ergo_attn_decode_batch_gqa_part_body(
        constant ds4_ergo_attn_batch_args &args, device float *out,
        device const float *qbuf, device float *scratch,
        threadgroup bfloat *tg_k, threadgroup bfloat *tg_v,
        uint3 group, uint3 n_groups, ushort tid, ushort sg, ushort lane) {
    constexpr uint NSG = 8u;
    constexpr uint TK = 16u;
    constexpr uint NPT = D / 32u;
    constexpr uint D4 = D / 4u;
    constexpr uint ROWS_PER_STEP = 256u / D4;
    typedef vec<float, NPT> fvec;
    typedef vec<bfloat, NPT> bfvec;

    const uint r = group.x;
    if (r >= args.n_rows) return;
    const ds4_ergo_attn_row_desc desc = args.rows[r];
    const uint gqa = args.heads / args.kv_heads;
    const uint kh = group.y % args.kv_heads;
    const uint q_group = group.y / args.kv_heads;
    const uint split = group.z;
    const uint n_splits = n_groups.z;
    const uint g_local = q_group * NSG + (uint)sg;
    const bool active_q = g_local < gqa;
    const uint h = kh * gqa + min(g_local, gqa - 1u);
    const float scale_log2 = rsqrt((float)D) * M_LOG2E_F;
    const uint row = r * args.heads + h;

    fvec qv = fvec(0.0f);
    if (active_q) {
        device const fvec *qp = (device const fvec *)(qbuf + (size_t)row * D);
        qv = qp[lane] * scale_log2;
    }
    fvec acc = fvec(0.0f);
    float mt = -INFINITY;
    float lt = 0.0f;

    const uint pos = desc.pos;
    const uint first = args.window != 0u && pos + 1u > args.window ? pos + 1u - args.window : 0u;
    const uint kv_len = pos - first + 1u;
    const uint raw_chunk = (kv_len + n_splits - 1u) / n_splits;
    const uint chunk = n_splits > 1u ? ((raw_chunk + TK - 1u) / TK) * TK : kv_len;
    const uint s_lo = first + split * chunk;
    const uint s_hi = min(pos + 1u, s_lo + chunk);

    const uint kvs = desc.kv_stride ? desc.kv_stride : args.kv_heads;
    const size_t kbase = (size_t)(desc.kv0 + kh) * desc.cap * D;
    const size_t span = (size_t)kvs * desc.cap * D;
    device const ushort *kv = reinterpret_cast<device const ushort *>(desc.kv_addr);
    device const bfloat4 *k4 = (device const bfloat4 *)(kv + kbase);
    device const bfloat4 *v4 = (device const bfloat4 *)(kv + span + kbase);

    threadgroup bfloat4 *tgk4 = (threadgroup bfloat4 *)tg_k;
    threadgroup bfloat4 *tgv4 = (threadgroup bfloat4 *)tg_v;

    const uint load_row0 = (uint)tid / D4;
    const uint load_col4 = (uint)tid % D4;
    uint cur_slot = s_lo < s_hi ? s_lo % desc.cap : 0u;

    for (uint t0 = s_lo; t0 < s_hi; t0 += TK) {
        const uint tk = min(TK, s_hi - t0);
#pragma unroll
        for (uint rs = 0u; rs < TK; rs += ROWS_PER_STEP) {
            const uint k_in = rs + load_row0;
            if (k_in < tk) {
                uint slot = cur_slot + k_in;
                if (slot >= desc.cap) slot = desc.cap >= TK ? slot - desc.cap : slot % desc.cap;
                const size_t src4 = (size_t)slot * D4 + load_col4;
                const uint dst4 = k_in * D4 + load_col4;
                tgk4[dst4] = k4[src4];
                tgv4[dst4] = v4[src4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            for (uint sub = 0u; sub < tk; sub += 8u) {
                const uint st = min(8u, tk - sub);
                float sc[8];
                float tile_max = -INFINITY;
                if (st == 8u) {
#pragma unroll
                    for (uint k = 0u; k < 8u; k++) {
                        threadgroup const bfvec *kp = (threadgroup const bfvec *)(tg_k + (sub + k) * D);
                        const float s = simd_sum(dot(qv, fvec(kp[lane])));
                        sc[k] = s;
                        tile_max = max(tile_max, s);
                    }
                } else {
#pragma unroll
                    for (uint k = 0u; k < 8u; k++) {
                        if (k < st) {
                            threadgroup const bfvec *kp = (threadgroup const bfvec *)(tg_k + (sub + k) * D);
                            const float s = simd_sum(dot(qv, fvec(kp[lane])));
                            sc[k] = s;
                            tile_max = max(tile_max, s);
                        } else {
                            sc[k] = -INFINITY;
                        }
                    }
                }
                if (tile_max > -INFINITY) {
                    const float m_new = max(mt, tile_max);
                    const float corr = lt > 0.0f ? exp2(mt - m_new) : 0.0f;
                    acc *= corr;
                    lt *= corr;
                    mt = m_new;
                    if (st == 8u) {
#pragma unroll
                        for (uint k = 0u; k < 8u; k++) {
                            const float w = exp2(sc[k] - m_new);
                            lt += w;
                            threadgroup const bfvec *vp = (threadgroup const bfvec *)(tg_v + (sub + k) * D);
                            acc = fma(fvec(w), fvec(vp[lane]), acc);
                        }
                    } else {
#pragma unroll
                        for (uint k = 0u; k < 8u; k++) {
                            if (k < st) {
                                const float w = exp2(sc[k] - m_new);
                                lt += w;
                                threadgroup const bfvec *vp = (threadgroup const bfvec *)(tg_v + (sub + k) * D);
                                acc = fma(fvec(w), fvec(vp[lane]), acc);
                            }
                        }
                    }
                }
            }
        }
        cur_slot += TK;
        if (cur_slot >= desc.cap) cur_slot = desc.cap >= TK ? cur_slot - desc.cap : cur_slot % desc.cap;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        const uint stride = D + 2u;
        if (n_splits == 1u) {
            const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;
            const fvec res = acc * inv;
            if (D == 128u) {
                *(device float4 *)(out + (size_t)row * D + (uint)lane * 4u) = ergo_bf4(float4(res[0], res[1], res[2], res[3]));
            } else {
                *(device float2 *)(out + (size_t)row * D + (uint)lane * 2u) = float2(ergo_bf(res[0]), ergo_bf(res[1]));
            }
        } else {
            device float *dst = scratch + ((size_t)row * n_splits + split) * stride;
            if (lane == 0u) {
                dst[0] = lt > 0.0f ? mt * M_LN2_F : -1.0e30f;
                dst[1] = lt;
            }
#pragma unroll
            for (uint i = 0u; i < NPT; i++) dst[2u + (uint)lane * NPT + i] = acc[i];
        }
    }
}

// layer: own: Multi-session GQA Split-K FlashDecoding for Ergo BF16-KV ring-buffer attention (D=64)
kernel void kernel_ergo_attn_decode_batch_gqa_part_d64(
        constant ds4_ergo_attn_batch_args &args [[buffer(0)]], device float *out [[buffer(1)]],
        device const float *qbuf [[buffer(2)]], device float *scratch [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]], uint3 n_groups [[threadgroups_per_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat tg_k[16u * 64u];
    alignas(16) threadgroup bfloat tg_v[16u * 64u];
    ergo_attn_decode_batch_gqa_part_body<64u>(args, out, qbuf, scratch, tg_k, tg_v, group, n_groups, tid, sg, lane);
}

// layer: own: Multi-session GQA Split-K FlashDecoding for Ergo BF16-KV ring-buffer attention (D=128)
kernel void kernel_ergo_attn_decode_batch_gqa_part_d128(
        constant ds4_ergo_attn_batch_args &args [[buffer(0)]], device float *out [[buffer(1)]],
        device const float *qbuf [[buffer(2)]], device float *scratch [[buffer(3)]],
        uint3 group [[threadgroup_position_in_grid]], uint3 n_groups [[threadgroups_per_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat tg_k[16u * 128u];
    alignas(16) threadgroup bfloat tg_v[16u * 128u];
    ergo_attn_decode_batch_gqa_part_body<128u>(args, out, qbuf, scratch, tg_k, tg_v, group, n_groups, tid, sg, lane);
}

struct ds4_ergo_moe_tiles_args {
    uint n_tokens;
    uint n_slots;
    uint n_total_expert;
    uint own_first;
    uint own_count;
    uint up_row_groups;
    uint down_row_groups;
    uint pad0;
};

struct ds4_ergo_moe_mv_args {
    uint in_dim;
    uint out_rows;
    uint row_bytes;
    uint n_slots;
    uint own_first;
    uint pad0;
    uint64_t expert_bytes;
};

// layer: own: GPU active-expert tile planner for Ergo batched ReLU2 MoE indirect dispatch
kernel void kernel_ergo_moe_active_tiles(
        constant ds4_ergo_moe_tiles_args &args [[buffer(0)]],
        device const int32_t *selected [[buffer(1)]],
        device uint *packed_pairs [[buffer(2)]],
        device uint4 *tiles [[buffer(3)]],
        device uint *indirect [[buffer(4)]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint tg_cnt[512];
    threadgroup uint tg_off[512];
    threadgroup uint sg_p_sum[8];
    threadgroup uint sg_t_sum[8];
    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_cnt[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_pairs = args.n_tokens * args.n_slots;
    int32_t my_e = -1;
    uint my_pos = 0u;
    if ((uint)tid < n_pairs) {
        const int32_t e = selected[tid];
        if (e >= 0 && (uint)e >= args.own_first && (uint)e < args.own_first + args.own_count &&
            (uint)e < args.n_total_expert) {
            my_e = e;
            my_pos = atomic_fetch_add_explicit(&tg_cnt[(uint)e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e0 = 2u * (uint)tid;
    const uint e1 = e0 + 1u;
    const uint c0 = e0 < args.n_total_expert ? atomic_load_explicit(&tg_cnt[e0], memory_order_relaxed) : 0u;
    const uint c1 = e1 < args.n_total_expert ? atomic_load_explicit(&tg_cnt[e1], memory_order_relaxed) : 0u;
    const uint t0 = (c0 + 3u) >> 2;
    const uint t1 = (c1 + 3u) >> 2;
    const uint pc = c0 + c1;
    const uint tc = t0 + t1;
    const uint sg_p = simd_prefix_exclusive_sum(pc);
    const uint sg_t = simd_prefix_exclusive_sum(tc);
    if (tiisg == 31u) {
        sg_p_sum[sgitg] = sg_p + pc;
        sg_t_sum[sgitg] = sg_t + tc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        const uint vp = tiisg < 8u ? sg_p_sum[tiisg] : 0u;
        const uint vt = tiisg < 8u ? sg_t_sum[tiisg] : 0u;
        const uint sp = simd_prefix_exclusive_sum(vp);
        const uint st = simd_prefix_exclusive_sum(vt);
        if (tiisg < 8u) {
            sg_p_sum[tiisg] = sp;
            sg_t_sum[tiisg] = st;
        }
        if (tiisg == 7u) {
            const uint total_tiles = st + vt;
            indirect[0] = args.up_row_groups;
            indirect[1] = total_tiles;
            indirect[2] = 1u;
            indirect[3] = args.down_row_groups;
            indirect[4] = total_tiles;
            indirect[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_p = sg_p_sum[sgitg] + sg_p;
    const uint base_t = sg_t_sum[sgitg] + sg_t;
    if (e0 < args.n_total_expert) tg_off[e0] = base_p;
    if (e1 < args.n_total_expert) tg_off[e1] = base_p + c0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (my_e >= 0) packed_pairs[tg_off[(uint)my_e] + my_pos] = (uint)tid;
    if (c0 > 0u) {
        for (uint j = 0u, ti = 0u; j < c0; j += 4u, ti++)
            tiles[base_t + ti] = uint4(e0, base_p + j, min(4u, c0 - j), 0u);
    }
    if (c1 > 0u) {
        for (uint j = 0u, ti = 0u; j < c1; j += 4u, ti++)
            tiles[base_t + t0 + ti] = uint4(e1, base_p + c0 + j, min(4u, c1 - j), 0u);
    }
}

static inline float ergo_relu2_bf(float v) {
    float a = fmax(ergo_bf(v), 0.0f);
    return ergo_bf(a * a);
}

template <uint NJ>
static inline void ergo_iq2xxs_block_acc(threadgroup const ulong *grid, threadgroup const uchar *ksigns,
                                         device const uchar *blk, uint ib32, uint j_lane,
                                         thread const float y[NJ][8], thread float acc[NJ]) {
    const float d = (float)(*(device const half *)blk);
    device const ushort *q2 = (device const ushort *)(blk + 2) + 4u * ib32;
    const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
    const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
    const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
    threadgroup const uchar *g = (threadgroup const uchar *)(grid + ((aux_g >> (8u * j_lane)) & 0xFFu));
    const uint signs = ksigns[(aux_s >> (7u * j_lane)) & 127u];
    float w[8];
#pragma unroll
    for (uint i = 0u; i < 8u; i++) w[i] = ((signs >> i) & 1u) ? -(float)g[i] : (float)g[i];
#pragma unroll
    for (uint k = 0u; k < NJ; k++) {
        float part = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 8u; i++) part += w[i] * y[k][i];
        acc[k] += dl * part;
    }
}

template <uint NR, uint NJ, bool IS_UP>
static inline void ergo_moe_tiled_iq2xxs_pairs(
        constant ds4_ergo_moe_mv_args &args,
        threadgroup const ulong *grid, threadgroup const uchar *ksigns,
        device const char *w_base, device const float *x, device float *out,
        thread const uint *pairs, uint64_t ebase, uint r0, uint nb,
        uint ib32, uint j_lane, ushort tiisg) {
    device const float *xs[NJ];
#pragma unroll
    for (uint k = 0u; k < NJ; k++) {
        const uint64_t src_row = IS_UP ? (uint64_t)(pairs[k] / args.n_slots) : (uint64_t)pairs[k];
        xs[k] = x + src_row * args.in_dim;
    }
    float acc[NR][NJ];
#pragma unroll
    for (uint r = 0u; r < NR; r++) {
#pragma unroll
        for (uint k = 0u; k < NJ; k++) acc[r][k] = 0.0f;
    }
    for (uint ib = 0u; ib < nb; ib++) {
        const uint yo = ib * 256u + ib32 * 32u + j_lane * 8u;
        float y[NJ][8];
#pragma unroll
        for (uint k = 0u; k < NJ; k++) {
            const float4 ya = *(device const float4 *)(xs[k] + yo);
            const float4 yb = *(device const float4 *)(xs[k] + yo + 4u);
            y[k][0] = ya.x; y[k][1] = ya.y; y[k][2] = ya.z; y[k][3] = ya.w;
            y[k][4] = yb.x; y[k][5] = yb.y; y[k][6] = yb.z; y[k][7] = yb.w;
        }
#pragma unroll
        for (uint r = 0u; r < NR; r++) {
            if (r0 + r >= args.out_rows) break;
            const uint64_t off = ebase + (uint64_t)(r0 + r) * args.row_bytes + (uint64_t)ib * 66u;
            ergo_iq2xxs_block_acc<NJ>(grid, ksigns, (device const uchar *)(w_base + off), ib32, j_lane, y, acc[r]);
        }
    }
#pragma unroll
    for (uint r = 0u; r < NR; r++) {
        if (r0 + r >= args.out_rows) break;
#pragma unroll
        for (uint k = 0u; k < NJ; k++) {
            const float v = simd_sum(acc[r][k]);
            if (tiisg == 0u) out[(uint64_t)pairs[k] * args.out_rows + r0 + r] = IS_UP ? ergo_relu2_bf(v) : v;
        }
    }
}

// layer: own: Ergo active-expert tiled IQ2_XXS MoE matvec with fused BF16 ReLU2
template <uint NR, bool IS_UP>
kernel void kernel_ergo_moe_tiled_iq2xxs(
        constant ds4_ergo_moe_mv_args &args [[buffer(0)]],
        device const char *w_base [[buffer(1)]],
        device const uint *packed_pairs [[buffer(2)]],
        device const uint4 *tiles [[buffer(3)]],
        device const float *x [[buffer(4)]],
        device float *out [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup ulong grid[256];
    threadgroup uchar ksigns[128];
    for (uint i = tiitg; i < 256u; i += ntg.x) grid[i] = ds4_metal_iq2xxs_grid[i];
    for (uint i = tiitg; i < 128u; i += ntg.x) ksigns[i] = ds4_metal_ksigns_iq2xs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (r0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const uint64_t ebase = (uint64_t)(expert - args.own_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256u, ib32 = tiisg / 4u, j_lane = tiisg % 4u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    switch (count) {
    case 1u: ergo_moe_tiled_iq2xxs_pairs<NR, 1, IS_UP>(args, grid, ksigns, w_base, x, out, pairs, ebase, r0, nb, ib32, j_lane, tiisg); break;
    case 2u: ergo_moe_tiled_iq2xxs_pairs<NR, 2, IS_UP>(args, grid, ksigns, w_base, x, out, pairs, ebase, r0, nb, ib32, j_lane, tiisg); break;
    case 3u: ergo_moe_tiled_iq2xxs_pairs<NR, 3, IS_UP>(args, grid, ksigns, w_base, x, out, pairs, ebase, r0, nb, ib32, j_lane, tiisg); break;
    default: ergo_moe_tiled_iq2xxs_pairs<NR, 4, IS_UP>(args, grid, ksigns, w_base, x, out, pairs, ebase, r0, nb, ib32, j_lane, tiisg); break;
    }
}

// layer: own: Ergo active-expert tiled IQ2_XXS MoE up projection with fused BF16 ReLU2
template [[host_name("kernel_ergo_moe_tiled_up_iq2xxs")]]
kernel void kernel_ergo_moe_tiled_iq2xxs<2, true>(constant ds4_ergo_moe_mv_args &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort, ushort);
// layer: own: Ergo active-expert tiled IQ2_XXS MoE down projection
template [[host_name("kernel_ergo_moe_tiled_down_iq2xxs")]]
kernel void kernel_ergo_moe_tiled_iq2xxs<2, false>(constant ds4_ergo_moe_mv_args &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort, ushort);

template <uint NR, uint NJ, bool IS_UP>
static inline void ergo_moe_tiled_q2k_pairs(
        constant ds4_ergo_moe_mv_args &args,
        device const char *w_base, device const float *x, device float *out,
        thread const uint *pairs, uint64_t ebase, uint row0, uint nb, ushort tiisg) {
    device const float *xs[NJ];
#pragma unroll
    for (uint j = 0u; j < NJ; j++) {
        const uint64_t src_row = IS_UP ? (uint64_t)(pairs[j] / args.n_slots) : (uint64_t)pairs[j];
        xs[j] = x + src_row * args.in_dim;
    }
    const uint ix = tiisg / 8u, it = tiisg % 8u, iq = it / 4u, ir = it % 4u, is = (8u * ir) / 16u;
    float sumf[NR][NJ];
#pragma unroll
    for (uint r = 0u; r < NR; r++) {
#pragma unroll
        for (uint j = 0u; j < NJ; j++) sumf[r][j] = 0.0f;
    }
    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint y_off = ib * 256u + 128u * iq + 8u * ir;
        ushort qv[NR][4];
        uchar sv[NR][4];
        float dall[NR], dmin[NR];
#pragma unroll
        for (uint r = 0u; r < NR; r++) {
            const uint rr = min(row0 + r, args.out_rows - 1u);
            device const uchar *blk = (device const uchar *)(w_base + ebase + (uint64_t)rr * args.row_bytes + (uint64_t)ib * 84u);
            device const uchar *sc = blk + 8u * iq + is;
            device const ushort *qsp = (device const ushort *)(blk + 16u) + 16u * iq + 4u * ir;
            qv[r][0] = qsp[0]; qv[r][1] = qsp[1]; qv[r][2] = qsp[2]; qv[r][3] = qsp[3];
            sv[r][0] = sc[0]; sv[r][1] = sc[2]; sv[r][2] = sc[4]; sv[r][3] = sc[6];
            dall[r] = (float)(*(device const half *)(blk + 80u));
            dmin[r] = (float)(*(device const half *)(blk + 82u)) * 1.f / 16.f;
        }
        for (uint j = 0u; j < NJ; j++) {
            device const float *y4 = xs[j] + y_off;
            float yl[32];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short i = 0; i < 8; ++i) {
                yl[i + 0] = y4[i + 0]; sumy[0] += yl[i + 0];
                yl[i + 8] = y4[i + 32]; sumy[1] += yl[i + 8];
                yl[i + 16] = y4[i + 64]; sumy[2] += yl[i + 16];
                yl[i + 24] = y4[i + 96]; sumy[3] += yl[i + 24];
            }
            for (short r = 0; r < (short)NR; r++) {
                float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                float4 acc2 = {0.f, 0.f, 0.f, 0.f};
                for (int i = 0; i < 8; i += 2) {
                    acc1[0] += yl[i + 0] * (qv[r][i / 2] & 0x0003);
                    acc2[0] += yl[i + 1] * (qv[r][i / 2] & 0x0300);
                    acc1[1] += yl[i + 8] * (qv[r][i / 2] & 0x000c);
                    acc2[1] += yl[i + 9] * (qv[r][i / 2] & 0x0c00);
                    acc1[2] += yl[i + 16] * (qv[r][i / 2] & 0x0030);
                    acc2[2] += yl[i + 17] * (qv[r][i / 2] & 0x3000);
                    acc1[3] += yl[i + 24] * (qv[r][i / 2] & 0x00c0);
                    acc2[3] += yl[i + 25] * (qv[r][i / 2] & 0xc000);
                }
                sumf[r][j] += dall[r] * ((acc1[0] + 1.f / 256.f * acc2[0]) * (sv[r][0] & 0xF) * 1.f / 1.f +
                                         (acc1[1] + 1.f / 256.f * acc2[1]) * (sv[r][1] & 0xF) * 1.f / 4.f +
                                         (acc1[2] + 1.f / 256.f * acc2[2]) * (sv[r][2] & 0xF) * 1.f / 16.f +
                                         (acc1[3] + 1.f / 256.f * acc2[3]) * (sv[r][3] & 0xF) * 1.f / 64.f) -
                              dmin[r] * (sumy[0] * (sv[r][0] & 0xF0) + sumy[1] * (sv[r][1] & 0xF0) +
                                         sumy[2] * (sv[r][2] & 0xF0) + sumy[3] * (sv[r][3] & 0xF0));
            }
        }
    }
#pragma unroll
    for (uint r = 0u; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma unroll
        for (uint j = 0u; j < NJ; j++) {
            const float v = simd_sum(sumf[r][j]);
            if (tiisg == 0u) out[(uint64_t)pairs[j] * args.out_rows + row0 + r] = IS_UP ? ergo_relu2_bf(v) : v;
        }
    }
}

// layer: own: Ergo active-expert tiled Q2_K MoE matvec with fused BF16 ReLU2
template <uint NR, bool IS_UP>
kernel void kernel_ergo_moe_tiled_q2k(
        constant ds4_ergo_moe_mv_args &args [[buffer(0)]],
        device const char *w_base [[buffer(1)]],
        device const uint *packed_pairs [[buffer(2)]],
        device const uint4 *tiles [[buffer(3)]],
        device const float *x [[buffer(4)]],
        device float *out [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const uint64_t ebase = (uint64_t)(expert - args.own_first) * args.expert_bytes;
    const uint nb = args.in_dim / 256u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    switch (count) {
    case 1u: ergo_moe_tiled_q2k_pairs<NR, 1, IS_UP>(args, w_base, x, out, pairs, ebase, row0, nb, tiisg); break;
    case 2u: ergo_moe_tiled_q2k_pairs<NR, 2, IS_UP>(args, w_base, x, out, pairs, ebase, row0, nb, tiisg); break;
    case 3u: ergo_moe_tiled_q2k_pairs<NR, 3, IS_UP>(args, w_base, x, out, pairs, ebase, row0, nb, tiisg); break;
    default: ergo_moe_tiled_q2k_pairs<NR, 4, IS_UP>(args, w_base, x, out, pairs, ebase, row0, nb, tiisg); break;
    }
}

// layer: own: Ergo active-expert tiled Q2_K MoE up projection with fused BF16 ReLU2
template [[host_name("kernel_ergo_moe_tiled_up_q2k")]]
kernel void kernel_ergo_moe_tiled_q2k<2, true>(constant ds4_ergo_moe_mv_args &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);
// layer: own: Ergo active-expert tiled Q2_K MoE down projection
template [[host_name("kernel_ergo_moe_tiled_down_q2k")]]
kernel void kernel_ergo_moe_tiled_q2k<2, false>(constant ds4_ergo_moe_mv_args &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);

template <uint NR, uint NJ, bool IS_UP>
static inline void ergo_moe_tiled_mxfp4_pairs(
        constant ds4_ergo_moe_mv_args &args,
        threadgroup const float *lut,
        device const char *w_base, device const float *x, device float *out,
        thread const uint *pairs, uint64_t ebase, uint row0, uint nb,
        uint ix, uint it, ushort tiisg) {
    device const float *xs[NJ];
#pragma unroll
    for (uint j = 0u; j < NJ; j++) {
        const uint64_t src_row = IS_UP ? (uint64_t)(pairs[j] / args.n_slots) : (uint64_t)pairs[j];
        xs[j] = x + src_row * args.in_dim + ix * 32u + it * 8u;
    }
    float sumf[NR][NJ];
#pragma unroll
    for (uint r = 0u; r < NR; r++) {
#pragma unroll
        for (uint j = 0u; j < NJ; j++) sumf[r][j] = 0.0f;
    }
    for (uint ib = ix; ib < nb; ib += 16u) {
#pragma unroll
        for (uint r = 0u; r < NR; r++) {
            if (row0 + r >= args.out_rows) break;
            device const uchar *blk = (device const uchar *)(w_base + ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 17u);
            const float e = ds4_metal_e8m0_to_f32(blk[0]);
            device const uchar *q = blk + 1u + 8u * it;
            const float4 w0 = float4(lut[q[0] & 15u], lut[q[1] & 15u], lut[q[2] & 15u], lut[q[3] & 15u]) * e;
            const float4 w1 = float4(lut[q[0] >> 4u], lut[q[1] >> 4u], lut[q[2] >> 4u], lut[q[3] >> 4u]) * e;
            const float4 w2 = float4(lut[q[4] & 15u], lut[q[5] & 15u], lut[q[6] & 15u], lut[q[7] & 15u]) * e;
            const float4 w3 = float4(lut[q[4] >> 4u], lut[q[5] >> 4u], lut[q[6] >> 4u], lut[q[7] >> 4u]) * e;
#pragma unroll
            for (uint j = 0u; j < NJ; j++) {
                device const float4 *y4 = (device const float4 *)xs[j];
                sumf[r][j] += dot(y4[0], w0) + dot(y4[4], w1) + dot(y4[1], w2) + dot(y4[5], w3);
            }
        }
#pragma unroll
        for (uint j = 0u; j < NJ; j++) xs[j] += 16u * 32u;
    }
#pragma unroll
    for (uint r = 0u; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma unroll
        for (uint j = 0u; j < NJ; j++) {
            const float v = simd_sum(sumf[r][j]);
            if (tiisg == 0u) out[(uint64_t)pairs[j] * args.out_rows + row0 + r] = IS_UP ? ergo_relu2_bf(v) : v;
        }
    }
}

// layer: own: Ergo active-expert tiled MXFP4 MoE matvec with fused BF16 ReLU2
template <uint NR, bool IS_UP>
kernel void kernel_ergo_moe_tiled_mxfp4(
        constant ds4_ergo_moe_mv_args &args [[buffer(0)]],
        device const char *w_base [[buffer(1)]],
        device const uint *packed_pairs [[buffer(2)]],
        device const uint4 *tiles [[buffer(3)]],
        device const float *x [[buffer(4)]],
        device float *out [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float lut[16];
    if (sgitg == 0u && tiisg < 16u) lut[tiisg] = ds4_metal_mxfp4_values[tiisg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows) return;
    const uint4 tile = tiles[tgpig.y];
    const uint expert = tile.x, p_start = tile.y, count = tile.z;
    const uint64_t ebase = (uint64_t)(expert - args.own_first) * args.expert_bytes;
    const uint ix = tiisg >> 1u, it = tiisg & 1u, nb = args.in_dim / 32u;
    uint pairs[4];
    for (uint j = 0u; j < count; j++) pairs[j] = packed_pairs[p_start + j];
    switch (count) {
    case 1u: ergo_moe_tiled_mxfp4_pairs<NR, 1, IS_UP>(args, lut, w_base, x, out, pairs, ebase, row0, nb, ix, it, tiisg); break;
    case 2u: ergo_moe_tiled_mxfp4_pairs<NR, 2, IS_UP>(args, lut, w_base, x, out, pairs, ebase, row0, nb, ix, it, tiisg); break;
    case 3u: ergo_moe_tiled_mxfp4_pairs<NR, 3, IS_UP>(args, lut, w_base, x, out, pairs, ebase, row0, nb, ix, it, tiisg); break;
    default: ergo_moe_tiled_mxfp4_pairs<NR, 4, IS_UP>(args, lut, w_base, x, out, pairs, ebase, row0, nb, ix, it, tiisg); break;
    }
}

// layer: own: Ergo active-expert tiled MXFP4 MoE up projection with fused BF16 ReLU2
template [[host_name("kernel_ergo_moe_tiled_up_mxfp4")]]
kernel void kernel_ergo_moe_tiled_mxfp4<4, true>(constant ds4_ergo_moe_mv_args &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);
// layer: own: Ergo active-expert tiled MXFP4 MoE down projection
template [[host_name("kernel_ergo_moe_tiled_down_mxfp4")]]
kernel void kernel_ergo_moe_tiled_mxfp4<4, false>(constant ds4_ergo_moe_mv_args &,
        device const char *, device const uint *, device const uint4 *,
        device const float *, device float *, uint3, ushort3, ushort, ushort);

struct ds4_ergo_bf16_mv_args {
    uint full_in_dim;
    uint k_off;
    uint width;
    uint rows;
    uint out_stride;
    uint out_col0;
    uint pad0;
    uint pad1;
};

struct ds4_ergo_bf16_qkv_args {
    uint in_dim;
    uint q_rows;
    uint kv_rows;
    uint pad0;
};

// layer: own: Ergo zero-barrier 2-row BF16 wide matvec with K-slice and output-column offset
template <uint T>
kernel void kernel_ergo_bf16_mv_wide(
        constant ds4_ergo_bf16_mv_args &args [[buffer(0)]],
        device const bfloat *weights [[buffer(1)]],
        device const float *x [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint tgx [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgx * 4u + (uint)sg) * 2u;
    if (row0 >= args.rows) return;
    const uint width = args.width;
    const uint full_in = args.full_in_dim;
    const bool r1_ok = row0 + 1u < args.rows;
    device const bfloat *w0 = weights + (ulong)row0 * full_in + args.k_off;
    device const bfloat *w1 = r1_ok ? weights + (ulong)(row0 + 1u) * full_in + args.k_off : w0;
    device const float *xp[T];
#pragma unroll
    for (uint t = 0u; t < T; t++) xp[t] = x + (ulong)t * width;
    float acc0[T], acc1[T];
#pragma unroll
    for (uint t = 0u; t < T; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    if (r1_ok) {
        for (uint k = (uint)lane * 8u; k < width; k += 256u) {
            device const bfloat4 *wp0 = (device const bfloat4 *)(w0 + k);
            device const bfloat4 *wp1 = (device const bfloat4 *)(w1 + k);
            const float4 wa0 = float4(wp0[0]), wb0 = float4(wp0[1]);
            const float4 wa1 = float4(wp1[0]), wb1 = float4(wp1[1]);
#pragma unroll
            for (uint t = 0u; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(xp[t] + k);
                const float4 xa = x4[0], xb = x4[1];
                acc0[t] += dot(wa0, xa) + dot(wb0, xb);
                acc1[t] += dot(wa1, xa) + dot(wb1, xb);
            }
        }
#pragma unroll
        for (uint t = 0u; t < T; t++) {
            const float s0 = simd_sum(acc0[t]);
            const float s1 = simd_sum(acc1[t]);
            if (lane == 0u) {
                const ulong o = (ulong)t * args.out_stride + args.out_col0 + row0;
                out[o] = s0;
                out[o + 1u] = s1;
            }
        }
    } else {
        for (uint k = (uint)lane * 8u; k < width; k += 256u) {
            device const bfloat4 *wp0 = (device const bfloat4 *)(w0 + k);
            const float4 wa0 = float4(wp0[0]), wb0 = float4(wp0[1]);
#pragma unroll
            for (uint t = 0u; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(xp[t] + k);
                acc0[t] += dot(wa0, x4[0]) + dot(wb0, x4[1]);
            }
        }
#pragma unroll
        for (uint t = 0u; t < T; t++) {
            const float s0 = simd_sum(acc0[t]);
            if (lane == 0u) out[(ulong)t * args.out_stride + args.out_col0 + row0] = s0;
        }
    }
}

#define ERGO_BF16_MV_WIDE_INSTANCE(T_) \
template [[host_name("kernel_ergo_bf16_mv_wide_t" #T_)]] \
kernel void kernel_ergo_bf16_mv_wide<T_>(constant ds4_ergo_bf16_mv_args &, \
        device const bfloat *, device const float *, device float *, uint, ushort, ushort);
// layer: own: Ergo zero-barrier 2-row BF16 wide matvec supporting K-slices for B=2..8
ERGO_BF16_MV_WIDE_INSTANCE(2) ERGO_BF16_MV_WIDE_INSTANCE(3)
ERGO_BF16_MV_WIDE_INSTANCE(4) ERGO_BF16_MV_WIDE_INSTANCE(5)
ERGO_BF16_MV_WIDE_INSTANCE(6) ERGO_BF16_MV_WIDE_INSTANCE(7)
ERGO_BF16_MV_WIDE_INSTANCE(8)
#undef ERGO_BF16_MV_WIDE_INSTANCE

// layer: own: Ergo 1-dispatch zero-barrier 3-span TP sharded BF16 QKV projection
template <uint T>
kernel void kernel_ergo_bf16_mv_qkv(
        constant ds4_ergo_bf16_qkv_args &args [[buffer(0)]],
        device const bfloat *w_q [[buffer(1)]],
        device const bfloat *w_k [[buffer(2)]],
        device const bfloat *w_v [[buffer(3)]],
        device const float *x [[buffer(4)]],
        device float *out [[buffer(5)]],
        uint tgx [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint total_rows = args.q_rows + 2u * args.kv_rows;
    const uint vrow0 = (tgx * 4u + (uint)sg) * 2u;
    if (vrow0 >= total_rows) return;
    const uint in_dim = args.in_dim;
    const bool r1_ok = vrow0 + 1u < total_rows;
    device const bfloat *wp[2] = { w_q, w_q };
    ulong out_base[2] = { 0ul, 0ul };
    uint out_stride[2] = { 0u, 0u };
    uint out_col[2] = { 0u, 0u };
#pragma unroll
    for (uint rr = 0u; rr < 2u; rr++) {
        const uint vr = vrow0 + rr;
        if (vr < args.q_rows) {
            wp[rr] = w_q + (ulong)vr * in_dim;
            out_base[rr] = 0ul;
            out_stride[rr] = args.q_rows;
            out_col[rr] = vr;
        } else if (vr < args.q_rows + args.kv_rows) {
            const uint lr = vr - args.q_rows;
            wp[rr] = w_k + (ulong)lr * in_dim;
            out_base[rr] = (ulong)T * args.q_rows;
            out_stride[rr] = args.kv_rows;
            out_col[rr] = lr;
        } else if (vr < total_rows) {
            const uint lr = vr - args.q_rows - args.kv_rows;
            wp[rr] = w_v + (ulong)lr * in_dim;
            out_base[rr] = (ulong)T * (args.q_rows + args.kv_rows);
            out_stride[rr] = args.kv_rows;
            out_col[rr] = lr;
        }
    }
    device const bfloat *w0 = wp[0];
    device const bfloat *w1 = r1_ok ? wp[1] : w0;
    device const float *xp[T];
#pragma unroll
    for (uint t = 0u; t < T; t++) xp[t] = x + (ulong)t * in_dim;
    float acc0[T], acc1[T];
#pragma unroll
    for (uint t = 0u; t < T; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    if (r1_ok) {
        for (uint k = (uint)lane * 8u; k < in_dim; k += 256u) {
            device const bfloat4 *wp0 = (device const bfloat4 *)(w0 + k);
            device const bfloat4 *wp1 = (device const bfloat4 *)(w1 + k);
            const float4 wa0 = float4(wp0[0]), wb0 = float4(wp0[1]);
            const float4 wa1 = float4(wp1[0]), wb1 = float4(wp1[1]);
#pragma unroll
            for (uint t = 0u; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(xp[t] + k);
                const float4 xa = x4[0], xb = x4[1];
                acc0[t] += dot(wa0, xa) + dot(wb0, xb);
                acc1[t] += dot(wa1, xa) + dot(wb1, xb);
            }
        }
#pragma unroll
        for (uint t = 0u; t < T; t++) {
            const float s0 = simd_sum(acc0[t]);
            const float s1 = simd_sum(acc1[t]);
            if (lane == 0u) {
                out[out_base[0] + (ulong)t * out_stride[0] + out_col[0]] = s0;
                out[out_base[1] + (ulong)t * out_stride[1] + out_col[1]] = s1;
            }
        }
    } else {
        for (uint k = (uint)lane * 8u; k < in_dim; k += 256u) {
            device const bfloat4 *wp0 = (device const bfloat4 *)(w0 + k);
            const float4 wa0 = float4(wp0[0]), wb0 = float4(wp0[1]);
#pragma unroll
            for (uint t = 0u; t < T; t++) {
                device const float4 *x4 = (device const float4 *)(xp[t] + k);
                acc0[t] += dot(wa0, x4[0]) + dot(wb0, x4[1]);
            }
        }
#pragma unroll
        for (uint t = 0u; t < T; t++) {
            const float s0 = simd_sum(acc0[t]);
            if (lane == 0u) out[out_base[0] + (ulong)t * out_stride[0] + out_col[0]] = s0;
        }
    }
}

#define ERGO_BF16_MV_QKV_INSTANCE(T_) \
template [[host_name("kernel_ergo_bf16_mv_qkv_t" #T_)]] \
kernel void kernel_ergo_bf16_mv_qkv<T_>(constant ds4_ergo_bf16_qkv_args &, \
        device const bfloat *, device const bfloat *, device const bfloat *, \
        device const float *, device float *, uint, ushort, ushort);
// layer: own: Ergo single-dispatch zero-barrier TP-sliced BF16 QKV projection for B=1..8
ERGO_BF16_MV_QKV_INSTANCE(1) ERGO_BF16_MV_QKV_INSTANCE(2)
ERGO_BF16_MV_QKV_INSTANCE(3) ERGO_BF16_MV_QKV_INSTANCE(4)
ERGO_BF16_MV_QKV_INSTANCE(5) ERGO_BF16_MV_QKV_INSTANCE(6)
ERGO_BF16_MV_QKV_INSTANCE(7) ERGO_BF16_MV_QKV_INSTANCE(8)
#undef ERGO_BF16_MV_QKV_INSTANCE

// layer: own: Ergo zero-barrier 1-row BF16 wide matvec with K-slice and output-column offset for B=9..16
template <uint T>
kernel void kernel_ergo_bf16_mv_wide1(
        constant ds4_ergo_bf16_mv_args &args [[buffer(0)]],
        device const bfloat *weights [[buffer(1)]],
        device const float *x [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint tgx [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgx * 4u + (uint)sg;
    if (row >= args.rows) return;
    const uint width = args.width;
    device const bfloat *w0 = weights + (ulong)row * args.full_in_dim + args.k_off;
    float acc[T];
#pragma unroll
    for (uint t = 0u; t < T; t++) acc[t] = 0.0f;

    for (uint k = (uint)lane * 8u; k < width; k += 256u) {
        device const bfloat4 *wp = (device const bfloat4 *)(w0 + k);
        const float4 wa = float4(wp[0]), wb = float4(wp[1]);
        device const float *xt = x + k;
#pragma unroll
        for (uint t = 0u; t < T; t++) {
            device const float4 *x4 = (device const float4 *)xt;
            acc[t] += dot(wa, x4[0]) + dot(wb, x4[1]);
            xt += width;
        }
    }
#pragma unroll
    for (uint t = 0u; t < T; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) out[(ulong)t * args.out_stride + args.out_col0 + row] = s;
    }
}

#define ERGO_BF16_MV_WIDE1_INSTANCE(T_) \
template [[host_name("kernel_ergo_bf16_mv_wide1_t" #T_)]] \
kernel void kernel_ergo_bf16_mv_wide1<T_>(constant ds4_ergo_bf16_mv_args &, \
        device const bfloat *, device const float *, device float *, uint, ushort, ushort);
// layer: own: Ergo zero-barrier 1-row BF16 wide matvec supporting K-slices for B=9..16
ERGO_BF16_MV_WIDE1_INSTANCE(9) ERGO_BF16_MV_WIDE1_INSTANCE(10)
ERGO_BF16_MV_WIDE1_INSTANCE(11) ERGO_BF16_MV_WIDE1_INSTANCE(12)
ERGO_BF16_MV_WIDE1_INSTANCE(13) ERGO_BF16_MV_WIDE1_INSTANCE(14)
ERGO_BF16_MV_WIDE1_INSTANCE(15) ERGO_BF16_MV_WIDE1_INSTANCE(16)
#undef ERGO_BF16_MV_WIDE1_INSTANCE

// layer: own: Ergo 1-dispatch zero-barrier 1-row 3-span TP sharded BF16 QKV projection for B=9..16
template <uint T>
kernel void kernel_ergo_bf16_mv_qkv1(
        constant ds4_ergo_bf16_qkv_args &args [[buffer(0)]],
        device const bfloat *w_q [[buffer(1)]],
        device const bfloat *w_k [[buffer(2)]],
        device const bfloat *w_v [[buffer(3)]],
        device const float *x [[buffer(4)]],
        device float *out [[buffer(5)]],
        uint tgx [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint total_rows = args.q_rows + 2u * args.kv_rows;
    const uint vr = tgx * 4u + (uint)sg;
    if (vr >= total_rows) return;
    const uint in_dim = args.in_dim;
    device const bfloat *w0;
    ulong out_base;
    uint out_stride;
    uint out_col;
    if (vr < args.q_rows) {
        w0 = w_q + (ulong)vr * in_dim;
        out_base = 0ul;
        out_stride = args.q_rows;
        out_col = vr;
    } else if (vr < args.q_rows + args.kv_rows) {
        const uint lr = vr - args.q_rows;
        w0 = w_k + (ulong)lr * in_dim;
        out_base = (ulong)T * args.q_rows;
        out_stride = args.kv_rows;
        out_col = lr;
    } else {
        const uint lr = vr - args.q_rows - args.kv_rows;
        w0 = w_v + (ulong)lr * in_dim;
        out_base = (ulong)T * (args.q_rows + args.kv_rows);
        out_stride = args.kv_rows;
        out_col = lr;
    }
    float acc[T];
#pragma unroll
    for (uint t = 0u; t < T; t++) acc[t] = 0.0f;

    for (uint k = (uint)lane * 8u; k < in_dim; k += 256u) {
        device const bfloat4 *wp = (device const bfloat4 *)(w0 + k);
        const float4 wa = float4(wp[0]), wb = float4(wp[1]);
        device const float *xt = x + k;
#pragma unroll
        for (uint t = 0u; t < T; t++) {
            device const float4 *x4 = (device const float4 *)xt;
            acc[t] += dot(wa, x4[0]) + dot(wb, x4[1]);
            xt += in_dim;
        }
    }
#pragma unroll
    for (uint t = 0u; t < T; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) out[out_base + (ulong)t * out_stride + out_col] = s;
    }
}

#define ERGO_BF16_MV_QKV1_INSTANCE(T_) \
template [[host_name("kernel_ergo_bf16_mv_qkv1_t" #T_)]] \
kernel void kernel_ergo_bf16_mv_qkv1<T_>(constant ds4_ergo_bf16_qkv_args &, \
        device const bfloat *, device const bfloat *, device const bfloat *, \
        device const float *, device float *, uint, ushort, ushort);
// layer: own: Ergo single-dispatch zero-barrier TP-sliced BF16 QKV projection for B=9..16
ERGO_BF16_MV_QKV1_INSTANCE(9) ERGO_BF16_MV_QKV1_INSTANCE(10)
ERGO_BF16_MV_QKV1_INSTANCE(11) ERGO_BF16_MV_QKV1_INSTANCE(12)
ERGO_BF16_MV_QKV1_INSTANCE(13) ERGO_BF16_MV_QKV1_INSTANCE(14)
ERGO_BF16_MV_QKV1_INSTANCE(15) ERGO_BF16_MV_QKV1_INSTANCE(16)
#undef ERGO_BF16_MV_QKV1_INSTANCE

// layer: own: Ergo Metal 3 simdgroup_float8x8 Q8_0 matmul with bfloat activations and exact Q8_0 float scales for ReLU2 range safety
template <uint BM, bool SPLIT>
kernel void kernel_ergo_q8_0_bf16_m3_t(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        constant int      & k_part,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint BKP = 36u;
    constexpr uint SM = 32u;
    constexpr uint SN = BM == 64u ? 32u : 16u;
    constexpr uint MT = SM / 8u;
    constexpr uint NT_SG = SN / 8u;
    alignas(16) threadgroup float Ws[BN * BKP];
    alignas(16) threadgroup float Xs[BM * BKP];

    const int im = SPLIT ? 0 : (int)tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;
    const uint r1 = tgpig.x * BM;
    const uint r0 = tgpig.y * BN;
    const uint ntok = (uint)args.ne1;
    if (r1 >= ntok) return;
    const uint n_tile = min(BM, ntok - r1);
    const uint k0 = SPLIT ? tgpig.z * (uint)k_part : 0u;
    const uint k1 = SPLIT ? k0 + (uint)k_part : (uint)args.ne00;
    const uint64_t offset0 = (uint64_t)(i12 / args.r2) * args.nb02 + (uint64_t)(i13 / args.r3) * args.nb03;
    device const char *wrow = srcA + offset0 + args.nb01 * (uint64_t)r0;
    const uint ldx = (uint)(args.nb11 / sizeof(bfloat));
    device const bfloat *xb = (device const bfloat *)(srcB + args.nb12 * (uint64_t)i12 + args.nb13 * (uint64_t)i13);

    const uint wrow_i = (uint)tiitg >> 1u;
    const uint whalf = (uint)tiitg & 1u;
    device const block_q8_0 *wr = (device const block_q8_0 *)(wrow + args.nb01 * (uint64_t)wrow_i);

    const uint xlrow = (uint)tiitg >> 2u;
    const uint xc8 = ((uint)tiitg & 3u) * 8u;
    const bool x0_valid = r1 + xlrow < ntok;
    const bool x1_valid = BM == 64u && (r1 + xlrow + 32u < ntok);
    device const bfloat *xr0 = xb + (uint64_t)min(r1 + xlrow, ntok - 1u) * ldx;
    device const bfloat *xr1 = xb + (uint64_t)min(r1 + xlrow + 32u, ntok - 1u) * ldx;

    const uint tm = BM == 64u ? ((uint)sgitg >> 1u) * 32u : 0u;
    const uint tn = BM == 64u ? ((uint)sgitg & 1u) * 32u : (uint)sgitg * 16u;
    const uint sg_rows = n_tile > tm ? min(SM, n_tile - tm) : 0u;
    const uint m_tiles = (sg_rows + 7u) >> 3u;

    simdgroup_float8x8 acc[MT][NT_SG];
    FOR_UNROLL (uint m = 0; m < MT; m++) {
        FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
            acc[m][n] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    float wd = 0.0f;
    ushort wq[8];
    {
        device const block_q8_0 *blk = wr + (k0 >> 5u);
        wd = (float)blk->d;
        device const ushort *qp = (device const ushort *)(blk->qs + 16u * whalf);
        FOR_UNROLL (uint i = 0; i < 8u; i++) wq[i] = qp[i];
    }
    bfloat4 x0a = x0_valid ? *(device const bfloat4 *)(xr0 + k0 + xc8) : bfloat4(0);
    bfloat4 x0b = x0_valid ? *(device const bfloat4 *)(xr0 + k0 + xc8 + 4u) : bfloat4(0);
    bfloat4 x1a = bfloat4(0), x1b = bfloat4(0);
    if constexpr (BM == 64u) {
        if (x1_valid) {
            x1a = *(device const bfloat4 *)(xr1 + k0 + xc8);
            x1b = *(device const bfloat4 *)(xr1 + k0 + xc8 + 4u);
        }
    }
    {
        threadgroup float4 *wdst = (threadgroup float4 *)(Ws + wrow_i * BKP + whalf * 16u);
        FOR_UNROLL (uint i = 0; i < 4u; i++) {
            const ushort a = wq[i * 2u], b = wq[i * 2u + 1u];
            wdst[i] = float4((float)(int8_t)(a & 0xFFu) * wd,
                             (float)(int8_t)(a >> 8u) * wd,
                             (float)(int8_t)(b & 0xFFu) * wd,
                             (float)(int8_t)(b >> 8u) * wd);
        }
    }
    *(threadgroup float4 *)(Xs + xlrow * BKP + xc8) = float4(x0a);
    *(threadgroup float4 *)(Xs + xlrow * BKP + xc8 + 4u) = float4(x0b);
    if constexpr (BM == 64u) {
        *(threadgroup float4 *)(Xs + (xlrow + 32u) * BKP + xc8) = float4(x1a);
        *(threadgroup float4 *)(Xs + (xlrow + 32u) * BKP + xc8 + 4u) = float4(x1b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = k0; k < k1; k += BK) {
        const bool more = k + BK < k1;
        if (more) {
            const uint kn = k + BK;
            device const block_q8_0 *blk = wr + (kn >> 5u);
            wd = (float)blk->d;
            device const ushort *qp = (device const ushort *)(blk->qs + 16u * whalf);
            FOR_UNROLL (uint i = 0; i < 8u; i++) wq[i] = qp[i];
            x0a = x0_valid ? *(device const bfloat4 *)(xr0 + kn + xc8) : bfloat4(0);
            x0b = x0_valid ? *(device const bfloat4 *)(xr0 + kn + xc8 + 4u) : bfloat4(0);
            if constexpr (BM == 64u) {
                x1a = x1_valid ? *(device const bfloat4 *)(xr1 + kn + xc8) : bfloat4(0);
                x1b = x1_valid ? *(device const bfloat4 *)(xr1 + kn + xc8 + 4u) : bfloat4(0);
            }
        }
        if (m_tiles > 0u) {
            FOR_UNROLL (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_float8x8 mb[NT_SG];
                FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
                    simdgroup_load(mb[n], Ws + (tn + n * 8u) * BKP + kk, BKP, ulong2(0, 0), true);
                }
                FOR_UNROLL (uint m = 0; m < MT; m++) {
                    if (m < m_tiles) {
                        simdgroup_float8x8 ma;
                        simdgroup_load(ma, Xs + (tm + m * 8u) * BKP + kk, BKP, ulong2(0, 0), false);
                        FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
                            simdgroup_multiply_accumulate(acc[m][n], ma, mb[n], acc[m][n]);
                        }
                    }
                }
            }
        }
        if (more) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float4 *wdst = (threadgroup float4 *)(Ws + wrow_i * BKP + whalf * 16u);
            FOR_UNROLL (uint i = 0; i < 4u; i++) {
                const ushort a = wq[i * 2u], b = wq[i * 2u + 1u];
                wdst[i] = float4((float)(int8_t)(a & 0xFFu) * wd,
                                 (float)(int8_t)(a >> 8u) * wd,
                                 (float)(int8_t)(b & 0xFFu) * wd,
                                 (float)(int8_t)(b >> 8u) * wd);
            }
            *(threadgroup float4 *)(Xs + xlrow * BKP + xc8) = float4(x0a);
            *(threadgroup float4 *)(Xs + xlrow * BKP + xc8 + 4u) = float4(x0b);
            if constexpr (BM == 64u) {
                *(threadgroup float4 *)(Xs + (xlrow + 32u) * BKP + xc8) = float4(x1a);
                *(threadgroup float4 *)(Xs + (xlrow + 32u) * BKP + xc8 + 4u) = float4(x1b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint M = (uint)args.ne0;
    device float *dst_batch;
    uint64_t ldd;
    if (SPLIT) {
        dst_batch = (device float *)dst + (uint64_t)tgpig.z * (uint64_t)ntok * M;
        ldd = (uint64_t)M;
    } else {
        dst_batch = args.dst_nb1
            ? (device float *)dst + (uint64_t)im * args.dst_nb2
            : (device float *)dst + (uint64_t)im * ntok * M;
        ldd = args.dst_nb1 ? args.dst_nb1 : (uint64_t)M;
    }

    if (r1 + BM <= ntok) {
        FOR_UNROLL (uint m = 0; m < MT; m++) {
            FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
                simdgroup_store(acc[m][n],
                                dst_batch + (uint64_t)(r1 + tm + m * 8u) * ldd + r0 + tn + n * 8u,
                                ldd, ulong2(0, 0), false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *Cs = Xs + (uint)sgitg * (8u * SN);
        FOR_UNROLL (uint m = 0; m < MT; m++) {
            if (m < m_tiles) {
                const uint row_m = r1 + tm + m * 8u;
                FOR_UNROLL (uint n = 0; n < NT_SG; n++) {
                    simdgroup_store(acc[m][n], Cs + n * 8u, SN, ulong2(0, 0), false);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint live = min(8u, ntok - row_m);
                for (uint idx = lane; idx < live * SN; idx += 32u) {
                    const uint rr = idx / SN, cc = idx % SN;
                    dst_batch[(uint64_t)(row_m + rr) * ldd + r0 + tn + cc] = Cs[rr * SN + cc];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

typedef decltype(kernel_ergo_q8_0_bf16_m3_t<32u, false>) ergo_q8_0_bf16_m3_fn_t;
// layer: own: Ergo Metal 3 simdgroup_float8x8 Q8_0 matmul (BM=32) with bfloat activations for ReLU2 range safety
template [[host_name("kernel_ergo_q8_0_bf16_m3_bm32")]] kernel ergo_q8_0_bf16_m3_fn_t kernel_ergo_q8_0_bf16_m3_t<32u, false>;
// layer: own: Ergo Metal 3 split-K simdgroup_float8x8 Q8_0 matmul (BM=32) with bfloat activations for ReLU2 range safety
template [[host_name("kernel_ergo_q8_0_bf16_m3_split_bm32")]] kernel ergo_q8_0_bf16_m3_fn_t kernel_ergo_q8_0_bf16_m3_t<32u, true>;
// layer: own: Ergo Metal 3 simdgroup_float8x8 Q8_0 matmul (BM=64) with bfloat activations for ReLU2 range safety
template [[host_name("kernel_ergo_q8_0_bf16_m3_bm64")]] kernel ergo_q8_0_bf16_m3_fn_t kernel_ergo_q8_0_bf16_m3_t<64u, false>;
// layer: own: Ergo Metal 3 split-K simdgroup_float8x8 Q8_0 matmul (BM=64) with bfloat activations for ReLU2 range safety
template [[host_name("kernel_ergo_q8_0_bf16_m3_split_bm64")]] kernel ergo_q8_0_bf16_m3_fn_t kernel_ergo_q8_0_bf16_m3_t<64u, true>;

// layer: own: Ergo resident F32 token embedding gather from zero-copy mmap table
kernel void kernel_ergo_embed_f32(
        device float *out [[buffer(0)]],
        device const int *tokens [[buffer(1)]],
        device const float *table [[buffer(2)]],
        constant uint4 &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint n_vocab = p.x;
    const uint n_tokens = p.y;
    const uint n_embd = p.z;
    const uint row = gid.y;
    const uint col4 = gid.x * 4u;
    if (row >= n_tokens || col4 >= n_embd) return;
    const int tok = tokens[row];
    const bool valid = tok >= 0 && (uint)tok < n_vocab;
    const size_t dst = (size_t)row * n_embd + col4;
    if (col4 + 4u <= n_embd && (n_embd & 3u) == 0u) {
        *(device float4 *)(out + dst) = valid
            ? *(device const float4 *)(table + (size_t)(uint)tok * n_embd + col4)
            : float4(0.0f);
    } else {
        for (uint j = 0u; j < 4u && col4 + j < n_embd; j++) {
            out[dst + j] = valid ? table[(size_t)(uint)tok * n_embd + col4 + j] : 0.0f;
        }
    }
}
