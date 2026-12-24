#define FC_UNARY 1200

#define OP_UNARY_NUM_SCALE      10
#define OP_UNARY_NUM_FILL       11
#define OP_UNARY_NUM_CLAMP      12
#define OP_UNARY_NUM_SQR        13
#define OP_UNARY_NUM_SQRT       14
#define OP_UNARY_NUM_SIN        15
#define OP_UNARY_NUM_COS        16
#define OP_UNARY_NUM_LOG        17
#define OP_UNARY_NUM_LEAKY_RELU 18

#define OP_UNARY_NUM_TANH        100
#define OP_UNARY_NUM_RELU        101
#define OP_UNARY_NUM_SIGMOID     102
#define OP_UNARY_NUM_GELU        103
#define OP_UNARY_NUM_GELU_ERF    104
#define OP_UNARY_NUM_GELU_QUICK  105
#define OP_UNARY_NUM_SILU        106
#define OP_UNARY_NUM_ELU         107
#define OP_UNARY_NUM_NEG         108
#define OP_UNARY_NUM_ABS         109
#define OP_UNARY_NUM_SGN         110
#define OP_UNARY_NUM_STEP        111
#define OP_UNARY_NUM_HARDSWISH   112
#define OP_UNARY_NUM_HARDSIGMOID 113
#define OP_UNARY_NUM_EXP         114
#define OP_UNARY_NUM_SOFTPLUS    115
#define OP_UNARY_NUM_EXPM1       116
#define OP_UNARY_NUM_FLOOR       117
#define OP_UNARY_NUM_CEIL        118
#define OP_UNARY_NUM_ROUND       119
#define OP_UNARY_NUM_TRUNC       120
#define OP_UNARY_NUM_XIELU       121

struct ds4_metal_args_unary {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    slope;
    float    scale;
    float    bias;
    float    val;
    float    min;
    float    max;
};

constant float GELU_COEF_A     = 0.044715f;
constant float GELU_QUICK_COEF = -1.702f;
constant float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
constant float SQRT_2_INV      = 0.70710678118654752440084436210484f;

constant float p_erf  = 0.3275911f;
constant float a1_erf = 0.254829592f;
constant float a2_erf = -0.284496736f;
constant float a3_erf = 1.421413741f;
constant float a4_erf = -1.453152027f;
constant float a5_erf = 1.061405429f;

template<typename T>
inline T erf_approx(T x) {
    T sign_x = sign(x);
    x = fabs(x);
    T t = 1.0f / (1.0f + p_erf * x);
    T y = 1.0f - (((((a5_erf * t + a4_erf) * t) + a3_erf) * t + a2_erf) * t + a1_erf) * t * exp(-x * x);
    return sign_x * y;
}

template<typename T> T elu_approx(T x);

template<> inline float elu_approx<float>(float x) {
    return (x > 0.f) ? x : (exp(x) - 1);
}

template<> inline float4 elu_approx<float4>(float4 x) {
    float4 res;

    res[0] = (x[0] > 0.0f) ? x[0] : (exp(x[0]) - 1.0f);
    res[1] = (x[1] > 0.0f) ? x[1] : (exp(x[1]) - 1.0f);
    res[2] = (x[2] > 0.0f) ? x[2] : (exp(x[2]) - 1.0f);
    res[3] = (x[3] > 0.0f) ? x[3] : (exp(x[3]) - 1.0f);

    return res;
}

constant short FC_unary_op [[function_constant(FC_UNARY + 0)]];
constant bool  FC_unary_cnt[[function_constant(FC_UNARY + 1)]];

template <typename T0, typename T, typename TC>
kernel void kernel_unary_impl(
        constant ds4_metal_args_unary & args,
        device const char * src0,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
#define FC_OP  FC_unary_op
#define FC_CNT FC_unary_cnt

    device const T0 * src0_ptr;
    device       T  * dst_ptr;

    int i0;

    if (FC_CNT) {
        i0 = tgpig.x;

        src0_ptr = (device const T0 *) (src0);
        dst_ptr  = (device       T  *) (dst);
    } else {
        const int i03 = tgpig.z;
        const int i02 = tgpig.y;
        const int k0  = tgpig.x/args.ne01;
        const int i01 = tgpig.x - k0*args.ne01;

        i0 = k0*ntg.x + tpitg.x;

        src0_ptr = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
        dst_ptr  = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1 );
    }

    {
        if (!FC_CNT) {
            if (i0 >= args.ne0) {
                return;
            }
        }

        const TC x = (TC) src0_ptr[i0];

        if (FC_OP == OP_UNARY_NUM_SCALE) {
            dst_ptr[i0] = (T) (args.scale * x + args.bias);
        }

        if (FC_OP == OP_UNARY_NUM_FILL) {
            dst_ptr[i0] = (T) args.val;
        }

        if (FC_OP == OP_UNARY_NUM_CLAMP) {
            dst_ptr[i0] = (T) clamp(x, args.min, args.max);
        }

        if (FC_OP == OP_UNARY_NUM_SQR) {
            dst_ptr[i0] = (T) (x * x);
        }

        if (FC_OP == OP_UNARY_NUM_SQRT) {
            dst_ptr[i0] = (T) sqrt(x);
        }

        if (FC_OP == OP_UNARY_NUM_SIN) {
            dst_ptr[i0] = (T) sin(x);
        }

        if (FC_OP == OP_UNARY_NUM_COS) {
            dst_ptr[i0] = (T) cos(x);
        }

        if (FC_OP == OP_UNARY_NUM_LOG) {
            dst_ptr[i0] = (T) log(x);
        }

        if (FC_OP == OP_UNARY_NUM_LEAKY_RELU) {
            dst_ptr[i0] = (T) (TC(x > 0)*x + TC(x <= 0)*(x * args.slope));
        }

        if (FC_OP == OP_UNARY_NUM_TANH) {
            dst_ptr[i0] = (T) precise::tanh(x);
        }

        if (FC_OP == OP_UNARY_NUM_RELU) {
            dst_ptr[i0] = (T) fmax(0, x);
        }

        if (FC_OP == OP_UNARY_NUM_SIGMOID) {
            dst_ptr[i0] = (T) (1 / (1 + exp(-x)));
        }

        if (FC_OP == OP_UNARY_NUM_GELU) {
            dst_ptr[i0] = (T) (0.5*x*(1 + precise::tanh(SQRT_2_OVER_PI*x*(1 + GELU_COEF_A*x*x))));
        }

        if (FC_OP == OP_UNARY_NUM_GELU_ERF) {
            dst_ptr[i0] = (T) (0.5*x*(1 + erf_approx(SQRT_2_INV*x)));
        }

        if (FC_OP == OP_UNARY_NUM_GELU_QUICK) {
            dst_ptr[i0] = (T) (x * (1/(1 + exp(GELU_QUICK_COEF*x))));
        }

        if (FC_OP == OP_UNARY_NUM_SILU) {
            dst_ptr[i0] = (T) (x / (1 + exp(-x)));
        }

        if (FC_OP == OP_UNARY_NUM_ELU) {
            dst_ptr[i0] = (T) elu_approx(x);
        }

        if (FC_OP == OP_UNARY_NUM_NEG) {
            dst_ptr[i0] = (T) -x;
        }

        if (FC_OP == OP_UNARY_NUM_ABS) {
            dst_ptr[i0] = (T) fabs(x);
        }

        if (FC_OP == OP_UNARY_NUM_SGN) {
            dst_ptr[i0] = T(x > 0) - T(x < 0);
        }

        if (FC_OP == OP_UNARY_NUM_STEP) {
            dst_ptr[i0] = T(x > 0);
        }

        if (FC_OP == OP_UNARY_NUM_HARDSWISH) {
            dst_ptr[i0] = (T) (x * fmax(0, fmin(1, x/6 + 0.5)));
        }

        if (FC_OP == OP_UNARY_NUM_HARDSIGMOID) {
            dst_ptr[i0] = (T) fmax(0, fmin(1, x/6 + 0.5));
        }

        if (FC_OP == OP_UNARY_NUM_EXP) {
            dst_ptr[i0] = (T) exp(x);
        }

        if (FC_OP == OP_UNARY_NUM_SOFTPLUS) {
            const TC ex = exp(x);
            const TC em = min(ex, (TC)0.03125f);
            const TC poly = em*(1.0f - em*(0.5f - em*(1.0f/3.0f - 0.25f*em)));
            dst_ptr[i0] = (T) select(select(log(1 + ex), poly, ex < (TC)0.03125f), x, x > 20);
        }

        if (FC_OP == OP_UNARY_NUM_EXPM1) {
            dst_ptr[i0] = (T) (exp(x) - 1);
        }

        if (FC_OP == OP_UNARY_NUM_FLOOR) {
            dst_ptr[i0] = (T) floor(x);
        }

        if (FC_OP == OP_UNARY_NUM_CEIL) {
            dst_ptr[i0] = (T) ceil(x);
        }

        if (FC_OP == OP_UNARY_NUM_ROUND) {
            dst_ptr[i0] = (T) round(x);
        }

        if (FC_OP == OP_UNARY_NUM_TRUNC) {
            dst_ptr[i0] = (T) trunc(x);
        }

        if (FC_OP == OP_UNARY_NUM_XIELU) {
            const TC xi      = x;
            const TC gate    = TC(xi > TC(0.0f));
            const TC clamped = fmin(xi, TC(args.val));
            const TC y_pos   = TC(args.scale) * xi * xi + TC(args.bias) * xi;
            const TC y_neg   = (exp(clamped) - TC(1.0f) - xi) * TC(args.slope) + TC(args.bias) * xi;
            dst_ptr[i0] = (T) (gate * y_pos + (TC(1.0f) - gate) * y_neg);
        }
    }

#undef FC_OP
#undef FC_CNT
}

typedef decltype(kernel_unary_impl<float, float, float>) kernel_unary_t;


template [[host_name("kernel_unary_f32_f32")]]   kernel kernel_unary_t kernel_unary_impl<float,  float,  float>;
template [[host_name("kernel_unary_f32_f32_4")]] kernel kernel_unary_t kernel_unary_impl<float4, float4, float4>;
template [[host_name("kernel_unary_f16_f16")]]   kernel kernel_unary_t kernel_unary_impl<half,   half,   float>;

constant float core_e4m3fn_exp_scale[16] = {
    0.0f, 0.015625f, 0.03125f, 0.0625f,
    0.125f, 0.25f, 0.5f, 1.0f,
    2.0f, 4.0f, 8.0f, 16.0f,
    32.0f, 64.0f, 128.0f, 256.0f,
};

constant float core_e2m1fn_values[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
};

static inline float core_e2m1fn_value_bits(uint code) {
    return code < 2u ? float(code) * 0.5f : as_type<float>(((126u + (code >> 1u)) << 23u) | ((code & 1u) << 22u));
}

static inline float core_e4m3fn_value_bits(uint code) {
    const uint exp = (code >> 3u) & 15u, mant = code & 7u;
    return exp == 0u ? float(mant) * 0.001953125f : as_type<float>(((exp + 120u) << 23u) | (mant << 20u));
}

static inline float core_fp4_signed(uint code, float scale) {
    const float a = core_e2m1fn_value_bits(code & 7u) * scale;
    return (code & 8u) != 0u ? -a : a;
}


struct ds4_metal_args_core_kv_fp8_store {
    int32_t head_dim;
    int32_t n_rot;
    int32_t raw_row;
};

static inline float core_e4m3fn_value(int i) {
    const int exp  = (i >> 3) & 0x0f;
    const int mant = i & 0x07;
    return exp == 0
        ? float(mant) * 0.001953125f
        : (1.0f + float(mant) * 0.125f) * core_e4m3fn_exp_scale[exp];
}

static inline int core_e4m3fn_code(float x) {
    const float ax = min(abs(x), 448.0f);

    int lo = 0;
    int hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (core_e4m3fn_value(mid) <= ax) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    int best = lo;
    if (best < 126) {
        const float best_diff = abs(ax - core_e4m3fn_value(best));
        const float next_diff = abs(ax - core_e4m3fn_value(best + 1));
        if (next_diff < best_diff || (next_diff == best_diff && ((best + 1) & 1) == 0 && (best & 1) != 0)) {
            best = best + 1;
        }
    }

    return best;
}

static inline float core_e4m3fn_dequant(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    return sign * core_e4m3fn_value(core_e4m3fn_code(x));
}

static inline int core_e2m1fn_code(float x) {
    const float ax = min(abs(x), 6.0f);
    int best = 0;
    float best_diff = abs(ax - core_e2m1fn_values[0]);
    for (int i = 1; i < 8; i++) {
        const float diff = abs(ax - core_e2m1fn_values[i]);
        if (diff < best_diff || (diff == best_diff && ((i & 1) == 0) && ((best & 1) != 0))) {
            best = i;
            best_diff = diff;
        }
    }
    return best;
}

static inline float core_e2m1fn_dequant(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    return sign * core_e2m1fn_values[core_e2m1fn_code(x)];
}

static inline float core_fp4_e8m0_packed_value(uint code, uint scale_byte) {
    return core_fp4_signed(code, as_type<float>(scale_byte << 23u));
}

static inline float core_fp4_e8m0_packed_load(device const uchar *base, ulong index) {
    device const uchar *block = base + (index >> 5u) * 17u;
    const uint byte = block[1u + ((index & 31u) >> 1u)];
    return core_fp4_e8m0_packed_value((byte >> ((uint)(index & 1u) * 4u)) & 0xfu, block[0]);
}

static inline float core_fp4_e4m3_packed_value(uint code, uint scale_code) {
    return core_fp4_signed(code, core_e4m3fn_value_bits(scale_code));
}

static inline float4 core_fp4_e4m3_packed_load4(device const uchar *row, uint vec) {
    device const uchar *block = row + (vec >> 2u) * 9u;
    device const uchar *codes = block + 1u + (vec & 3u) * 2u;
    const uint c0 = codes[0], c1 = codes[1];
    const float s = core_e4m3fn_value_bits(block[0]);
    return float4(core_fp4_signed(c0 & 0xfu, s), core_fp4_signed(c0 >> 4u, s),
                  core_fp4_signed(c1 & 0xfu, s), core_fp4_signed(c1 >> 4u, s));
}

static inline float4 core_fp4_e4m3_split_load4(device const uchar *row, uint vec) {
    const uint c = ((device const ushort *)row)[vec];
    const float s = core_e4m3fn_value_bits(row[256u + (vec >> 2u)]);
    return float4(core_fp4_signed(c & 0xfu, s), core_fp4_signed((c >> 4u) & 0xfu, s),
                  core_fp4_signed((c >> 8u) & 0xfu, s), core_fp4_signed(c >> 12u, s));
}

static inline half core_e2m1fn_half_bits(uint code) {
    return code < 2u ? half(code) * 0.5h : as_type<half>(ushort(((14u + (code >> 1u)) << 10u) | ((code & 1u) << 9u)));
}

static inline half core_e4m3fn_half_bits(uint code) {
    const uint exp = (code >> 3u) & 15u, mant = code & 7u;
    return exp == 0u ? half(mant) * 0.001953125h : as_type<half>(ushort(((exp + 8u) << 10u) | (mant << 7u)));
}

static inline half core_fp4_signed_h(uint code, half scale) {
    const half a = core_e2m1fn_half_bits(code & 7u) * scale;
    return (code & 8u) != 0u ? -a : a;
}

static inline half4 core_fp4_e4m3_packed_load_h4(device const uchar *row, uint vec) {
    device const uchar *block = row + (vec >> 2u) * 9u;
    device const uchar *codes = block + 1u + (vec & 3u) * 2u;
    const uint c0 = codes[0], c1 = codes[1];
    const half s = core_e4m3fn_half_bits(block[0]);
    return half4(core_fp4_signed_h(c0 & 0xfu, s), core_fp4_signed_h(c0 >> 4u, s),
                 core_fp4_signed_h(c1 & 0xfu, s), core_fp4_signed_h(c1 >> 4u, s));
}

static inline half4 core_fp4_e4m3_split_load_h4(device const uchar *row, uint vec) {
    const uint c = ((device const ushort *)row)[vec];
    const half s = core_e4m3fn_half_bits(row[256u + (vec >> 2u)]);
    return half4(core_fp4_signed_h(c & 0xfu, s), core_fp4_signed_h((c >> 4u) & 0xfu, s),
                 core_fp4_signed_h((c >> 8u) & 0xfu, s), core_fp4_signed_h(c >> 12u, s));
}

static inline float4 core_fp4_e8m0_packed_load4(device const uchar *base, ulong index) {
    device const uchar *block = base + (index >> 5u) * 17u;
    device const uchar *codes = block + 1u + ((index & 31u) >> 1u);
    const uint s = block[0], c0 = codes[0], c1 = codes[1];
    return float4(core_fp4_e8m0_packed_value(c0 & 0xfu, s), core_fp4_e8m0_packed_value(c0 >> 4u, s),
                  core_fp4_e8m0_packed_value(c1 & 0xfu, s), core_fp4_e8m0_packed_value(c1 >> 4u, s));
}

struct ds4_metal_args_core_quantize {
    uint width;
    uint rows;
    uint mode;
};

static inline float core_round_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}

static inline float core_pow2_ceil(float x) {
    const uint bits = as_type<uint>(x);
    return as_type<float>((bits & 0x7f800000u) +
                         ((bits & 0x7fffffu) ? 0x800000u : 0u));
}

kernel void kernel_core_bf16_linear(
        constant ulong &count,
        device uint *x,
        uint gid [[thread_position_in_grid]]) {
    const ulong first = (ulong)gid * 4u;
    if (first + 4u <= count) {
        uint4 bits = *((device uint4 *)(x + first));
        const bool4 finite = (bits & 0x7f800000u) != 0x7f800000u;
        bits += select(uint4(0), uint4(0x7fffu) + ((bits >> 16u) & 1u), finite);
        *((device uint4 *)(x + first)) = bits & 0xffff0000u;
    } else {
        for (ulong i = first; i < count; i++) {
            uint bits = x[i];
            if ((bits & 0x7f800000u) != 0x7f800000u)
                bits += 0x7fffu + ((bits >> 16u) & 1u);
            x[i] = bits & 0xffff0000u;
        }
    }
}

kernel void kernel_core_quantize(
        constant ds4_metal_args_core_quantize &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint column = group.x * block + lane;
    const bool valid = lane < block && column < args.width;
    const ulong index = (ulong)group.y * args.width + column;
    const float value = valid ? core_round_bf16(x[index]) : 0.0f;
    const float amax = simd_max(abs(value));
    float result = value;
    if (args.mode == 1u) {
        const float scale = core_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        result = copysign(core_e4m3fn_dequant(abs(value) / scale), value) * scale;
    } else if (args.mode == 2u || args.mode == 3u) {
        const float scale = args.mode == 3u
            ? core_e4m3fn_dequant(max(amax, 0.01171875f) / 6.0f)
            : core_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
        result = copysign(core_e2m1fn_dequant(abs(value) / scale), value) * scale;
    }
    if (valid) x[index] = core_round_bf16(result);
}

struct ds4_metal_args_core_quantize_pack {
    uint rows;
    uint dst_row;
};

static __attribute__((noinline)) void core_quantize_pack_fp4_e8m0_row(device const float *x_row,
                                                                      device uint *dst_row, ushort lane) {
    const float4 in = ((device const float4 *)x_row)[lane];
    const float4 value = float4(core_round_bf16(in[0]), core_round_bf16(in[1]),
                                core_round_bf16(in[2]), core_round_bf16(in[3]));
    float amax = max(max(abs(value[0]), abs(value[1])), max(abs(value[2]), abs(value[3])));
    amax = max(amax, simd_shuffle(amax, (ushort)(lane ^ 1u)));
    amax = max(amax, simd_shuffle(amax, (ushort)(lane ^ 2u)));
    amax = max(amax, simd_shuffle(amax, (ushort)(lane ^ 4u)));
    const float scale = core_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
    uint codes = 0;
    for (uint i = 0; i < 4u; i++) {
        const int best = core_e2m1fn_code(abs(value[i]) / scale);
        const float result = copysign(core_e2m1fn_values[best], value[i]) * scale;
        const uint sign = as_type<uint>(value[i]) >> 31u;
        codes |= ((result == 0.0f ? 0u : (uint)best) | sign << 3u) << (4u * i);
    }
    const uint mine = codes | ((as_type<uint>(scale) >> 23u) & 0xffu) << 16u;
    uint word = 0;
    for (uint i = 0; i < 4u; i++) {
        const uint j = min((uint)lane * 4u + i, 67u), block = j / 17u, k = j % 17u;
        const uint from = k == 0u ? block * 8u : block * 8u + (k - 1u) / 2u;
        const uint got = simd_shuffle(mine, (ushort)from);
        const uint byte = k == 0u ? got >> 16u : got >> (8u * ((k - 1u) & 1u));
        word |= (byte & 0xffu) << (8u * i);
    }
    if (lane < 17u) dst_row[lane] = word;
}

kernel void kernel_core_quantize_pack_fp4_e8m0(
        constant ds4_metal_args_core_quantize_pack &args,
        device const float *x,
        device uint *dst,
        uint tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint row = tg * (uint)nsg + (uint)sg;
    if (row >= args.rows) return;
    core_quantize_pack_fp4_e8m0_row(x + (ulong)row * 128u, dst + ((ulong)args.dst_row + row) * 17u, lane);
}

static __attribute__((noinline)) void core_quantize_pack_fp4_e4m3_row(device const float *x_row,
                                                                      device uint *dst_row, ushort lane) {
    device const float4 *in = (device const float4 *)x_row + (uint)lane * 4u;
    float value[16];
    float amax = 0.0f;
    for (uint v = 0; v < 4u; v++) {
        const float4 q = in[v];
        for (uint i = 0; i < 4u; i++) {
            value[v * 4u + i] = core_round_bf16(q[i]);
            amax = max(amax, abs(value[v * 4u + i]));
        }
    }
    const int scale_code = core_e4m3fn_code(max(amax, 0.01171875f) / 6.0f);
    const float scale = core_e4m3fn_value(scale_code);
    uint mine[3] = {(uint)scale_code, 0u, 0u};
    for (uint i = 0; i < 16u; i++) {
        const int best = core_e2m1fn_code(abs(value[i]) / scale);
        const float result = copysign(core_e2m1fn_values[best], value[i]) * scale;
        const uint code = (result == 0.0f ? 0u : (uint)best) | (as_type<uint>(value[i]) >> 31u) << 3u;
        const uint byte = 1u + i / 2u;
        mine[byte / 4u] |= code << (8u * (byte % 4u) + 4u * (i & 1u));
    }
    for (uint w = 0; w < 3u; w++) {
        const uint word_index = (uint)lane + 32u * w;
        uint word = 0;
        for (uint i = 0; i < 4u; i++) {
            const uint j = min(word_index * 4u + i, 287u), from = j / 9u, k = j % 9u;
            const uint got0 = simd_shuffle(mine[0], (ushort)from);
            const uint got1 = simd_shuffle(mine[1], (ushort)from);
            const uint got2 = simd_shuffle(mine[2], (ushort)from);
            const uint got = k < 4u ? got0 : k < 8u ? got1 : got2;
            word |= ((got >> (8u * (k % 4u))) & 0xffu) << (8u * i);
        }
        if (word_index < 72u) dst_row[word_index] = word;
    }
}

kernel void kernel_core_quantize_pack_fp4_e4m3(
        constant ds4_metal_args_core_quantize_pack &args,
        device const float *x,
        device uint *dst,
        uint tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint row = tg * (uint)nsg + (uint)sg;
    if (row >= args.rows) return;
    core_quantize_pack_fp4_e4m3_row(x + (ulong)row * 512u, dst + ((ulong)args.dst_row + row) * 72u, lane);
}

struct ds4_metal_args_core_quantize_pack_session {
    uint src_row;
    uint width;
};

kernel void kernel_core_quantize_pack_fp4_sessions(
        constant ds4_metal_args_core_quantize_pack_session *sessions,
        device const float *x,
        constant ulong *dsts,
        constant ulong *copies,
        constant uint &entries,
        uint tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint e = tg * (uint)nsg + (uint)sg;
    if (e >= entries) return;
    constant ds4_metal_args_core_quantize_pack_session &a = sessions[e];
    device const float *x_row = x + (ulong)a.src_row * a.width;
    device uint *dst = (device uint *)core_row_bytes(dsts, e);
    if (a.width == 128u) core_quantize_pack_fp4_e8m0_row(x_row, dst, lane);
    else core_quantize_pack_fp4_e4m3_row(x_row, dst, lane);
    device float4 *out = (device float4 *)core_row_floats(copies, e);
    for (uint v = lane; v < a.width / 4u; v += 32u) out[v] = ((device const float4 *)x_row)[v];
}

struct ds4_metal_args_core_fp4_e4m3_rows {
    uint rows;
    uint use_ids;
};

template <typename T4>
kernel void kernel_core_fp4_e4m3_rows_t(
        constant ds4_metal_args_core_fp4_e4m3_rows &args,
        device const uchar *src,
        device const int32_t *ids,
        device T4 *dst,
        uint gid [[thread_position_in_grid]]) {
    const uint row = gid >> 7u, vec = gid & 127u;
    if (row >= args.rows) return;
    const uint from = args.use_ids != 0u ? (uint)ids[row] : row;
    dst[(ulong)row * 128u + vec] = T4(core_fp4_e4m3_packed_load4(src + (ulong)from * 288u, vec));
}

typedef decltype(kernel_core_fp4_e4m3_rows_t<float4>) core_fp4_e4m3_rows_f32_t;
typedef decltype(kernel_core_fp4_e4m3_rows_t<half4>) core_fp4_e4m3_rows_f16_t;
template [[host_name("kernel_core_fp4_e4m3_rows_f32")]] kernel core_fp4_e4m3_rows_f32_t
    kernel_core_fp4_e4m3_rows_t<float4>;
template [[host_name("kernel_core_fp4_e4m3_rows_f16")]] kernel core_fp4_e4m3_rows_f16_t
    kernel_core_fp4_e4m3_rows_t<half4>;
