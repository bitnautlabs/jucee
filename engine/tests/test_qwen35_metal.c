#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "ds4_gpu.h"
#include "ds4_qwen_config.h"

enum {
    Q_HEADS = 16,
    Q_DIM = 128,
    Q_PROJ = Q_HEADS * Q_DIM,
    Q_CONV_DIM = 3 * Q_PROJ,
    Q_CONV_WIDTH = 4,
    Q_TOKENS = 5,
    Q_CONV_OFFSET = 0,
    Q_A_LOG_OFFSET = 98304,
    Q_DT_BIAS_OFFSET = 98368,
    Q_NORM_OFFSET = 98432,
    Q_RMS_OFFSET = 99072,
    Q_ATTN_Q_NORM_OFFSET = 104000,
    Q_ATTN_K_NORM_OFFSET = 105024,
    Q_MODEL_BYTES = 131072,
};

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static void require_ok(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "%s failed\n", what);
        exit(1);
    }
}

static void require_close(const char *what, const float *actual,
                          const float *expected, uint64_t count,
                          float abs_tol, float rel_tol) {
    float worst = 0.0f;
    uint64_t worst_i = 0;
    for (uint64_t i = 0; i < count; i++) {
        const float err = fabsf(actual[i] - expected[i]);
        const float limit = abs_tol + rel_tol * fabsf(expected[i]);
        if (!isfinite(actual[i]) || err > limit) {
            fprintf(stderr,
                    "%s[%llu]: got %.9g expected %.9g error %.9g limit %.9g\n",
                    what, (unsigned long long)i, actual[i], expected[i],
                    err, limit);
            exit(1);
        }
        if (err > worst) {
            worst = err;
            worst_i = i;
        }
    }
    fprintf(stderr, "%s: max_abs=%.6g at %llu\n", what, worst,
            (unsigned long long)worst_i);
}

static float silu(float x) {
    return x / (1.0f + expf(-x));
}

static float softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

static float half_to_float(uint16_t value) {
    const uint32_t sign = (uint32_t)(value & 0x8000u) << 16;
    uint32_t exponent = (value >> 10) & 0x1fu;
    uint32_t mantissa = value & 0x03ffu;
    uint32_t bits;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x0400u) == 0u) {
                mantissa <<= 1;
                shift++;
            }
            mantissa &= 0x03ffu;
            bits = sign | (uint32_t)(127 - 15 - shift) << 23 |
                   mantissa << 13;
        }
    } else if (exponent == 31u) {
        bits = sign | 0x7f800000u | mantissa << 13;
    } else {
        bits = sign | (exponent + 112u) << 23 | mantissa << 13;
    }
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static void reference_gdn(float *out, float *conv_state, float *state,
                          float *qkv, const float *z, float *a, float *b,
                          const float *conv_weight, const float *a_log,
                          const float *dt_bias, const float *norm_weight) {
    for (uint32_t token = 0; token < Q_TOKENS; token++) {
        float *row = qkv + (uint64_t)token * Q_CONV_DIM;
        for (uint32_t channel = 0; channel < Q_CONV_DIM; channel++) {
            float value = row[channel] *
                          conv_weight[3u * Q_CONV_DIM + channel];
            for (uint32_t tap = 0; tap < 3u; tap++) {
                value += conv_state[(uint64_t)tap * Q_CONV_DIM + channel] *
                         conv_weight[(uint64_t)tap * Q_CONV_DIM + channel];
            }
            for (uint32_t tap = 0; tap < 2u; tap++) {
                conv_state[(uint64_t)tap * Q_CONV_DIM + channel] =
                    conv_state[(uint64_t)(tap + 1u) * Q_CONV_DIM + channel];
            }
            conv_state[2u * Q_CONV_DIM + channel] = row[channel];
            row[channel] = silu(value);
        }

        for (uint32_t head = 0; head < Q_HEADS; head++) {
            float *q = row + head * Q_DIM;
            float *k = row + Q_PROJ + head * Q_DIM;
            float qss = 0.0f, kss = 0.0f;
            for (uint32_t d = 0; d < Q_DIM; d++) {
                qss += q[d] * q[d];
                kss += k[d] * k[d];
            }
            const float qscale = 1.0f / sqrtf(qss + 1.0e-6f) /
                                 sqrtf((float)Q_DIM);
            const float kscale = 1.0f / sqrtf(kss + 1.0e-6f);
            for (uint32_t d = 0; d < Q_DIM; d++) {
                q[d] *= qscale;
                k[d] *= kscale;
            }
            const uint64_t scalar = (uint64_t)token * Q_HEADS + head;
            a[scalar] = expf(-expf(a_log[head]) *
                              softplus(a[scalar] + dt_bias[head]));
            b[scalar] = 1.0f / (1.0f + expf(-b[scalar]));
        }
    }

    for (uint32_t token = 0; token < Q_TOKENS; token++) {
        const float *row = qkv + (uint64_t)token * Q_CONV_DIM;
        for (uint32_t head = 0; head < Q_HEADS; head++) {
            const float *q = row + head * Q_DIM;
            const float *k = row + Q_PROJ + head * Q_DIM;
            const float *v = row + 2u * Q_PROJ + head * Q_DIM;
            float core[Q_DIM];
            const uint64_t scalar = (uint64_t)token * Q_HEADS + head;
            for (uint32_t value = 0; value < Q_DIM; value++) {
                float *state_row = state +
                    ((uint64_t)head * Q_DIM + value) * Q_DIM;
                float memory = 0.0f;
                for (uint32_t key = 0; key < Q_DIM; key++) {
                    state_row[key] *= a[scalar];
                    memory += state_row[key] * k[key];
                }
                const float delta = (v[value] - memory) * b[scalar];
                float result = 0.0f;
                for (uint32_t key = 0; key < Q_DIM; key++) {
                    state_row[key] += k[key] * delta;
                    result += state_row[key] * q[key];
                }
                core[value] = result;
            }
            float ss = 0.0f;
            for (uint32_t value = 0; value < Q_DIM; value++)
                ss += core[value] * core[value];
            const float scale = 1.0f /
                sqrtf(ss / (float)Q_DIM + 1.0e-6f);
            for (uint32_t value = 0; value < Q_DIM; value++) {
                const uint64_t index = (uint64_t)token * Q_PROJ +
                                       head * Q_DIM + value;
                out[index] = core[value] * scale * norm_weight[value] *
                             silu(z[index]);
            }
        }
    }
}

int main(void) {
    uint8_t *model = mmap(NULL, Q_MODEL_BYTES, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANON, -1, 0);
    if (model == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    float *conv_weight = (float *)(model + Q_CONV_OFFSET);
    float *a_log = (float *)(model + Q_A_LOG_OFFSET);
    float *dt_bias = (float *)(model + Q_DT_BIAS_OFFSET);
    float *norm_weight = (float *)(model + Q_NORM_OFFSET);
    float *rms_weight = (float *)(model + Q_RMS_OFFSET);
    float *att_q_norm = (float *)(model + Q_ATTN_Q_NORM_OFFSET);
    float *att_k_norm = (float *)(model + Q_ATTN_K_NORM_OFFSET);
    for (uint32_t tap = 0; tap < Q_CONV_WIDTH; tap++) {
        for (uint32_t c = 0; c < Q_CONV_DIM; c++) {
            conv_weight[(uint64_t)tap * Q_CONV_DIM + c] =
                0.05f * (float)(tap + 1u) +
                0.00002f * (float)((int)(c % 17u) - 8);
        }
    }
    for (uint32_t h = 0; h < Q_HEADS; h++) {
        a_log[h] = -1.2f + 0.03f * (float)h;
        dt_bias[h] = -0.15f + 0.02f * (float)h;
    }
    for (uint32_t d = 0; d < Q_DIM; d++)
        norm_weight[d] = 0.8f + 0.001f * (float)d;
    for (uint32_t d = 0; d < 1024u; d++)
        rms_weight[d] = -0.2f + 0.0003f * (float)d;
    for (uint32_t d = 0; d < 256u; d++) {
        att_q_norm[d] = -0.12f + 0.0004f * (float)d;
        att_k_norm[d] = 0.08f - 0.0003f * (float)d;
    }

    const uint64_t qkv_n = (uint64_t)Q_TOKENS * Q_CONV_DIM;
    const uint64_t act_n = (uint64_t)Q_TOKENS * Q_PROJ;
    const uint64_t scalar_n = (uint64_t)Q_TOKENS * Q_HEADS;
    const uint64_t conv_state_n = 3u * Q_CONV_DIM;
    const uint64_t state_n = (uint64_t)Q_HEADS * Q_DIM * Q_DIM;
    float *qkv = malloc(qkv_n * sizeof(float));
    float *qkv_ref = malloc(qkv_n * sizeof(float));
    float *z = malloc(act_n * sizeof(float));
    float *a = malloc(scalar_n * sizeof(float));
    float *a_ref = malloc(scalar_n * sizeof(float));
    float *b = malloc(scalar_n * sizeof(float));
    float *b_ref = malloc(scalar_n * sizeof(float));
    float *out_ref = calloc(act_n, sizeof(float));
    float *conv_ref = calloc(conv_state_n, sizeof(float));
    float *state_ref = calloc(state_n, sizeof(float));
    require_ok(qkv && qkv_ref && z && a && a_ref && b && b_ref && out_ref &&
               conv_ref && state_ref, "host allocation");
    for (uint64_t i = 0; i < qkv_n; i++)
        qkv[i] = 0.02f * (float)((int)(i % 29u) - 14) +
                 0.001f * (float)(i / Q_CONV_DIM);
    for (uint64_t i = 0; i < act_n; i++)
        z[i] = 0.01f * (float)((int)(i % 23u) - 11);
    for (uint64_t i = 0; i < scalar_n; i++) {
        a[i] = -0.3f + 0.01f * (float)(i % Q_HEADS);
        b[i] = 0.25f - 0.02f * (float)(i % Q_HEADS);
    }
    memcpy(qkv_ref, qkv, qkv_n * sizeof(float));
    memcpy(a_ref, a, scalar_n * sizeof(float));
    memcpy(b_ref, b, scalar_n * sizeof(float));
    reference_gdn(out_ref, conv_ref, state_ref, qkv_ref, z, a_ref, b_ref,
                  conv_weight, a_log, dt_bias, norm_weight);

    require_ok(ds4_gpu_init(), "GPU initialization");
    require_ok(ds4_gpu_set_model_map(model, Q_MODEL_BYTES),
               "model map registration");
    ds4_gpu_tensor *t_qkv = ds4_gpu_tensor_alloc(qkv_n * sizeof(float));
    ds4_gpu_tensor *t_prepared_qkv =
        ds4_gpu_tensor_alloc(qkv_n * sizeof(float));
    ds4_gpu_tensor *t_z = ds4_gpu_tensor_alloc(act_n * sizeof(float));
    ds4_gpu_tensor *t_a = ds4_gpu_tensor_alloc(scalar_n * sizeof(float));
    ds4_gpu_tensor *t_b = ds4_gpu_tensor_alloc(scalar_n * sizeof(float));
    ds4_gpu_tensor *t_out = ds4_gpu_tensor_alloc(act_n * sizeof(float));
    ds4_gpu_tensor *t_conv = ds4_gpu_tensor_alloc(conv_state_n * sizeof(float));
    ds4_gpu_tensor *t_state = ds4_gpu_tensor_alloc(state_n * sizeof(float));
    require_ok(t_qkv && t_prepared_qkv && t_z && t_a && t_b && t_out &&
               t_conv && t_state,
               "GPU allocation");
    require_ok(ds4_gpu_tensor_write(t_qkv, 0, qkv, qkv_n * sizeof(float)),
               "QKV write");
    require_ok(ds4_gpu_tensor_write(t_z, 0, z, act_n * sizeof(float)),
               "Z write");
    require_ok(ds4_gpu_tensor_write(t_a, 0, a, scalar_n * sizeof(float)),
               "A write");
    require_ok(ds4_gpu_tensor_write(t_b, 0, b, scalar_n * sizeof(float)),
               "B write");
    require_ok(ds4_gpu_tensor_fill_f32(t_conv, 0.0f, conv_state_n),
               "convolution state clear");
    require_ok(ds4_gpu_tensor_fill_f32(t_state, 0.0f, state_n),
               "recurrent state clear");
    require_ok(ds4_gpu_qwen35_gdn(
        t_out, t_conv, t_state, t_prepared_qkv, t_qkv, t_z, t_a, t_b,
        model, Q_MODEL_BYTES, Q_CONV_OFFSET, Q_A_LOG_OFFSET,
        Q_DT_BIAS_OFFSET, Q_NORM_OFFSET, Q_TOKENS, Q_HEADS, Q_DIM,
        Q_CONV_WIDTH, 1.0e-6f), "Qwen GDN");

    float *actual = malloc(act_n * sizeof(float));
    float *actual_qkv = malloc(qkv_n * sizeof(float));
    float *actual_a = malloc(scalar_n * sizeof(float));
    float *actual_b = malloc(scalar_n * sizeof(float));
    float *actual_conv = malloc(conv_state_n * sizeof(float));
    float *actual_state = malloc(state_n * sizeof(float));
    require_ok(actual && actual_qkv && actual_a && actual_b && actual_conv &&
               actual_state, "readback allocation");
    require_ok(ds4_gpu_tensor_read(t_out, 0, actual, act_n * sizeof(float)),
               "output read");
    require_ok(ds4_gpu_tensor_read(t_prepared_qkv, 0, actual_qkv,
                                   qkv_n * sizeof(float)), "QKV read");
    require_ok(ds4_gpu_tensor_read(t_a, 0, actual_a,
                                   scalar_n * sizeof(float)), "A read");
    require_ok(ds4_gpu_tensor_read(t_b, 0, actual_b,
                                   scalar_n * sizeof(float)), "B read");
    require_ok(ds4_gpu_tensor_read(t_conv, 0, actual_conv,
                                   conv_state_n * sizeof(float)),
               "convolution state read");
    require_ok(ds4_gpu_tensor_read(t_state, 0, actual_state,
                                   state_n * sizeof(float)),
               "recurrent state read");
    require_close("GDN prepared QKV", actual_qkv, qkv_ref, qkv_n,
                  3.0e-6f, 3.0e-5f);
    require_close("GDN decay", actual_a, a_ref, scalar_n, 2.0e-6f, 2.0e-5f);
    require_close("GDN beta", actual_b, b_ref, scalar_n, 2.0e-6f, 2.0e-5f);
    require_close("GDN convolution state", actual_conv, conv_ref,
                  conv_state_n, 1.0e-7f, 1.0e-6f);
    require_close("GDN recurrent state", actual_state, state_ref, state_n,
                  4.0e-6f, 5.0e-5f);
    require_close("GDN output", actual, out_ref, act_n,
                  5.0e-5f, 2.0e-4f);

    enum { GDN_SPLIT = 2 };
    require_ok(ds4_gpu_tensor_write(t_a, 0, a, scalar_n * sizeof(float)),
               "split A reset");
    require_ok(ds4_gpu_tensor_write(t_b, 0, b, scalar_n * sizeof(float)),
               "split B reset");
    require_ok(ds4_gpu_tensor_fill_f32(t_conv, 0.0f, conv_state_n),
               "split convolution state clear");
    require_ok(ds4_gpu_tensor_fill_f32(t_state, 0.0f, state_n),
               "split recurrent state clear");
#define GDN_VIEW(name, base, first, width) \
    ds4_gpu_tensor *name = ds4_gpu_tensor_view( \
        base, (uint64_t)(first) * (width) * sizeof(float), \
        (uint64_t)(((first) == 0) ? GDN_SPLIT : Q_TOKENS - GDN_SPLIT) * \
            (width) * sizeof(float))
    GDN_VIEW(qkv_0, t_qkv, 0, Q_CONV_DIM);
    GDN_VIEW(qkv_1, t_qkv, GDN_SPLIT, Q_CONV_DIM);
    GDN_VIEW(prepared_0, t_prepared_qkv, 0, Q_CONV_DIM);
    GDN_VIEW(prepared_1, t_prepared_qkv, GDN_SPLIT, Q_CONV_DIM);
    GDN_VIEW(z_0, t_z, 0, Q_PROJ);
    GDN_VIEW(z_1, t_z, GDN_SPLIT, Q_PROJ);
    GDN_VIEW(a_0, t_a, 0, Q_HEADS);
    GDN_VIEW(a_1, t_a, GDN_SPLIT, Q_HEADS);
    GDN_VIEW(b_0, t_b, 0, Q_HEADS);
    GDN_VIEW(b_1, t_b, GDN_SPLIT, Q_HEADS);
    GDN_VIEW(out_0, t_out, 0, Q_PROJ);
    GDN_VIEW(out_1, t_out, GDN_SPLIT, Q_PROJ);
#undef GDN_VIEW
    require_ok(qkv_0 && qkv_1 && prepared_0 && prepared_1 && z_0 && z_1 &&
               a_0 && a_1 && b_0 && b_1 && out_0 && out_1,
               "split GDN views");
    require_ok(ds4_gpu_qwen35_gdn(
        out_0, t_conv, t_state, prepared_0, qkv_0, z_0, a_0, b_0,
        model, Q_MODEL_BYTES, Q_CONV_OFFSET, Q_A_LOG_OFFSET,
        Q_DT_BIAS_OFFSET, Q_NORM_OFFSET, GDN_SPLIT, Q_HEADS, Q_DIM,
        Q_CONV_WIDTH, 1.0e-6f), "split Qwen GDN first chunk");
    require_ok(ds4_gpu_qwen35_gdn(
        out_1, t_conv, t_state, prepared_1, qkv_1, z_1, a_1, b_1,
        model, Q_MODEL_BYTES, Q_CONV_OFFSET, Q_A_LOG_OFFSET,
        Q_DT_BIAS_OFFSET, Q_NORM_OFFSET, Q_TOKENS - GDN_SPLIT,
        Q_HEADS, Q_DIM, Q_CONV_WIDTH, 1.0e-6f),
        "split Qwen GDN second chunk");
    require_ok(ds4_gpu_tensor_read(t_out, 0, actual, act_n * sizeof(float)),
               "split output read");
    require_ok(ds4_gpu_tensor_read(t_conv, 0, actual_conv,
                                   conv_state_n * sizeof(float)),
               "split convolution state read");
    require_ok(ds4_gpu_tensor_read(t_state, 0, actual_state,
                                   state_n * sizeof(float)),
               "split recurrent state read");
    require_close("GDN split output", actual, out_ref, act_n,
                  5.0e-5f, 2.0e-4f);
    require_close("GDN split convolution state", actual_conv, conv_ref,
                  conv_state_n, 1.0e-7f, 1.0e-6f);
    require_close("GDN split recurrent state", actual_state, state_ref,
                  state_n, 4.0e-6f, 5.0e-5f);
    ds4_gpu_tensor_free(out_1); ds4_gpu_tensor_free(out_0);
    ds4_gpu_tensor_free(b_1); ds4_gpu_tensor_free(b_0);
    ds4_gpu_tensor_free(a_1); ds4_gpu_tensor_free(a_0);
    ds4_gpu_tensor_free(z_1); ds4_gpu_tensor_free(z_0);
    ds4_gpu_tensor_free(prepared_1); ds4_gpu_tensor_free(prepared_0);
    ds4_gpu_tensor_free(qkv_1); ds4_gpu_tensor_free(qkv_0);

    enum { RMS_ROWS = 3, RMS_WIDTH = 1024 };
    float rms_in[RMS_ROWS * RMS_WIDTH], rms_expected[RMS_ROWS * RMS_WIDTH];
    for (uint32_t row = 0; row < RMS_ROWS; row++) {
        float ss = 0.0f;
        for (uint32_t d = 0; d < RMS_WIDTH; d++) {
            const float value = 0.005f * (float)((int)(d % 37u) - 18) +
                                0.02f * (float)row;
            rms_in[row * RMS_WIDTH + d] = value;
            ss += value * value;
        }
        const float scale = 1.0f / sqrtf(ss / RMS_WIDTH + 1.0e-6f);
        for (uint32_t d = 0; d < RMS_WIDTH; d++)
            rms_expected[row * RMS_WIDTH + d] =
                rms_in[row * RMS_WIDTH + d] * scale * (1.0f + rms_weight[d]);
    }
    ds4_gpu_tensor *t_rms_in = ds4_gpu_tensor_alloc(sizeof(rms_in));
    ds4_gpu_tensor *t_rms_out = ds4_gpu_tensor_alloc(sizeof(rms_expected));
    require_ok(t_rms_in && t_rms_out, "RMS GPU allocation");
    require_ok(ds4_gpu_tensor_write(t_rms_in, 0, rms_in, sizeof(rms_in)),
               "RMS input write");
    require_ok(ds4_gpu_qwen35_rms_norm_1p(
        t_rms_out, t_rms_in, model, Q_MODEL_BYTES, Q_RMS_OFFSET,
        RMS_WIDTH, RMS_ROWS, 1.0e-6f), "Qwen RMSNorm");
    float rms_actual[RMS_ROWS * RMS_WIDTH];
    require_ok(ds4_gpu_tensor_read(t_rms_out, 0, rms_actual,
                                   sizeof(rms_actual)), "RMS output read");
    require_close("Qwen RMSNorm", rms_actual, rms_expected,
                  RMS_ROWS * RMS_WIDTH, 5.0e-6f, 3.0e-5f);

    enum {
        PREP_ROWS = 3,
        PREP_Q_HEADS = 8,
        PREP_KV_HEADS = 2,
        PREP_DIM = 256,
        PREP_ROPE_DIM = 64,
        PREP_POS0 = 19,
    };
    const uint64_t prep_q_n =
        (uint64_t)PREP_ROWS * PREP_Q_HEADS * PREP_DIM;
    const uint64_t prep_k_n =
        (uint64_t)PREP_ROWS * PREP_KV_HEADS * PREP_DIM;
    float *prep_qg = malloc(2u * prep_q_n * sizeof(float));
    float *prep_k = malloc(prep_k_n * sizeof(float));
    float *prep_q_ref = malloc(prep_q_n * sizeof(float));
    float *prep_g_ref = malloc(prep_q_n * sizeof(float));
    float *prep_k_ref = malloc(prep_k_n * sizeof(float));
    float *prep_q_actual = malloc(prep_q_n * sizeof(float));
    float *prep_g_actual = malloc(prep_q_n * sizeof(float));
    float *prep_k_actual = malloc(prep_k_n * sizeof(float));
    float *prep_gate_ref = malloc(prep_q_n * sizeof(float));
    float *prep_gate_actual = malloc(prep_q_n * sizeof(float));
    require_ok(prep_qg && prep_k && prep_q_ref && prep_g_ref && prep_k_ref &&
               prep_q_actual && prep_g_actual && prep_k_actual &&
               prep_gate_ref && prep_gate_actual,
               "attention prepare host allocation");
    for (uint64_t i = 0; i < 2u * prep_q_n; i++)
        prep_qg[i] = 0.007f * (float)((int)(i % 41u) - 20) +
                     0.0002f * (float)(i / (PREP_Q_HEADS * PREP_DIM * 2u));
    for (uint64_t i = 0; i < prep_k_n; i++)
        prep_k[i] = 0.009f * (float)((int)(i % 43u) - 21) -
                    0.0001f * (float)(i / (PREP_KV_HEADS * PREP_DIM));
    for (uint32_t row = 0; row < PREP_ROWS; row++) {
        for (uint32_t head = 0; head < PREP_Q_HEADS; head++) {
            const uint64_t qg_base =
                ((uint64_t)row * PREP_Q_HEADS + head) * PREP_DIM * 2u;
            const uint64_t q_base =
                ((uint64_t)row * PREP_Q_HEADS + head) * PREP_DIM;
            float ss = 0.0f;
            for (uint32_t d = 0; d < PREP_DIM; d++) {
                const float value = prep_qg[qg_base + d];
                ss += value * value;
                prep_g_ref[q_base + d] = prep_qg[qg_base + PREP_DIM + d];
            }
            const float scale = 1.0f / sqrtf(ss / PREP_DIM + 1.0e-6f);
            for (uint32_t d = 0; d < PREP_DIM; d++)
                prep_q_ref[q_base + d] = prep_qg[qg_base + d] * scale *
                                         (1.0f + att_q_norm[d]);
            for (uint32_t d = 0; d < PREP_ROPE_DIM / 2u; d++) {
                const uint32_t paired = d + PREP_ROPE_DIM / 2u;
                const float angle = (float)(PREP_POS0 + row) *
                    powf(1.0e7f, -(2.0f * (float)d) / PREP_ROPE_DIM);
                const float x0 = prep_q_ref[q_base + d];
                const float x1 = prep_q_ref[q_base + paired];
                prep_q_ref[q_base + d] = x0 * cosf(angle) - x1 * sinf(angle);
                prep_q_ref[q_base + paired] =
                    x0 * sinf(angle) + x1 * cosf(angle);
            }
        }
        for (uint32_t head = 0; head < PREP_KV_HEADS; head++) {
            const uint64_t base =
                ((uint64_t)row * PREP_KV_HEADS + head) * PREP_DIM;
            float ss = 0.0f;
            for (uint32_t d = 0; d < PREP_DIM; d++)
                ss += prep_k[base + d] * prep_k[base + d];
            const float scale = 1.0f / sqrtf(ss / PREP_DIM + 1.0e-6f);
            for (uint32_t d = 0; d < PREP_DIM; d++)
                prep_k_ref[base + d] = prep_k[base + d] * scale *
                                       (1.0f + att_k_norm[d]);
            for (uint32_t d = 0; d < PREP_ROPE_DIM / 2u; d++) {
                const uint32_t paired = d + PREP_ROPE_DIM / 2u;
                const float angle = (float)(PREP_POS0 + row) *
                    powf(1.0e7f, -(2.0f * (float)d) / PREP_ROPE_DIM);
                const float x0 = prep_k_ref[base + d];
                const float x1 = prep_k_ref[base + paired];
                prep_k_ref[base + d] = x0 * cosf(angle) - x1 * sinf(angle);
                prep_k_ref[base + paired] =
                    x0 * sinf(angle) + x1 * cosf(angle);
            }
        }
    }
    ds4_gpu_tensor *t_prep_qg =
        ds4_gpu_tensor_alloc(2u * prep_q_n * sizeof(float));
    ds4_gpu_tensor *t_prep_q = ds4_gpu_tensor_alloc(prep_q_n * sizeof(float));
    ds4_gpu_tensor *t_prep_g = ds4_gpu_tensor_alloc(prep_q_n * sizeof(float));
    ds4_gpu_tensor *t_prep_k = ds4_gpu_tensor_alloc(prep_k_n * sizeof(float));
    ds4_gpu_tensor *t_prep_gated =
        ds4_gpu_tensor_alloc(prep_q_n * sizeof(float));
    require_ok(t_prep_qg && t_prep_q && t_prep_g && t_prep_k && t_prep_gated,
               "attention prepare GPU allocation");
    require_ok(ds4_gpu_tensor_write(t_prep_qg, 0, prep_qg,
                                    2u * prep_q_n * sizeof(float)),
               "attention q/g write");
    require_ok(ds4_gpu_tensor_write(t_prep_k, 0, prep_k,
                                    prep_k_n * sizeof(float)),
               "attention key write");
    require_ok(ds4_gpu_qwen35_prepare_attention(
        t_prep_q, t_prep_g, t_prep_k, t_prep_qg, model, Q_MODEL_BYTES,
        Q_ATTN_Q_NORM_OFFSET, Q_ATTN_K_NORM_OFFSET, PREP_POS0, PREP_ROWS,
        PREP_Q_HEADS, PREP_KV_HEADS, PREP_DIM, PREP_ROPE_DIM,
        1.0e-6f, 1.0e7f), "Qwen attention prepare");
    require_ok(ds4_gpu_tensor_read(t_prep_q, 0, prep_q_actual,
                                   prep_q_n * sizeof(float)),
               "attention query read");
    require_ok(ds4_gpu_tensor_read(t_prep_g, 0, prep_g_actual,
                                   prep_q_n * sizeof(float)),
               "attention gate read");
    require_ok(ds4_gpu_tensor_read(t_prep_k, 0, prep_k_actual,
                                   prep_k_n * sizeof(float)),
               "attention prepared key read");
    require_close("Qwen prepared query", prep_q_actual, prep_q_ref, prep_q_n,
                  2.0e-5f, 8.0e-5f);
    require_close("Qwen split gate", prep_g_actual, prep_g_ref, prep_q_n,
                  1.0e-7f, 1.0e-6f);
    require_close("Qwen prepared key", prep_k_actual, prep_k_ref, prep_k_n,
                  2.0e-5f, 8.0e-5f);
    for (uint64_t i = 0; i < prep_q_n; i++)
        prep_gate_ref[i] = prep_q_ref[i] / (1.0f + expf(-prep_g_ref[i]));
    require_ok(ds4_gpu_qwen35_sigmoid_gate(
        t_prep_gated, t_prep_q, t_prep_g, prep_q_n),
        "Qwen attention sigmoid gate");
    require_ok(ds4_gpu_tensor_read(t_prep_gated, 0, prep_gate_actual,
                                   prep_q_n * sizeof(float)),
               "attention gated output read");
    require_close("Qwen sigmoid gate", prep_gate_actual, prep_gate_ref,
                  prep_q_n, 2.0e-6f, 2.0e-5f);

    {
        float yarn_freq[QW_CFG_MAX_ROPE_PAIRS];
        const float yarn_mscale = ds4_qwen_yarn_freq_table(
            PREP_ROPE_DIM, 1.0e7f, 262144, 2.0, yarn_freq);
        require_ok(yarn_mscale > 1.0f, "YaRN table carries a magnitude scale");
        ds4_gpu_qwen35_set_rope(yarn_freq, PREP_ROPE_DIM / 2u, yarn_mscale);

        for (uint32_t row = 0; row < PREP_ROWS; row++) {
            for (uint32_t head = 0; head < PREP_Q_HEADS; head++) {
                const uint64_t qg_base =
                    ((uint64_t)row * PREP_Q_HEADS + head) * PREP_DIM * 2u;
                const uint64_t q_base =
                    ((uint64_t)row * PREP_Q_HEADS + head) * PREP_DIM;
                float ss = 0.0f;
                for (uint32_t d = 0; d < PREP_DIM; d++) {
                    const float value = prep_qg[qg_base + d];
                    ss += value * value;
                }
                const float scale = 1.0f / sqrtf(ss / PREP_DIM + 1.0e-6f);
                for (uint32_t d = 0; d < PREP_DIM; d++)
                    prep_q_ref[q_base + d] = prep_qg[qg_base + d] * scale *
                                             (1.0f + att_q_norm[d]);
                for (uint32_t d = 0; d < PREP_ROPE_DIM / 2u; d++) {
                    const uint32_t paired = d + PREP_ROPE_DIM / 2u;
                    const float angle =
                        (float)(PREP_POS0 + row) * yarn_freq[d];
                    const float x0 = prep_q_ref[q_base + d];
                    const float x1 = prep_q_ref[q_base + paired];
                    prep_q_ref[q_base + d] =
                        (x0 * cosf(angle) - x1 * sinf(angle)) * yarn_mscale;
                    prep_q_ref[q_base + paired] =
                        (x0 * sinf(angle) + x1 * cosf(angle)) * yarn_mscale;
                }
            }
            for (uint32_t head = 0; head < PREP_KV_HEADS; head++) {
                const uint64_t base =
                    ((uint64_t)row * PREP_KV_HEADS + head) * PREP_DIM;
                float ss = 0.0f;
                for (uint32_t d = 0; d < PREP_DIM; d++)
                    ss += prep_k[base + d] * prep_k[base + d];
                const float scale = 1.0f / sqrtf(ss / PREP_DIM + 1.0e-6f);
                for (uint32_t d = 0; d < PREP_DIM; d++)
                    prep_k_ref[base + d] = prep_k[base + d] * scale *
                                           (1.0f + att_k_norm[d]);
                for (uint32_t d = 0; d < PREP_ROPE_DIM / 2u; d++) {
                    const uint32_t paired = d + PREP_ROPE_DIM / 2u;
                    const float angle =
                        (float)(PREP_POS0 + row) * yarn_freq[d];
                    const float x0 = prep_k_ref[base + d];
                    const float x1 = prep_k_ref[base + paired];
                    prep_k_ref[base + d] =
                        (x0 * cosf(angle) - x1 * sinf(angle)) * yarn_mscale;
                    prep_k_ref[base + paired] =
                        (x0 * sinf(angle) + x1 * cosf(angle)) * yarn_mscale;
                }
            }
        }
        require_ok(ds4_gpu_tensor_write(t_prep_k, 0, prep_k,
                                        prep_k_n * sizeof(float)),
                   "attention key re-write for YaRN");
        require_ok(ds4_gpu_qwen35_prepare_attention(
            t_prep_q, t_prep_g, t_prep_k, t_prep_qg, model, Q_MODEL_BYTES,
            Q_ATTN_Q_NORM_OFFSET, Q_ATTN_K_NORM_OFFSET, PREP_POS0, PREP_ROWS,
            PREP_Q_HEADS, PREP_KV_HEADS, PREP_DIM, PREP_ROPE_DIM,
            1.0e-6f, 1.0e7f), "Qwen attention prepare with YaRN");
        require_ok(ds4_gpu_tensor_read(t_prep_q, 0, prep_q_actual,
                                       prep_q_n * sizeof(float)),
                   "YaRN prepared query read");
        require_ok(ds4_gpu_tensor_read(t_prep_k, 0, prep_k_actual,
                                       prep_k_n * sizeof(float)),
                   "YaRN prepared key read");
        require_close("Qwen prepared query with YaRN", prep_q_actual,
                      prep_q_ref, prep_q_n, 2.0e-5f, 8.0e-5f);
        require_close("Qwen prepared key with YaRN", prep_k_actual,
                      prep_k_ref, prep_k_n, 2.0e-5f, 8.0e-5f);
        ds4_gpu_qwen35_set_rope(NULL, 0, 1.0f);
    }

    enum {
        ATT_TOKENS = 11,
        ATT_Q_HEADS = 8,
        ATT_KV_HEADS = 2,
        ATT_DIM = 256,
        ATT_CACHE_CAP = 64,
    };
    const uint64_t att_q_n =
        (uint64_t)ATT_TOKENS * ATT_Q_HEADS * ATT_DIM;
    const uint64_t att_kv_n =
        (uint64_t)ATT_TOKENS * ATT_KV_HEADS * ATT_DIM;
    const uint64_t att_cache_n =
        (uint64_t)ATT_CACHE_CAP * ATT_KV_HEADS * ATT_DIM;
    float *att_q = malloc(att_q_n * sizeof(float));
    float *att_k = malloc(att_kv_n * sizeof(float));
    float *att_v = malloc(att_kv_n * sizeof(float));
    float *att_expected = malloc(att_q_n * sizeof(float));
    float *att_actual = malloc(att_q_n * sizeof(float));
    uint16_t *att_k_half = malloc(att_cache_n * sizeof(uint16_t));
    uint16_t *att_v_half = malloc(att_cache_n * sizeof(uint16_t));
    require_ok(att_q && att_k && att_v && att_expected && att_actual &&
               att_k_half && att_v_half, "attention host allocation");
    for (uint64_t i = 0; i < att_q_n; i++)
        att_q[i] = 0.015f * (float)((int)(i % 31u) - 15) +
                   0.0001f * (float)(i / (ATT_Q_HEADS * ATT_DIM));
    for (uint64_t i = 0; i < att_kv_n; i++) {
        att_k[i] = 0.012f * (float)((int)(i % 29u) - 14) -
                   0.0002f * (float)(i / (ATT_KV_HEADS * ATT_DIM));
        att_v[i] = 0.01f * (float)((int)(i % 37u) - 18) +
                   0.0003f * (float)(i / (ATT_KV_HEADS * ATT_DIM));
    }
    ds4_gpu_tensor *t_att_q = ds4_gpu_tensor_alloc(att_q_n * sizeof(float));
    ds4_gpu_tensor *t_att_k_src =
        ds4_gpu_tensor_alloc(att_kv_n * sizeof(float));
    ds4_gpu_tensor *t_att_v_src =
        ds4_gpu_tensor_alloc(att_kv_n * sizeof(float));
    ds4_gpu_tensor *t_att_k =
        ds4_gpu_tensor_alloc(att_cache_n * sizeof(uint16_t));
    ds4_gpu_tensor *t_att_v =
        ds4_gpu_tensor_alloc(att_cache_n * sizeof(uint16_t));
    ds4_gpu_tensor *t_att_out =
        ds4_gpu_tensor_alloc(att_q_n * sizeof(float));
    require_ok(t_att_q && t_att_k_src && t_att_v_src && t_att_k && t_att_v &&
               t_att_out,
               "attention GPU allocation");
    require_ok(ds4_gpu_tensor_write(t_att_q, 0, att_q,
                                    att_q_n * sizeof(float)),
               "attention query write");
    require_ok(ds4_gpu_tensor_fill_f32(t_att_k, 0.0f,
                                       att_cache_n / 2u),
               "attention key cache clear");
    require_ok(ds4_gpu_tensor_fill_f32(t_att_v, 0.0f,
                                       att_cache_n / 2u),
               "attention value cache clear");
    require_ok(ds4_gpu_tensor_write(t_att_k_src, 0, att_k,
                                    att_kv_n * sizeof(float)),
               "attention key source write");
    require_ok(ds4_gpu_tensor_write(t_att_v_src, 0, att_v,
                                    att_kv_n * sizeof(float)),
               "attention value source write");
    require_ok(ds4_gpu_qwen35_store_kv(
        t_att_k, t_att_v, t_att_k_src, t_att_v_src, 0, ATT_TOKENS,
        ATT_CACHE_CAP, ATT_KV_HEADS, ATT_DIM), "attention KV store");
    require_ok(ds4_gpu_tensor_read(t_att_k, 0, att_k_half,
                                   att_cache_n * sizeof(uint16_t)),
               "attention key half read");
    require_ok(ds4_gpu_tensor_read(t_att_v, 0, att_v_half,
                                   att_cache_n * sizeof(uint16_t)),
               "attention value half read");
    for (uint32_t token = 0; token < ATT_TOKENS; token++) {
        for (uint32_t head = 0; head < ATT_Q_HEADS; head++) {
            const float *query = att_q +
                ((uint64_t)token * ATT_Q_HEADS + head) * ATT_DIM;
            const uint32_t kv_head = head / (ATT_Q_HEADS / ATT_KV_HEADS);
            float max_logit = -INFINITY;
            float logits[ATT_TOKENS];
            for (uint32_t key = 0; key <= token; key++) {
                const uint16_t *key_row = att_k_half +
                    ((uint64_t)kv_head * ATT_CACHE_CAP + key) * ATT_DIM;
                float dot = 0.0f;
                for (uint32_t d = 0; d < ATT_DIM; d++)
                    dot += query[d] * half_to_float(key_row[d]);
                logits[key] = dot / sqrtf((float)ATT_DIM);
                if (logits[key] > max_logit) max_logit = logits[key];
            }
            float denom = 0.0f;
            for (uint32_t key = 0; key <= token; key++)
                denom += expf(logits[key] - max_logit);
            for (uint32_t d = 0; d < ATT_DIM; d++) {
                float sum = 0.0f;
                for (uint32_t key = 0; key <= token; key++) {
                    const uint16_t *value_row = att_v_half +
                        ((uint64_t)kv_head * ATT_CACHE_CAP + key) * ATT_DIM;
                    sum += expf(logits[key] - max_logit) / denom *
                           half_to_float(value_row[d]);
                }
                att_expected[((uint64_t)token * ATT_Q_HEADS + head) *
                             ATT_DIM + d] = sum;
            }
        }
    }
    require_ok(ds4_gpu_qwen35_attention(
        t_att_out, t_att_q, t_att_k, t_att_v, 0, ATT_TOKENS,
        ATT_TOKENS, ATT_CACHE_CAP, ATT_Q_HEADS, ATT_KV_HEADS,
        ATT_DIM), "Qwen attention");
    require_ok(ds4_gpu_tensor_read(t_att_out, 0, att_actual,
                                   att_q_n * sizeof(float)),
               "attention output read");
    require_close("Qwen causal GQA", att_actual, att_expected, att_q_n,
                  2.0e-4f, 2.0e-3f);

    enum { ATT_SCORE_KEYS = 7 };
    float att_score_expected[ATT_SCORE_KEYS];
    float att_score_actual[ATT_SCORE_KEYS];
    for (uint32_t key = 0; key < ATT_SCORE_KEYS; key++) {
        float best = 0.0f;
        for (uint32_t head = 0; head < ATT_Q_HEADS; head++) {
            const float *query = att_q +
                ((uint64_t)(ATT_TOKENS - 1u) * ATT_Q_HEADS + head) * ATT_DIM;
            const uint32_t kv_head = head / (ATT_Q_HEADS / ATT_KV_HEADS);
            float max_logit = -INFINITY;
            float logits[ATT_TOKENS];
            for (uint32_t kpos = 0; kpos < ATT_TOKENS; kpos++) {
                const uint16_t *key_row = att_k_half +
                    ((uint64_t)kv_head * ATT_CACHE_CAP + kpos) * ATT_DIM;
                float dot = 0.0f;
                for (uint32_t d = 0; d < ATT_DIM; d++)
                    dot += query[d] * half_to_float(key_row[d]);
                logits[kpos] = dot / sqrtf((float)ATT_DIM);
                if (logits[kpos] > max_logit) max_logit = logits[kpos];
            }
            float denom = 0.0f;
            for (uint32_t kpos = 0; kpos < ATT_TOKENS; kpos++)
                denom += expf(logits[kpos] - max_logit);
            const float probability = expf(logits[key] - max_logit) / denom;
            if (probability > best) best = probability;
        }
        att_score_expected[key] = best;
    }
    ds4_gpu_tensor *t_att_q_last = ds4_gpu_tensor_alloc(
        ATT_Q_HEADS * ATT_DIM * sizeof(float));
    ds4_gpu_tensor *t_att_head_scores = ds4_gpu_tensor_alloc(
        ATT_Q_HEADS * ATT_TOKENS * sizeof(float));
    ds4_gpu_tensor *t_att_scores = ds4_gpu_tensor_alloc(
        ATT_SCORE_KEYS * sizeof(float));
    require_ok(t_att_q_last && t_att_head_scores && t_att_scores,
               "attention score allocation");
    require_ok(ds4_gpu_tensor_write(
        t_att_q_last, 0,
        att_q + (uint64_t)(ATT_TOKENS - 1u) * ATT_Q_HEADS * ATT_DIM,
        ATT_Q_HEADS * ATT_DIM * sizeof(float)),
        "attention score query write");
    require_ok(ds4_gpu_qwen35_attention_scores(
        t_att_scores, t_att_head_scores, t_att_q_last, t_att_k,
        ATT_TOKENS, ATT_SCORE_KEYS, ATT_CACHE_CAP,
        ATT_Q_HEADS, ATT_KV_HEADS, ATT_DIM),
        "Qwen attention score capture");
    require_ok(ds4_gpu_tensor_read(t_att_scores, 0, att_score_actual,
                                   sizeof(att_score_actual)),
               "attention score read");
    require_close("Qwen attention score capture", att_score_actual,
                  att_score_expected, ATT_SCORE_KEYS, 2.0e-6f, 2.0e-5f);

    ds4_gpu_tensor_free(t_att_scores);
    ds4_gpu_tensor_free(t_att_head_scores);
    ds4_gpu_tensor_free(t_att_q_last);

    ds4_gpu_tensor_free(t_prep_gated);
    ds4_gpu_tensor_free(t_prep_k);
    ds4_gpu_tensor_free(t_prep_g);
    ds4_gpu_tensor_free(t_prep_q);
    ds4_gpu_tensor_free(t_prep_qg);

    ds4_gpu_tensor_free(t_att_out);
    ds4_gpu_tensor_free(t_att_v);
    ds4_gpu_tensor_free(t_att_k);
    ds4_gpu_tensor_free(t_att_v_src);
    ds4_gpu_tensor_free(t_att_k_src);
    ds4_gpu_tensor_free(t_att_q);
    ds4_gpu_tensor_free(t_rms_out);
    ds4_gpu_tensor_free(t_rms_in);
    ds4_gpu_tensor_free(t_state);
    ds4_gpu_tensor_free(t_conv);
    ds4_gpu_tensor_free(t_out);
    ds4_gpu_tensor_free(t_b);
    ds4_gpu_tensor_free(t_a);
    ds4_gpu_tensor_free(t_z);
    ds4_gpu_tensor_free(t_prepared_qkv);
    ds4_gpu_tensor_free(t_qkv);
    ds4_gpu_cleanup();
    munmap(model, Q_MODEL_BYTES);
    free(actual_state); free(actual_conv); free(actual_b); free(actual_a);
    free(actual_qkv); free(actual); free(state_ref); free(conv_ref);
    free(out_ref); free(b_ref); free(b); free(a_ref); free(a); free(z);
    free(qkv_ref); free(qkv);
    free(att_v_half); free(att_k_half); free(att_actual); free(att_expected);
    free(att_v); free(att_k); free(att_q);
    free(prep_gate_actual); free(prep_gate_ref);
    free(prep_k_actual); free(prep_g_actual); free(prep_q_actual);
    free(prep_k_ref); free(prep_g_ref); free(prep_q_ref);
    free(prep_k); free(prep_qg);
    puts("Qwen3.5 Metal primitive tests: PASS");
    return 0;
}
