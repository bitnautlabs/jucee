#include "../ds4_gpu.h"
#include "../models/ergo/ds4_ergo_gpu.h"
#include "../gguf-tools/quants.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

bool ds4_log_is_tty(FILE *fp) { (void)fp; return false; }

static float ergo_bf(float x) {
    uint16_t bits;
    ds4q_f32_to_bf16_row(&x, &bits, 1);
    return ds4q_bf16_to_f32(bits);
}

static uint16_t ergo_f32_to_bf16(float x) {
    uint16_t bits;
    ds4q_f32_to_bf16_row(&x, &bits, 1);
    return bits;
}

static void poison_tensor(ds4_gpu_tensor *t, size_t n_floats) {
    float *nanbuf = malloc(n_floats * sizeof(float));
    if (!nanbuf) abort();
    for (size_t i = 0; i < n_floats; i++) nanbuf[i] = NAN;
    if (!ds4_gpu_tensor_write(t, 0, nanbuf, n_floats * sizeof(float))) abort();
    free(nanbuf);
}

static int env_disabled(const char *name) {
    const char *v = getenv(name);
    return v && (strcmp(v, "0") == 0 || strcmp(v, "false") == 0 ||
                 strcmp(v, "no") == 0 || strcmp(v, "off") == 0);
}

static void restore_env(const char *name, const char *saved) {
    if (saved) setenv(name, saved, 1);
    else unsetenv(name);
}

static int deq_row_any(uint32_t type, const void *src, float *dst, unsigned W) {
    if (type == DS4Q_TYPE_BF16) {
        const uint16_t *p = src;
        for (unsigned i = 0; i < W; i++) dst[i] = ds4q_bf16_to_f32(p[i]);
        return 1;
    }
    return ds4q_dequantize_row((ds4q_type)type, src, dst, (int64_t)W) ? 1 : 0;
}

static int check_project(uint32_t type, unsigned R, unsigned B, unsigned W) {
    float *src = malloc((size_t)R * W * sizeof(float));
    float *deq = malloc((size_t)R * W * sizeof(float));
    float *x = malloc((size_t)B * W * sizeof(float));
    float *out = malloc((size_t)B * R * sizeof(float));
    float *importance = malloc((size_t)W * sizeof(float));
    const size_t stride = ds4q_row_size((ds4q_type)type, W);
    uint8_t *packed = calloc(R, stride);
    if (!src || !deq || !x || !out || !importance || !packed) return 0;
    for (unsigned i = 0; i < R * W; i++) src[i] = sinf(i * 0.13f) * cosf(i * 0.067f);
    for (unsigned i = 0; i < B * W; i++) {
        x[i] = sinf(i * 0.03f);
        if ((B == 9 || B == 13 || B == 15 || B == 17 || B == 8) && i % W == W - 1) x[i] = 131072.0f;
        if (type == 30 && B >= 3) {
            if (i % 997 == 0) x[i] = 131072.0f;
            x[i] = ergo_bf(x[i]);
        } else if (B >= 9) {
            x[i] = ergo_bf(x[i]);
        }
    }
    for (unsigned i = 0; i < W; i++) importance[i] = 1.0f;
    if (type == 30) {
        ds4q_f32_to_bf16_row(src, (uint16_t *)packed, (int64_t)R * W);
    } else {
        ds4q_quantize_init((ds4q_type)type);
        if (ds4q_quantize_chunk((ds4q_type)type, src, packed, 0, R, W, importance) != R * stride) return 0;
    }
    for (unsigned r = 0; r < R; r++) {
        if (!deq_row_any(type, packed + (size_t)r * stride, deq + (size_t)r * W, W)) return 0;
    }
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc((uint64_t)R * stride);
    ds4_gpu_tensor *input = ds4_gpu_tensor_alloc((uint64_t)B * W * sizeof(float));
    ds4_gpu_tensor *result = ds4_gpu_tensor_alloc((uint64_t)B * R * sizeof(float));
    int ok = w && input && result;
    if (ok) poison_tensor(result, (size_t)B * R);
    ok = ok && ds4_gpu_tensor_write(w, 0, packed, (uint64_t)R * stride) &&
         ds4_gpu_tensor_write(input, 0, x, (uint64_t)B * W * sizeof(float)) &&
         ds4_gpu_ergo_project_tensor(result, w, input, type, W, R, B) &&
         ds4_gpu_tensor_read(result, 0, out, (uint64_t)B * R * sizeof(float));
    double worst = 0.0;
    const int bf_quant = B >= 9 && ds4_gpu_core_moe_mm_relu2_bf16_available() &&
                         !env_disabled("DS4_ERGO_QUANT_MM_BF16") &&
                         (type == 16u || type == 10u || type == 39u) &&
                         (W % 64u) == 0u && (R % 4u) == 0u;
    for (unsigned b = 0; b < B && ok; b++) {
        double abs_x = 0.0;
        for (unsigned k = 0; k < W; k++) abs_x += fabs((double)x[(size_t)b * W + k]);
        for (unsigned r = 0; r < R; r++) {
            double dot = 0.0, abs_sum = 0.0;
            for (unsigned k = 0; k < W; k++) {
                const float wv = bf_quant ? ergo_bf(deq[(size_t)r * W + k]) : deq[(size_t)r * W + k];
                const double term = (double)wv * (double)x[(size_t)b * W + k];
                dot += term;
                abs_sum += fabs(term);
            }
            const double bound = 2e-6 * (1.0 + abs_sum + (type == 10u ? 2.0 * abs_x : 0.0));
            const double err = fabs((double)out[(size_t)b * R + r] - dot);
            if (!isfinite(out[(size_t)b * R + r]) || err > bound) ok = 0;
            if (err > worst) worst = err;
        }
    }
    printf("project type=%u R=%u B=%u W=%u max_err=%.6g: %s\n", type, R, B, W, worst, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(result);
    ds4_gpu_tensor_free(input);
    ds4_gpu_tensor_free(w);
    free(packed);
    free(importance);
    free(out);
    free(x);
    free(deq);
    free(src);
    return ok;
}

static int check_slice_map_type(uint32_t type, unsigned B, unsigned k_w, unsigned out_stride, unsigned out_col0) {
    enum { FULL_K = 768, K_OFF = 256, ROWS = 64 };
    const size_t stride = ds4q_row_size((ds4q_type)type, FULL_K);
    const size_t w_bytes = (size_t)ROWS * stride;
    const size_t map_size = 65536u + w_bytes;
    const uint64_t w_off = 16384u;
    uint8_t *map = calloc(1, map_size);
    float *src = malloc((size_t)ROWS * FULL_K * sizeof(float));
    float *deq = malloc((size_t)ROWS * FULL_K * sizeof(float));
    float *x = malloc((size_t)B * k_w * sizeof(float));
    float *out = malloc((size_t)B * out_stride * sizeof(float));
    float *importance = malloc((size_t)FULL_K * sizeof(float));
    if (!map || !src || !deq || !x || !out || !importance) return 0;
    for (unsigned i = 0; i < ROWS * FULL_K; i++) src[i] = cosf(i * 0.09f) * 0.5f;
    for (unsigned i = 0; i < FULL_K; i++) importance[i] = 1.0f;
    if (type == DS4Q_TYPE_BF16) {
        ds4q_f32_to_bf16_row(src, (uint16_t *)(map + w_off), (int64_t)ROWS * FULL_K);
    } else {
        ds4q_quantize_init((ds4q_type)type);
        if (ds4q_quantize_chunk((ds4q_type)type, src, map + w_off, 0, ROWS, FULL_K, importance) != ROWS * stride)
            return 0;
    }
    for (unsigned r = 0; r < ROWS; r++)
        deq_row_any(type, map + w_off + (size_t)r * stride, deq + (size_t)r * FULL_K, FULL_K);
    for (unsigned i = 0; i < B * k_w; i++) x[i] = ergo_bf(sinf(i * 0.05f) + (i % 131 == 0 ? 131072.0f : 0.0f));
    for (unsigned i = 0; i < B * out_stride; i++) out[i] = 7.25f;

    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)B * k_w * sizeof(float));
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)B * out_stride * sizeof(float));
    int ok = xt && ot &&
             ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(xt, 0, x, (uint64_t)B * k_w * sizeof(float)) &&
             ds4_gpu_tensor_write(ot, 0, out, (uint64_t)B * out_stride * sizeof(float)) &&
             ds4_gpu_ergo_project_slice_map(ot, map, map_size, w_off, w_bytes, xt,
                                            type, FULL_K, K_OFF, k_w, ROWS, out_stride, out_col0, B) &&
             ds4_gpu_tensor_read(ot, 0, out, (uint64_t)B * out_stride * sizeof(float));
    double worst = 0.0;
    for (unsigned b = 0; b < B && ok; b++) {
        for (unsigned c = 0; c < out_stride; c++) {
            const float got = out[(size_t)b * out_stride + c];
            if (c < out_col0 || c >= out_col0 + ROWS) {
                if (got != 7.25f) ok = 0;
                continue;
            }
            const unsigned r = c - out_col0;
            double dot = 0.0, abs_sum = 0.0;
            for (unsigned k = 0; k < k_w; k++) {
                const double term = (double)deq[(size_t)r * FULL_K + K_OFF + k] * (double)x[(size_t)b * k_w + k];
                dot += term;
                abs_sum += fabs(term);
            }
            const double err = fabs((double)got - dot);
            if (!isfinite(got) || err > 2e-6 * (1.0 + abs_sum)) ok = 0;
            if (err > worst) worst = err;
        }
    }
    printf("slice_map type=%u B=%u W=%u stride=%u col0=%u max_err=%.6g: %s\n",
           type, B, k_w, out_stride, out_col0, worst, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(ot);
    ds4_gpu_tensor_free(xt);
    free(importance);
    free(out);
    free(x);
    free(deq);
    free(src);
    free(map);
    return ok;
}

static int check_slice_map(unsigned B, unsigned k_w) {
    return check_slice_map_type(DS4Q_TYPE_BF16, B, k_w, 128u, 32u);
}

static int check_q8_rows_exact_form(unsigned R, unsigned FULL_K, unsigned K_OFF, unsigned k_w, int rows_kernel) {
    enum { MAX_B = 8 };
    const size_t stride = ds4q_row_size(DS4Q_TYPE_Q8_0, FULL_K);
    const size_t part = ds4q_row_size(DS4Q_TYPE_Q8_0, k_w);
    const size_t w_bytes = (size_t)R * stride;
    const size_t map_size = 65536u + w_bytes;
    const uint64_t w_off = 16384u;
    uint8_t *map = calloc(1, map_size);
    uint8_t *packed = calloc(R, part);
    float *src = malloc((size_t)R * FULL_K * sizeof(float));
    float *x = malloc((size_t)MAX_B * k_w * sizeof(float));
    float *one = malloc((size_t)MAX_B * R * sizeof(float));
    float *many = malloc((size_t)MAX_B * R * sizeof(float));
    float *importance = malloc((size_t)FULL_K * sizeof(float));
    float *deq = malloc((size_t)k_w * sizeof(float));
    if (!map || !packed || !src || !x || !one || !many || !importance || !deq) return 0;
    for (unsigned i = 0; i < R * FULL_K; i++) src[i] = sinf(i * 0.011f) * cosf(i * 0.37f);
    for (unsigned i = 0; i < FULL_K; i++) importance[i] = 1.0f;
    for (unsigned i = 0; i < MAX_B * k_w; i++) x[i] = sinf(i * 0.021f) * (i % 211 == 0 ? 131072.0f : 3.0f);
    ds4q_quantize_init(DS4Q_TYPE_Q8_0);
    if (ds4q_quantize_chunk(DS4Q_TYPE_Q8_0, src, map + w_off, 0, R, FULL_K, importance) != R * stride) return 0;
    for (unsigned r = 0; r < R; r++)
        memcpy(packed + (size_t)r * part, map + w_off + (size_t)r * stride + (size_t)K_OFF / 32u * 34u, part);
    ds4_gpu_test_set_flags(rows_kernel ? DS4_GPU_TEST_Q8_ROWS_EVERY_SHAPE : 0u);

    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)R * part);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)MAX_B * k_w * sizeof(float));
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)MAX_B * R * sizeof(float));
    int ok = wt && xt && ot && ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(wt, 0, packed, (uint64_t)R * part);
    for (unsigned b = 0; b < MAX_B && ok; b++) {
        poison_tensor(ot, R);
        ok = ds4_gpu_tensor_write(xt, 0, x + (size_t)b * k_w, (uint64_t)k_w * sizeof(float)) &&
             ds4_gpu_ergo_project_slice_map(ot, map, map_size, w_off, w_bytes, xt,
                                            DS4Q_TYPE_Q8_0, FULL_K, K_OFF, k_w, R, R, 0u, 1u) &&
             ds4_gpu_tensor_read(ot, 0, one + (size_t)b * R, (uint64_t)R * sizeof(float));
    }
    double worst = 0.0;
    for (unsigned r = 0; r < R && ok; r++) {
        if (!ds4q_dequantize_row(DS4Q_TYPE_Q8_0, packed + (size_t)r * part, deq, (int64_t)k_w)) ok = 0;
        for (unsigned b = 0; b < MAX_B && ok; b++) {
            double dot = 0.0, abs_sum = 0.0;
            for (unsigned k = 0; k < k_w; k++) {
                const double term = (double)deq[k] * (double)x[(size_t)b * k_w + k];
                dot += term;
                abs_sum += fabs(term);
            }
            const float got = one[(size_t)b * R + r];
            const double err = fabs((double)got - dot);
            if (!isfinite(got) || err > 2e-5 * (1.0 + abs_sum)) ok = 0;
            if (err > worst) worst = err;
        }
    }
    unsigned bad_rows = 0, bad_pack = 0;
    for (unsigned n = 1; n <= MAX_B && ok; n++) {
        for (int from_pack = 0; from_pack < 2 && ok; from_pack++) {
            poison_tensor(ot, (size_t)n * R);
            ok = ds4_gpu_tensor_write(xt, 0, x, (uint64_t)n * k_w * sizeof(float)) &&
                 (from_pack
                    ? ds4_gpu_ergo_project_tensor(ot, wt, xt, DS4Q_TYPE_Q8_0, k_w, R, n)
                    : ds4_gpu_ergo_project_slice_map(ot, map, map_size, w_off, w_bytes, xt,
                                                     DS4Q_TYPE_Q8_0, FULL_K, K_OFF, k_w, R, R, 0u, n)) &&
                 ds4_gpu_tensor_read(ot, 0, many, (uint64_t)n * R * sizeof(float));
            if (ok && memcmp(many, one, (size_t)n * R * sizeof(float)) != 0) {
                if (from_pack) bad_pack++;
                else bad_rows++;
            }
        }
    }
    ok = ok && bad_rows == 0 && bad_pack == 0;
    ds4_gpu_test_set_flags(0u);
    printf("q8 rows exact%s R=%u K=%u+%u of %u: one row max_err=%.6g, %u row counts differ from it, %u packed: %s\n",
           rows_kernel ? " (rows kernel)" : "", R, K_OFF, k_w, FULL_K, worst, bad_rows, bad_pack, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(ot);
    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(wt);
    free(deq);
    free(importance);
    free(many);
    free(one);
    free(x);
    free(src);
    free(packed);
    free(map);
    return ok;
}

static int check_q8_rows_exact(unsigned R, unsigned FULL_K, unsigned K_OFF, unsigned k_w) {
    return check_q8_rows_exact_form(R, FULL_K, K_OFF, k_w, 0) && check_q8_rows_exact_form(R, FULL_K, K_OFF, k_w, 1);
}

static int check_moe_id_map(uint32_t qt, unsigned src1_rows, unsigned B,
                            unsigned tp_world, unsigned own_first, unsigned own_count) {
    enum { IN_D = 512, OUT_D = 64, N_EXP = 8, K_USED = 2 };
    const size_t row_bytes = ds4q_row_size((ds4q_type)qt, IN_D);
    const size_t exp_bytes = row_bytes * OUT_D;
    const size_t total_w = exp_bytes * N_EXP;
    const uint64_t w_off = 16384u;
    const size_t map_size = w_off + total_w + 16384u;
    uint8_t *map = calloc(1, map_size);
    float *src = malloc((size_t)N_EXP * OUT_D * IN_D * sizeof(float));
    float *deq = malloc((size_t)N_EXP * OUT_D * IN_D * sizeof(float));
    float *imp = malloc((size_t)IN_D * sizeof(float));
    float *x = malloc((size_t)B * src1_rows * IN_D * sizeof(float));
    int32_t *ids = malloc((size_t)B * K_USED * sizeof(int32_t));
    float *out = malloc((size_t)B * K_USED * OUT_D * sizeof(float));
    if (!map || !src || !deq || !imp || !x || !ids || !out) return 0;
    for (unsigned i = 0; i < IN_D; i++) imp[i] = 1.0f;
    ds4q_quantize_init((ds4q_type)qt);
    for (unsigned e = 0; e < N_EXP; e++) {
        float *esrc = src + (size_t)e * OUT_D * IN_D;
        uint8_t *edst = map + w_off + (size_t)e * exp_bytes;
        for (unsigned i = 0; i < OUT_D * IN_D; i++)
            esrc[i] = sinf((float)(e * 97 + i) * 0.11f) * cosf((float)(i + e) * 0.05f);
        if (ds4q_quantize_chunk((ds4q_type)qt, esrc, edst, 0, OUT_D, IN_D, imp) != exp_bytes) return 0;
        for (unsigned r = 0; r < OUT_D; r++)
            ds4q_dequantize_row((ds4q_type)qt, edst + (size_t)r * row_bytes,
                                deq + ((size_t)e * OUT_D + r) * IN_D, IN_D);
    }
    for (unsigned i = 0; i < B * src1_rows * IN_D; i++) {
        x[i] = sinf((float)i * 0.07f);
        if (i % IN_D == IN_D - 1) x[i] = 131072.0f;
    }
    for (unsigned b = 0; b < B; b++) {
        ids[b * K_USED + 0] = (int32_t)((b * 3u) % N_EXP);
        ids[b * K_USED + 1] = (int32_t)((b * 3u + 5u) % N_EXP);
    }
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)B * src1_rows * IN_D * sizeof(float));
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * OUT_D * sizeof(float));
    int ok = xt && it && ot;
    if (ok) poison_tensor(ot, (size_t)B * K_USED * OUT_D);
    ok = ok && ds4_gpu_set_model_map(map, map_size) &&
         ds4_gpu_tensor_write(xt, 0, x, (uint64_t)B * src1_rows * IN_D * sizeof(float)) &&
         ds4_gpu_tensor_write(it, 0, ids, (uint64_t)B * K_USED * sizeof(int32_t)) &&
         ds4_gpu_ergo_moe_id_map(ot, map, map_size, w_off, total_w, xt, it, qt,
                                 IN_D, OUT_D, N_EXP, src1_rows, K_USED, B,
                                 0u, tp_world, own_first, own_count) &&
         ds4_gpu_tensor_read(ot, 0, out, (uint64_t)B * K_USED * OUT_D * sizeof(float));
    double worst = 0.0;
    for (unsigned b = 0; b < B && ok; b++) {
        for (unsigned s = 0; s < K_USED; s++) {
            const unsigned ex = (unsigned)ids[b * K_USED + s];
            const int owned = tp_world <= 1u || (ex >= own_first && ex < own_first + own_count);
            if (!owned) continue;
            const unsigned xrow = src1_rows == 1u ? b : b * K_USED + s;
            double abs_x = 0.0;
            for (unsigned k = 0; k < IN_D; k++) abs_x += fabs((double)x[(size_t)xrow * IN_D + k]);
            for (unsigned r = 0; r < OUT_D; r++) {
                double dot = 0.0, abs_sum = 0.0;
                for (unsigned k = 0; k < IN_D; k++) {
                    const double term = (double)deq[((size_t)ex * OUT_D + r) * IN_D + k] *
                                        (double)x[(size_t)xrow * IN_D + k];
                    dot += term;
                    abs_sum += fabs(term);
                }
                const float got = out[((size_t)b * K_USED + s) * OUT_D + r];
                const double bound = 2e-6 * (1.0 + abs_sum + (qt == 10u ? 2.0 * abs_x : 0.0));
                const double err = fabs((double)got - dot);
                if (!isfinite(got) || err > bound) ok = 0;
                if (err > worst) worst = err;
            }
        }
    }
    printf("moe_id qt=%u s1=%u B=%u tp=%u[%u+%u] max_err=%.6g: %s\n",
           qt, src1_rows, B, tp_world, own_first, own_count, worst, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(ot);
    ds4_gpu_tensor_free(it);
    ds4_gpu_tensor_free(xt);
    free(out);
    free(ids);
    free(x);
    free(imp);
    free(deq);
    free(src);
    free(map);
    return ok;
}

static int check_rows_ops(void) {
    enum { D = 64, B = 3, K = 2, N_EXP = 4 };
    const float eps = 1e-12f;
    const float theta = 2.8284271247461903f;
    float x[B * K * D], aux[B * D], w[N_EXP * D], v[D], prob[B * K], out[B * K * D];
    int32_t ids[B * K];
    for (unsigned i = 0; i < B * K * D; i++) x[i] = sinf((float)i * 0.17f) * 3.0f;
    x[1] = -5.0f;
    x[2] = 400.0f;
    for (unsigned i = 0; i < B * D; i++) aux[i] = cosf((float)i * 0.11f);
    for (unsigned i = 0; i < N_EXP * D; i++) w[i] = 0.8f + 0.3f * sinf((float)i * 0.23f);
    for (unsigned i = 0; i < D; i++) v[i] = 0.25f * sinf((float)i * 0.19f);
    for (unsigned i = 0; i < B * K; i++) {
        ids[i] = (int32_t)(i % N_EXP);
        prob[i] = 0.3f + 0.1f * (float)(i % 3u);
    }

    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(sizeof(x));
    ds4_gpu_tensor *taux = ds4_gpu_tensor_alloc(sizeof(aux));
    ds4_gpu_tensor *tw = ds4_gpu_tensor_alloc(sizeof(w));
    ds4_gpu_tensor *tv = ds4_gpu_tensor_alloc(sizeof(v));
    ds4_gpu_tensor *tprob = ds4_gpu_tensor_alloc(sizeof(prob));
    ds4_gpu_tensor *tids = ds4_gpu_tensor_alloc(sizeof(ids));
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc(sizeof(out));
    int ok = tx && taux && tw && tv && tprob && tids && tout &&
             ds4_gpu_tensor_write(tx, 0, x, sizeof(x)) &&
             ds4_gpu_tensor_write(taux, 0, aux, sizeof(aux)) &&
             ds4_gpu_tensor_write(tw, 0, w, sizeof(w)) &&
             ds4_gpu_tensor_write(tv, 0, v, sizeof(v)) &&
             ds4_gpu_tensor_write(tprob, 0, prob, sizeof(prob)) &&
             ds4_gpu_tensor_write(tids, 0, ids, sizeof(ids));

    const ds4_ergo_args relu_a = { .op = DS4_ERGO_RELU2, .dim = D, .rows = B };
    poison_tensor(tout, B * D);
    ok = ok && ds4_gpu_ergo_rows_tensor(&relu_a, tout, NULL, tx, NULL, NULL, NULL) &&
         ds4_gpu_tensor_read(tout, 0, out, B * D * sizeof(float));
    for (unsigned i = 0; ok && i < B * D; i++) {
        const float a = fmaxf(ergo_bf(x[i]), 0.0f);
        const float ref = ergo_bf(a * a);
        if (out[i] != ref) ok = 0;
    }

    const ds4_ergo_args mix_a = { .op = DS4_ERGO_MIX, .dim = D, .rows = B, .eps = eps };
    poison_tensor(tout, B * D);
    ok = ok && ds4_gpu_ergo_rows_tensor(&mix_a, tout, taux, tx, tw, tv, NULL) &&
         ds4_gpu_tensor_read(tout, 0, out, B * D * sizeof(float));
    for (unsigned r = 0; ok && r < B; r++) {
        double ss = 0.0;
        for (unsigned i = 0; i < D; i++) {
            const float a = ergo_bf(x[r * D + i]);
            ss += (double)a * a;
        }
        const float inv = 1.0f / sqrtf((float)(ss / D) + eps);
        for (unsigned i = 0; i < D; i++) {
            const float norm = ergo_bf(x[r * D + i]) * inv * w[i];
            const float g = v[i], br = 1.0f / (1.0f + expf(-g));
            const float ref = norm * br + aux[r * D + i] * sqrtf((1.0f + br) / (1.0f + expf(g)));
            if (fabsf(out[r * D + i] - ref) > 1e-5f) ok = 0;
        }
    }

    const ds4_ergo_args route_a = {
        .op = DS4_ERGO_ROUTE, .dim = D, .rows = B * K, .used = 1u,
        .kv0 = 1u, .kv_stride = 2u, .eps = eps, .theta = theta,
    };
    poison_tensor(tout, B * K * D);
    ok = ok && ds4_gpu_ergo_rows_tensor(&route_a, tout, NULL, tx, tw, tprob, tids) &&
         ds4_gpu_tensor_read(tout, 0, out, B * K * D * sizeof(float));
    for (unsigned r = 0; ok && r < B * K; r++) {
        const int ex = ids[r];
        if (ex < 1 || ex >= 3) {
            for (unsigned i = 0; i < D; i++) if (out[r * D + i] != 0.0f) ok = 0;
            continue;
        }
        double ss = 0.0;
        for (unsigned i = 0; i < D; i++) {
            const float a = ergo_bf(x[r * D + i]);
            ss += (double)a * a;
        }
        const float inv = 1.0f / sqrtf((float)(ss / D) + eps);
        const float sc = ergo_bf(prob[r] * theta);
        for (unsigned i = 0; i < D; i++) {
            const float norm = ergo_bf(x[r * D + i]) * inv * w[(size_t)ex * D + i];
            const float ref = ergo_bf(norm) * sc;
            if (fabsf(out[r * D + i] - ref) > 2e-5f * (1.0f + fabsf(ref))) ok = 0;
        }
    }

    const ds4_ergo_args sum3_a = { .op = DS4_ERGO_SUM, .dim = D, .rows = B, .expert = 3u, .used = K };
    poison_tensor(taux, B * D);
    ok = ok && ds4_gpu_ergo_rows_tensor(&sum3_a, taux, NULL, tout, NULL, NULL, NULL) &&
         ds4_gpu_tensor_read(taux, 0, aux, B * D * sizeof(float));
    for (unsigned b = 0; ok && b < B; b++) {
        for (unsigned i = 0; i < D; i++) {
            const float ref = out[(b * K + 0) * D + i] + out[(b * K + 1) * D + i];
            if (fabsf(aux[b * D + i] - ref) > 1e-6f) ok = 0;
        }
    }

    enum { H = 2, HK = 1, HD = 32, CAP = 4, T = 5 };
    float qkv[T * (H + 2 * HK) * HD], qn[HD], kn[HD], rope[T * HD], attn_out[T * H * HD];
    for (unsigned i = 0; i < T * (H + 2 * HK) * HD; i++) qkv[i] = sinf((float)i * 0.13f);
    for (unsigned i = 0; i < HD; i++) { qn[i] = 1.0f + 0.01f * i; kn[i] = 0.9f + 0.01f * i; }
    for (unsigned t = 0; t < T; t++) {
        for (unsigned j = 0; j < HD; j += 2) {
            const double ph = (double)t / pow(10000.0, (double)j / HD);
            rope[t * HD + j] = (float)cos(ph);
            rope[t * HD + j + 1] = (float)sin(ph);
        }
    }
    ds4_gpu_tensor *tqkv = ds4_gpu_tensor_alloc(sizeof(qkv));
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(T * H * HD * sizeof(float));
    ds4_gpu_tensor *tattn = ds4_gpu_tensor_alloc(sizeof(attn_out));
    ds4_gpu_tensor *tkv = ds4_gpu_tensor_alloc(2u * HK * CAP * HD * sizeof(uint16_t));
    ds4_gpu_tensor *tqn = ds4_gpu_tensor_alloc(sizeof(qn));
    ds4_gpu_tensor *tkn = ds4_gpu_tensor_alloc(sizeof(kn));
    ds4_gpu_tensor *trope = ds4_gpu_tensor_alloc(sizeof(rope));
    ok = ok && tqkv && tq && tattn && tkv && tqn && tkn && trope &&
         ds4_gpu_tensor_write(tqkv, 0, qkv, sizeof(qkv)) &&
         ds4_gpu_tensor_write(tqn, 0, qn, sizeof(qn)) &&
         ds4_gpu_tensor_write(tkn, 0, kn, sizeof(kn)) &&
         ds4_gpu_tensor_write(trope, 0, rope, sizeof(rope));
    uint16_t kcache[HK * CAP * HD], vcache[HK * CAP * HD];
    memset(kcache, 0, sizeof(kcache));
    memset(vcache, 0, sizeof(vcache));
    float qref[T * H * HD];
    for (unsigned t = 0; ok && t < T; t++) {
        ds4_ergo_args pa = {
            .op = DS4_ERGO_PREP, .rows = H + 2 * HK, .heads = H, .kv_heads = HK, .head_dim = HD,
            .pos = t, .cap = CAP, .window = 3u, .eps = eps,
        };
        ds4_gpu_tensor *one_qkv = ds4_gpu_tensor_alloc((H + 2 * HK) * HD * sizeof(float));
        ds4_gpu_tensor *one_q = ds4_gpu_tensor_alloc(H * HD * sizeof(float));
        ds4_gpu_tensor *one_rope = ds4_gpu_tensor_alloc(HD * sizeof(float));
        ds4_gpu_tensor *one_out = ds4_gpu_tensor_alloc(H * HD * sizeof(float));
        ok = one_qkv && one_q && one_rope && one_out &&
             ds4_gpu_tensor_write(one_qkv, 0, qkv + t * (H + 2 * HK) * HD, (H + 2 * HK) * HD * sizeof(float)) &&
             ds4_gpu_tensor_write(one_rope, 0, rope + t * HD, HD * sizeof(float)) &&
             ds4_gpu_ergo_rows_tensor(&pa, one_q, tkv, one_qkv, tqn, tkn, one_rope);
        pa.op = DS4_ERGO_ATTN;
        pa.rows = H;
        ok = ok && ds4_gpu_ergo_rows_tensor(&pa, one_out, tkv, one_q, NULL, NULL, NULL) &&
             ds4_gpu_tensor_read(one_out, 0, attn_out + t * H * HD, H * HD * sizeof(float));
        ds4_gpu_tensor_free(one_out);
        ds4_gpu_tensor_free(one_rope);
        ds4_gpu_tensor_free(one_q);
        ds4_gpu_tensor_free(one_qkv);
        const float *row = qkv + t * (H + 2 * HK) * HD;
        for (unsigned i = 0; i < HD; i++)
            vcache[(t % CAP) * HD + i] = ergo_f32_to_bf16(row[(H + HK) * HD + i]);
        for (unsigned h = 0; h < H + HK; h++) {
            const float *src = row + h * HD;
            const float *nw = h < H ? qn : kn;
            double ss = 0.0;
            for (unsigned i = 0; i < HD; i++) { const float a = ergo_bf(src[i]); ss += (double)a * a; }
            const float inv = 1.0f / sqrtf((float)(ss / HD) + eps);
            float tmp[HD];
            for (unsigned i = 0; i < HD; i++) tmp[i] = ergo_bf(ergo_bf(src[i]) * inv * nw[i]);
            for (unsigned j = 0; j < HD; j += 2) {
                const float c = rope[t * HD + j], s = rope[t * HD + j + 1];
                const float r0 = ergo_bf(tmp[j] * c - tmp[j + 1] * s);
                const float r1 = ergo_bf(tmp[j] * s + tmp[j + 1] * c);
                if (h < H) {
                    qref[(t * H + h) * HD + j] = r0;
                    qref[(t * H + h) * HD + j + 1] = r1;
                } else {
                    kcache[(t % CAP) * HD + j] = ergo_f32_to_bf16(r0);
                    kcache[(t % CAP) * HD + j + 1] = ergo_f32_to_bf16(r1);
                }
            }
        }
        const unsigned start = t >= 3u ? t - 2u : 0u;
        const float scale = 1.0f / sqrtf((float)HD);
        for (unsigned h = 0; ok && h < H; h++) {
            float sc[T], mx = -INFINITY;
            for (unsigned p = start; p <= t; p++) {
                double dot = 0.0;
                for (unsigned i = 0; i < HD; i++)
                    dot += (double)qref[(t * H + h) * HD + i] *
                           (double)ds4q_bf16_to_f32(kcache[(p % CAP) * HD + i]);
                sc[p] = (float)dot * scale;
                if (sc[p] > mx) mx = sc[p];
            }
            double den = 0.0;
            for (unsigned p = start; p <= t; p++) { sc[p] = expf(sc[p] - mx); den += sc[p]; }
            for (unsigned i = 0; i < HD; i++) {
                double acc = 0.0;
                for (unsigned p = start; p <= t; p++)
                    acc += (sc[p] / den) * (double)ds4q_bf16_to_f32(vcache[(p % CAP) * HD + i]);
                const float ref_v = ergo_bf((float)acc);
                if (fabsf(attn_out[(t * H + h) * HD + i] - ref_v) > 1e-2f * (1.0f + fabsf(ref_v))) ok = 0;
            }
        }
    }
    printf("rows_ops (RELU2/MIX/ROUTE+TP/SUM/PREP+ATTN+SWA): %s\n", ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(trope);
    ds4_gpu_tensor_free(tkn);
    ds4_gpu_tensor_free(tqn);
    ds4_gpu_tensor_free(tkv);
    ds4_gpu_tensor_free(tattn);
    ds4_gpu_tensor_free(tq);
    ds4_gpu_tensor_free(tqkv);
    ds4_gpu_tensor_free(tout);
    ds4_gpu_tensor_free(tids);
    ds4_gpu_tensor_free(tprob);
    ds4_gpu_tensor_free(tv);
    ds4_gpu_tensor_free(tw);
    ds4_gpu_tensor_free(taux);
    ds4_gpu_tensor_free(tx);
    return ok;
}

static int check_dspark_causal_attn(void) {
    enum { N_BLK = 5, H = 4, HK = 2, HD = 64, RING = 8, POS = 10, CTX_LO = 4, N_CTX = 6, WIN = 5 };
    const uint32_t A = H * HD, KV = HK * HD;
    float q[N_BLK * A], bk[N_BLK * KV], bv[N_BLK * KV];
    float rk[RING * KV], rv[RING * KV], out[N_BLK * A];
    for (unsigned i = 0; i < N_BLK * A; i++) q[i] = sinf((float)i * 0.17f) * 0.5f;
    for (unsigned i = 0; i < N_BLK * KV; i++) {
        bk[i] = cosf((float)i * 0.13f) * 0.5f;
        bv[i] = sinf((float)i * 0.21f) * 0.5f;
    }
    for (unsigned i = 0; i < RING * KV; i++) {
        rk[i] = sinf((float)i * 0.09f) * 0.5f;
        rv[i] = cosf((float)i * 0.11f) * 0.5f;
    }
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(sizeof(q));
    ds4_gpu_tensor *tbk = ds4_gpu_tensor_alloc(sizeof(bk));
    ds4_gpu_tensor *tbv = ds4_gpu_tensor_alloc(sizeof(bv));
    ds4_gpu_tensor *trk = ds4_gpu_tensor_alloc(sizeof(rk));
    ds4_gpu_tensor *trv = ds4_gpu_tensor_alloc(sizeof(rv));
    ds4_gpu_tensor *tsc = ds4_gpu_tensor_alloc((uint64_t)N_BLK * H * (N_CTX + N_BLK) * sizeof(float));
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc(sizeof(out));
    int ok = tq && tbk && tbv && trk && trv && tsc && tout &&
             ds4_gpu_tensor_write(tq, 0, q, sizeof(q)) &&
             ds4_gpu_tensor_write(tbk, 0, bk, sizeof(bk)) &&
             ds4_gpu_tensor_write(tbv, 0, bv, sizeof(bv)) &&
             ds4_gpu_tensor_write(trk, 0, rk, sizeof(rk)) &&
             ds4_gpu_tensor_write(trv, 0, rv, sizeof(rv));
    const float scale = 1.0f / sqrtf((float)HD);
    for (int causal = 0; causal <= 1 && ok; causal++) {
        poison_tensor(tout, N_BLK * A);
        ok = ds4_gpu_begin_commands() &&
             ds4_gpu_dflash_attention_causal_tensor(tout, tsc, tq, tbk, tbv, trk, trv,
                                                    N_BLK, H, HK, HD, RING, POS, CTX_LO, N_CTX,
                                                    WIN, causal != 0) &&
             ds4_gpu_end_commands() &&
             ds4_gpu_tensor_read(tout, 0, out, sizeof(out));
        double worst = 0.0;
        for (unsigned r = 0; r < N_BLK && ok; r++) {
            for (unsigned h = 0; h < H; h++) {
                const unsigned kvh = h / (H / HK);
                const unsigned n_tot = N_CTX + N_BLK;
                float sc[N_CTX + N_BLK];
                float mx = -INFINITY;
                for (unsigned k = 0; k < n_tot; k++) {
                    if (k < N_CTX) {
                        const unsigned kp = CTX_LO + k;
                        const unsigned qp = POS + r;
                        if (qp - kp >= WIN) { sc[k] = -INFINITY; continue; }
                        const float *kvp = rk + (size_t)(kp % RING) * KV + (size_t)kvh * HD;
                        double dot = 0.0;
                        for (unsigned d = 0; d < HD; d++) dot += (double)q[r * A + h * HD + d] * kvp[d];
                        sc[k] = (float)dot * scale;
                    } else {
                        const unsigned bkey = k - N_CTX;
                        if (causal && bkey > r) { sc[k] = -INFINITY; continue; }
                        const float *kvp = bk + (size_t)bkey * KV + (size_t)kvh * HD;
                        double dot = 0.0;
                        for (unsigned d = 0; d < HD; d++) dot += (double)q[r * A + h * HD + d] * kvp[d];
                        sc[k] = (float)dot * scale;
                    }
                    if (sc[k] > mx) mx = sc[k];
                }
                double den = 0.0;
                for (unsigned k = 0; k < n_tot; k++) {
                    sc[k] = sc[k] > -INFINITY ? expf(sc[k] - mx) : 0.0f;
                    den += sc[k];
                }
                for (unsigned d = 0; d < HD; d++) {
                    double acc = 0.0;
                    for (unsigned k = 0; k < n_tot; k++) {
                        if (sc[k] == 0.0f) continue;
                        const float *vp = k < N_CTX
                            ? rv + (size_t)((CTX_LO + k) % RING) * KV + (size_t)kvh * HD
                            : bv + (size_t)(k - N_CTX) * KV + (size_t)kvh * HD;
                        acc += (sc[k] / den) * vp[d];
                    }
                    const float got = out[r * A + h * HD + d];
                    const double err = fabs((double)got - acc);
                    if (!isfinite(got) || err > 1e-5) ok = 0;
                    if (err > worst) worst = err;
                }
            }
        }
        printf("dflash_attention causal=%d max_err=%.6g: %s\n", causal, worst, ok ? "ok" : "FAIL");
    }
    ds4_gpu_tensor_free(tout);
    ds4_gpu_tensor_free(tsc);
    ds4_gpu_tensor_free(trv);
    ds4_gpu_tensor_free(trk);
    ds4_gpu_tensor_free(tbv);
    ds4_gpu_tensor_free(tbk);
    ds4_gpu_tensor_free(tq);
    return ok;
}

static int check_dflash_flash_attn_case(uint32_t rows, uint32_t H, uint32_t HK, uint32_t HD,
                                        uint32_t cap, uint32_t block_pos, uint32_t ctx_lo,
                                        uint32_t n_ctx, uint32_t window, bool causal, bool kv_bf16) {
    const uint32_t A = H * HD, KV = HK * HD;
    const size_t q_n = (size_t)rows * A;
    const size_t bk_n = (size_t)rows * KV;
    const size_t r_n = (size_t)cap * KV;
    float *q = malloc(q_n * sizeof(float));
    float *bk = malloc(bk_n * sizeof(float));
    float *bv = malloc(bk_n * sizeof(float));
    float *rk = malloc(r_n * sizeof(float));
    float *rv = malloc(r_n * sizeof(float));
    float *out = malloc(q_n * sizeof(float));
    float *ref_gpu = NULL;
    if (!q || !bk || !bv || !rk || !rv || !out) return 0;
    for (size_t i = 0; i < q_n; i++) q[i] = sinf((float)((i % 7919u) + 1u) * 0.17f) * 0.45f;
    for (size_t i = 0; i < bk_n; i++) {
        bk[i] = cosf((float)((i % 6151u) + 1u) * 0.13f) * 0.45f;
        bv[i] = sinf((float)((i % 5003u) + 1u) * 0.21f) * 0.45f;
    }
    for (size_t i = 0; i < r_n; i++) {
        const float kv_v = sinf((float)((i % 9973u) + 1u) * 0.09f + (float)(i / 9973u) * 0.37f) * 0.45f;
        const float vv_v = cosf((float)((i % 8191u) + 1u) * 0.11f + (float)(i / 8191u) * 0.29f) * 0.45f;
        rk[i] = kv_v;
        rv[i] = vv_v;
    }
    const size_t ring_elem_bytes = kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(q_n * sizeof(float));
    ds4_gpu_tensor *tbk = ds4_gpu_tensor_alloc(bk_n * sizeof(float));
    ds4_gpu_tensor *tbv = ds4_gpu_tensor_alloc(bk_n * sizeof(float));
    ds4_gpu_tensor *trk = ds4_gpu_tensor_alloc(r_n * ring_elem_bytes);
    ds4_gpu_tensor *trv = ds4_gpu_tensor_alloc(r_n * ring_elem_bytes);
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc(q_n * sizeof(float));
    int ok = tq && tbk && tbv && trk && trv && tout &&
             ds4_gpu_tensor_write(tq, 0, q, q_n * sizeof(float)) &&
             ds4_gpu_tensor_write(tbk, 0, bk, bk_n * sizeof(float)) &&
             ds4_gpu_tensor_write(tbv, 0, bv, bk_n * sizeof(float));
    if (ok) {
        if (kv_bf16) {
            const uint32_t chunk = cap > 512u ? 512u : cap;
            ds4_gpu_tensor *ck = ds4_gpu_tensor_alloc((uint64_t)chunk * KV * sizeof(float));
            ds4_gpu_tensor *cv = ds4_gpu_tensor_alloc((uint64_t)chunk * KV * sizeof(float));
            ok = ck && cv;
            for (uint32_t off = 0u; ok && off < cap; off += chunk) {
                const uint32_t step = cap - off > chunk ? chunk : cap - off;
                ok = ds4_gpu_tensor_write(ck, 0, rk + (size_t)off * KV, (uint64_t)step * KV * sizeof(float)) &&
                     ds4_gpu_tensor_write(cv, 0, rv + (size_t)off * KV, (uint64_t)step * KV * sizeof(float)) &&
                     ds4_gpu_begin_commands() &&
                     ds4_gpu_dflash_store_kv_bf16_tensor(trk, trv, ck, cv, step, HK, HD, off, cap) &&
                     ds4_gpu_end_commands();
            }
            ds4_gpu_tensor_free(cv);
            ds4_gpu_tensor_free(ck);
            for (size_t i = 0; i < r_n; i++) {
                rk[i] = ergo_bf(rk[i]);
                rv[i] = ergo_bf(rv[i]);
            }
        } else {
            ok = ds4_gpu_tensor_write(trk, 0, rk, r_n * sizeof(float)) &&
                 ds4_gpu_tensor_write(trv, 0, rv, r_n * sizeof(float));
        }
    }
    if (ok) poison_tensor(tout, q_n);
    ok = ok && ds4_gpu_begin_commands() &&
         ds4_gpu_dflash_attention_flash_tensor(tout, tq, tbk, tbv, trk, trv,
                                               rows, H, HK, HD, cap, block_pos, ctx_lo, n_ctx,
                                               window, causal, kv_bf16) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(tout, 0, out, q_n * sizeof(float));

    double gpu_diff = 0.0;
    double ms_legacy = 0.0, ms_flash = 0.0;
    if (ok && !kv_bf16) {
        const uint32_t n_keys = n_ctx + rows;
        ds4_gpu_tensor *tsc = ds4_gpu_tensor_alloc((uint64_t)rows * H * n_keys * sizeof(float));
        ds4_gpu_tensor *tref = ds4_gpu_tensor_alloc(q_n * sizeof(float));
        ref_gpu = malloc(q_n * sizeof(float));
        ok = tsc && tref && ref_gpu;
        if (ok) {
            poison_tensor(tref, q_n);
            ok = ds4_gpu_begin_commands() &&
                 ds4_gpu_dflash_attention_causal_tensor(tref, tsc, tq, tbk, tbv, trk, trv,
                                                        rows, H, HK, HD, cap, block_pos, ctx_lo, n_ctx,
                                                        window, causal) &&
                 ds4_gpu_end_commands() &&
                 ds4_gpu_tensor_read(tref, 0, ref_gpu, q_n * sizeof(float));
            for (size_t i = 0; ok && i < q_n; i++) {
                const double e = fabs((double)out[i] - (double)ref_gpu[i]);
                if (!isfinite(out[i]) || e > 2e-5 * (1.0 + fabs((double)ref_gpu[i]))) ok = 0;
                if (e > gpu_diff) gpu_diff = e;
            }
            if (ok && (n_ctx >= 2047u)) {
                const int iters = n_ctx >= 16384u ? 5 : 10;
                const double t0 = now_ms();
                if (ds4_gpu_begin_commands()) {
                    for (int it = 0; ok && it < iters; it++)
                        ok = ds4_gpu_dflash_attention_causal_tensor(tref, tsc, tq, tbk, tbv, trk, trv,
                                                                    rows, H, HK, HD, cap, block_pos, ctx_lo, n_ctx,
                                                                    window, causal);
                    const int end_ok = ds4_gpu_end_commands();
                    ok = ok && end_ok;
                } else {
                    ok = 0;
                }
                ms_legacy = (now_ms() - t0) / iters;
                const double t1 = now_ms();
                if (ok && ds4_gpu_begin_commands()) {
                    for (int it = 0; ok && it < iters; it++)
                        ok = ds4_gpu_dflash_attention_flash_tensor(tout, tq, tbk, tbv, trk, trv,
                                                                   rows, H, HK, HD, cap, block_pos, ctx_lo, n_ctx,
                                                                   window, causal, false);
                    const int end_ok = ds4_gpu_end_commands();
                    ok = ok && end_ok;
                } else {
                    ok = 0;
                }
                ms_flash = (now_ms() - t1) / iters;
            }
        }
        ds4_gpu_tensor_free(tref);
        ds4_gpu_tensor_free(tsc);
    } else if (ok && kv_bf16 && n_ctx >= 16384u) {
        const int iters = 5;
        const double t1 = now_ms();
        if (ds4_gpu_begin_commands()) {
            for (int it = 0; ok && it < iters; it++)
                ok = ds4_gpu_dflash_attention_flash_tensor(tout, tq, tbk, tbv, trk, trv,
                                                           rows, H, HK, HD, cap, block_pos, ctx_lo, n_ctx,
                                                           window, causal, true);
            const int end_ok = ds4_gpu_end_commands();
            ok = ok && end_ok;
        } else {
            ok = 0;
        }
        ms_flash = (now_ms() - t1) / iters;
    }

    double worst = 0.0;
    const double scale = 1.0 / sqrt((double)HD);
    const uint32_t n_tot = n_ctx + rows;
    double *sc = malloc((size_t)n_tot * sizeof(double));
    if (!sc) ok = 0;
    const uint32_t h_step = n_ctx >= 4096u ? 7u : 1u;
    for (uint32_t r = 0; r < rows && ok; r++) {
        for (uint32_t h = 0; h < H && ok; h += h_step) {
            const uint32_t kvh = h / (H / HK);
            double mx = -INFINITY;
            for (uint32_t k = 0; k < n_tot; k++) {
                if (k < n_ctx) {
                    const uint32_t kp = ctx_lo + k;
                    const uint32_t qp = block_pos + r;
                    if (window && qp - kp >= window) { sc[k] = -INFINITY; continue; }
                    const float *kvp = rk + (size_t)(kp % cap) * KV + (size_t)kvh * HD;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; d++) dot += (double)q[(size_t)r * A + (size_t)h * HD + d] * kvp[d];
                    sc[k] = dot * scale;
                } else {
                    const uint32_t bkey = k - n_ctx;
                    if (causal && bkey > r) { sc[k] = -INFINITY; continue; }
                    const float *kvp = bk + (size_t)bkey * KV + (size_t)kvh * HD;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; d++) dot += (double)q[(size_t)r * A + (size_t)h * HD + d] * kvp[d];
                    sc[k] = dot * scale;
                }
                if (sc[k] > mx) mx = sc[k];
            }
            double den = 0.0;
            for (uint32_t k = 0; k < n_tot; k++) {
                sc[k] = sc[k] > -INFINITY ? exp(sc[k] - mx) : 0.0;
                den += sc[k];
            }
            for (uint32_t d = 0; d < HD; d++) {
                double acc = 0.0;
                for (uint32_t k = 0; k < n_tot; k++) {
                    if (sc[k] == 0.0) continue;
                    const float *vp = k < n_ctx
                        ? rv + (size_t)((ctx_lo + k) % cap) * KV + (size_t)kvh * HD
                        : bv + (size_t)(k - n_ctx) * KV + (size_t)kvh * HD;
                    acc += (sc[k] / den) * vp[d];
                }
                const float got = out[(size_t)r * A + (size_t)h * HD + d];
                const double err = fabs((double)got - acc);
                const double tol = kv_bf16 && !env_disabled("DS4_DFLASH_ATTN_NAX")
                    ? 2e-3 * (1.0 + fabs(acc)) : 2e-5 * (1.0 + fabs(acc));
                if (!isfinite(got) || err > tol) ok = 0;
                if (err > worst) worst = err;
            }
        }
    }
    for (size_t i = 0; ok && i < q_n; i++) {
        if (!isfinite(out[i])) ok = 0;
    }
    printf("dflash_flash rows=%u H=%u/%u D=%u pos=%u ctx=%u/%u win=%u c=%d bf16=%d err=%.3g",
           rows, H, HK, HD, block_pos, n_ctx, cap, window, causal ? 1 : 0, kv_bf16 ? 1 : 0, worst);
    if (!kv_bf16) printf(" gpu_diff=%.3g", gpu_diff);
    if (ms_flash > 0.0 && ms_legacy > 0.0)
        printf(" (%.3f ms vs %.3f ms, %.2fx)", ms_flash, ms_legacy, ms_legacy / ms_flash);
    else if (ms_flash > 0.0)
        printf(" (%.3f ms)", ms_flash);
    printf(": %s\n", ok ? "ok" : "FAIL");
    free(sc);
    free(ref_gpu);
    ds4_gpu_tensor_free(tout);
    ds4_gpu_tensor_free(trv);
    ds4_gpu_tensor_free(trk);
    ds4_gpu_tensor_free(tbv);
    ds4_gpu_tensor_free(tbk);
    ds4_gpu_tensor_free(tq);
    free(out);
    free(rv);
    free(rk);
    free(bv);
    free(bk);
    free(q);
    return ok;
}

static int check_dspark_markov_bias(void) {
    enum { E = 256, R = 16, V = 130, BLK = 4 };
    const float bias = 0.375f;
    const uint64_t mk_bytes = (uint64_t)V * R * sizeof(uint16_t);
    const uint64_t conf_bytes = (uint64_t)(E + R) * sizeof(float);
    const uint64_t off_w1 = 16384u;
    const uint64_t off_w2 = off_w1 + ((mk_bytes + 16383u) / 16384u) * 16384u;
    const uint64_t off_cf = off_w2 + ((mk_bytes + 16383u) / 16384u) * 16384u;
    const size_t map_size = (size_t)(off_cf + conf_bytes + 16384u);
    uint8_t *map = calloc(1, map_size);
    float *h = malloc((size_t)BLK * E * sizeof(float));
    float *logits = malloc((size_t)BLK * V * sizeof(float));
    if (!map || !h || !logits) return 0;
    uint16_t *w1 = (uint16_t *)(map + off_w1);
    uint16_t *w2 = (uint16_t *)(map + off_w2);
    float *cf = (float *)(map + off_cf);
    for (unsigned i = 0; i < V * R; i++) {
        w1[i] = ergo_f32_to_bf16(sinf((float)i * 0.19f) * 0.4f);
        w2[i] = ergo_f32_to_bf16(cosf((float)i * 0.23f) * 0.4f);
    }
    for (unsigned i = 0; i < E + R; i++) cf[i] = sinf((float)i * 0.07f) * 0.05f;
    for (unsigned d = 0; d < BLK; d++) {
        const float scale = (float)(BLK - d) * 0.5f;
        for (unsigned i = 0; i < E; i++) h[d * E + i] = scale * cf[i];
        for (unsigned v = 0; v < V; v++) logits[d * V + v] = sinf((float)(d * V + v) * 0.31f);
    }
    int ref_toks[BLK];
    float ref_conf[BLK];
    int prev = 7;
    for (unsigned d = 0; d < BLK; d++) {
        double c = (double)bias;
        for (unsigned i = 0; i < E; i++) c += (double)cf[i] * h[d * E + i];
        for (unsigned r = 0; r < R; r++) c += (double)cf[E + r] * ds4q_bf16_to_f32(w1[(size_t)prev * R + r]);
        ref_conf[d] = (float)c;
        float best = -INFINITY;
        int pick = 0;
        for (unsigned v = 0; v < V; v++) {
            double dot = 0.0;
            for (unsigned r = 0; r < R; r++)
                dot += (double)ds4q_bf16_to_f32(w2[(size_t)v * R + r]) * ds4q_bf16_to_f32(w1[(size_t)prev * R + r]);
            const float s = logits[d * V + v] + (float)dot;
            if (s > best) { best = s; pick = (int)v; }
        }
        ref_toks[d] = pick;
        prev = pick;
    }

    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(4096u);
    ds4_gpu_tensor *part = ds4_gpu_tensor_alloc((uint64_t)ds4_gpu_dspark_draft_bf16_partials(V) * 2u * sizeof(float));
    ds4_gpu_tensor *th = ds4_gpu_tensor_alloc((uint64_t)BLK * E * sizeof(float));
    ds4_gpu_tensor *tl = ds4_gpu_tensor_alloc((uint64_t)BLK * V * sizeof(float));
    int ok = st && part && th && tl &&
             ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(th, 0, h, (uint64_t)BLK * E * sizeof(float)) &&
             ds4_gpu_tensor_write(tl, 0, logits, (uint64_t)BLK * V * sizeof(float));

    struct { int32_t prev; uint32_t stopped; uint32_t produced; float conf0; uint32_t stop_next; int32_t tokens[15]; } head;
    ds4_gpu_dspark_draft_set_rule(0.0f, 0.0f, 0.0f);
    ds4_gpu_dspark_draft_set_bias(bias);
    ok = ok && ds4_gpu_begin_commands() &&
         ds4_gpu_dspark_draft_markov_bf16_tensor(st, part, th, tl, map, map_size,
                                                 off_w1, off_w2, off_cf,
                                                 E, R, V, BLK, 7, -1e30f, BLK, -1e30f) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(st, 0, &head, sizeof(head)) &&
         head.produced == BLK && fabsf(head.conf0 - ref_conf[0]) < 1e-4f;
    for (unsigned d = 0; ok && d < BLK; d++) if (head.tokens[d] != ref_toks[d]) ok = 0;

    const float mid_thr = 0.5f * (ref_conf[1] + ref_conf[2]);
    ok = ok && ref_conf[1] > mid_thr && ref_conf[2] < mid_thr &&
         ds4_gpu_begin_commands() &&
         ds4_gpu_dspark_draft_markov_bf16_tensor(st, part, th, tl, map, map_size,
                                                 off_w1, off_w2, off_cf,
                                                 E, R, V, BLK, 7, mid_thr, 0u, mid_thr) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(st, 0, &head, sizeof(head)) &&
         head.produced == 2u && head.tokens[0] == ref_toks[0] && head.tokens[1] == ref_toks[1];

    const float hi_thr = ref_conf[0] + 0.1f;
    ok = ok && ds4_gpu_begin_commands() &&
         ds4_gpu_dspark_draft_markov_bf16_tensor(st, part, th, tl, map, map_size,
                                                 off_w1, off_w2, off_cf,
                                                 E, R, V, BLK, 7, hi_thr, 0u, hi_thr) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(st, 0, &head, sizeof(head)) &&
         head.produced == 0u;
    ds4_gpu_dspark_draft_set_bias(0.0f);

    printf("dspark_markov_bf16 (bias=%.3f full+early_stop+zero): %s\n", bias, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(tl);
    ds4_gpu_tensor_free(th);
    ds4_gpu_tensor_free(part);
    ds4_gpu_tensor_free(st);
    free(logits);
    free(h);
    free(map);
    return ok;
}

static int check_ergo_fast_attn_case(uint32_t B, uint32_t H, uint32_t HK, uint32_t HD,
                                     uint32_t pos, uint32_t cap, uint32_t window,
                                     uint32_t kv0, uint32_t kvs) {
    const size_t q_n = (size_t)B * H * HD;
    const size_t kv_n = (size_t)2u * kvs * cap * HD;
    float *q = malloc(q_n * sizeof(float));
    float *out = malloc(q_n * sizeof(float));
    uint16_t *kv = malloc(kv_n * sizeof(uint16_t));
    if (!q || !out || !kv) return 0;
    for (size_t i = 0; i < q_n; i++) q[i] = ergo_bf(sinf((float)i * 0.11f) * 0.6f);
    for (size_t i = 0; i < kv_n; i++) kv[i] = ergo_f32_to_bf16(cosf((float)(i % 4099u) * 0.07f + (float)(i / 4099u) * 0.19f) * 0.5f);
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(q_n * sizeof(float));
    ds4_gpu_tensor *tkv = ds4_gpu_tensor_alloc(kv_n * sizeof(uint16_t));
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc(q_n * sizeof(float));
    int ok = tq && tkv && tout;
    if (ok) poison_tensor(tout, q_n);
    const ds4_ergo_args args = {
        .op = DS4_ERGO_ATTN, .dim = H * HD, .rows = B * H,
        .heads = H, .kv_heads = HK, .head_dim = HD,
        .pos = pos, .cap = cap, .window = window,
        .kv0 = kv0, .kv_stride = kvs,
    };
    ok = ok && ds4_gpu_tensor_write(tq, 0, q, q_n * sizeof(float)) &&
         ds4_gpu_tensor_write(tkv, 0, kv, kv_n * sizeof(uint16_t)) &&
         ds4_gpu_begin_commands() &&
         ds4_gpu_ergo_rows_tensor(&args, tout, tkv, tq, NULL, NULL, NULL) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(tout, 0, out, q_n * sizeof(float));
    double worst = 0.0;
    const size_t span = (size_t)kvs * cap * HD;
    const double scale = 1.0 / sqrt((double)HD);
    for (uint32_t tok = 0; tok < B && ok; tok++) {
        const uint32_t tpos = pos + tok;
        const uint32_t first = window && tpos + 1u > window ? tpos + 1u - window : 0u;
        for (uint32_t h = 0; h < H && ok; h++) {
            const uint32_t kh = h / (H / HK);
            const size_t kbase = (size_t)(kv0 + kh) * cap * HD;
            const size_t qoff = ((size_t)tok * H + h) * HD;
            double acc[128] = {0.0};
            double denom = 0.0, mx = -1.0e30;
            for (uint32_t j = first; j <= tpos; j++) {
                const size_t k = kbase + (size_t)(j % cap) * HD;
                double dot = 0.0;
                for (uint32_t i = 0; i < HD; i++)
                    dot += (double)q[qoff + i] * (double)ds4q_bf16_to_f32(kv[k + i]);
                const double sc = dot * scale;
                const double nxt = sc > mx ? sc : mx;
                const double a = exp(mx - nxt), b = exp(sc - nxt);
                denom = denom * a + b;
                for (uint32_t i = 0; i < HD; i++)
                    acc[i] = acc[i] * a + b * (double)ds4q_bf16_to_f32(kv[span + k + i]);
                mx = nxt;
            }
            for (uint32_t i = 0; i < HD; i++) {
                const float ref = ergo_bf((float)(acc[i] / denom));
                const float got = out[qoff + i];
                const double err = fabs((double)got - (double)ref);
                if (!isfinite(got) || err > 1e-2) ok = 0;
                if (err > worst) worst = err;
            }
        }
    }
    printf("ergo_fast_attn B=%u H=%u/%u HD=%u pos=%u cap=%u win=%u kv0=%u/%u max_err=%.6g: %s\n",
           B, H, HK, HD, pos, cap, window, kv0, kvs, worst, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(tout);
    ds4_gpu_tensor_free(tkv);
    ds4_gpu_tensor_free(tq);
    free(kv);
    free(out);
    free(q);
    return ok;
}

static int check_ergo_decode_64k_bench(uint32_t B, uint32_t H, uint32_t HK, uint32_t pos, uint32_t cap) {
    const uint32_t HD = 128u;
    const size_t q_n = (size_t)B * H * HD;
    const size_t kv_n = (size_t)2u * HK * cap * HD;
    float *q = malloc(q_n * sizeof(float));
    float *out_new = malloc(q_n * sizeof(float));
    float *out_old = malloc(q_n * sizeof(float));
    uint16_t *kv = malloc(kv_n * sizeof(uint16_t));
    if (!q || !out_new || !out_old || !kv) return 0;
    for (size_t i = 0; i < q_n; i++) q[i] = ergo_bf(sinf((float)((i % 7919u) + 1u) * 0.11f) * 0.45f);
    for (size_t i = 0; i < kv_n; i++)
        kv[i] = ergo_f32_to_bf16(cosf((float)((i % 4099u) + 1u) * 0.07f + (float)(i / 4099u) * 0.19f) * 0.45f);
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(q_n * sizeof(float));
    ds4_gpu_tensor *tkv = ds4_gpu_tensor_alloc(kv_n * sizeof(uint16_t));
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc(q_n * sizeof(float));
    int ok = tq && tkv && tout &&
             ds4_gpu_tensor_write(tq, 0, q, q_n * sizeof(float)) &&
             ds4_gpu_tensor_write(tkv, 0, kv, kv_n * sizeof(uint16_t));
    const ds4_ergo_args args = {
        .op = DS4_ERGO_ATTN, .dim = H * HD, .rows = B * H,
        .heads = H, .kv_heads = HK, .head_dim = HD,
        .pos = pos, .cap = cap, .window = 0u,
        .kv0 = 0u, .kv_stride = HK,
    };
    const int iters = 5;
    double ms_old = 0.0, ms_gqa = 0.0, ms_nax = 0.0;
    double max_err_gqa = 0.0, max_err_nax = 0.0;
    const char *orig_gqa = getenv("DS4_ERGO_ATTN_GQA");
    const char *orig_nax = getenv("DS4_ERGO_ATTN_GQA_NAX");
    char *saved_gqa = orig_gqa ? strdup(orig_gqa) : NULL;
    char *saved_nax = orig_nax ? strdup(orig_nax) : NULL;
    if (ok) {
        setenv("DS4_ERGO_ATTN_GQA", "0", 1);
        poison_tensor(tout, q_n);
        if (ds4_gpu_begin_commands()) {
            const int d_ok = ds4_gpu_ergo_rows_tensor(&args, tout, tkv, tq, NULL, NULL, NULL);
            const int e_ok = ds4_gpu_end_commands();
            ok = d_ok && e_ok && ds4_gpu_tensor_read(tout, 0, out_old, q_n * sizeof(float));
        } else {
            ok = 0;
        }
        const double t0 = now_ms();
        if (ok && ds4_gpu_begin_commands()) {
            for (int it = 0; ok && it < iters; it++)
                ok = ds4_gpu_ergo_rows_tensor(&args, tout, tkv, tq, NULL, NULL, NULL);
            const int e_ok = ds4_gpu_end_commands();
            ok = ok && e_ok;
        } else {
            ok = 0;
        }
        ms_old = (now_ms() - t0) / iters;

        unsetenv("DS4_ERGO_ATTN_GQA");
        setenv("DS4_ERGO_ATTN_GQA_NAX", "0", 1);
        poison_tensor(tout, q_n);
        if (ok && ds4_gpu_begin_commands()) {
            const int d_ok = ds4_gpu_ergo_rows_tensor(&args, tout, tkv, tq, NULL, NULL, NULL);
            const int e_ok = ds4_gpu_end_commands();
            ok = d_ok && e_ok && ds4_gpu_tensor_read(tout, 0, out_new, q_n * sizeof(float));
        } else {
            ok = 0;
        }
        for (size_t i = 0; ok && i < q_n; i++) {
            const double e = fabs((double)out_new[i] - (double)out_old[i]);
            if (!isfinite(out_new[i]) || e > 1e-2) ok = 0;
            if (e > max_err_gqa) max_err_gqa = e;
        }
        const double t1 = now_ms();
        if (ok && ds4_gpu_begin_commands()) {
            for (int it = 0; ok && it < iters; it++)
                ok = ds4_gpu_ergo_rows_tensor(&args, tout, tkv, tq, NULL, NULL, NULL);
            const int e_ok = ds4_gpu_end_commands();
            ok = ok && e_ok;
        } else {
            ok = 0;
        }
        ms_gqa = (now_ms() - t1) / iters;

        unsetenv("DS4_ERGO_ATTN_GQA_NAX");
        poison_tensor(tout, q_n);
        if (ok && ds4_gpu_begin_commands()) {
            const int d_ok = ds4_gpu_ergo_rows_tensor(&args, tout, tkv, tq, NULL, NULL, NULL);
            const int e_ok = ds4_gpu_end_commands();
            ok = d_ok && e_ok && ds4_gpu_tensor_read(tout, 0, out_new, q_n * sizeof(float));
        } else {
            ok = 0;
        }
        for (size_t i = 0; ok && i < q_n; i++) {
            const double e = fabs((double)out_new[i] - (double)out_old[i]);
            if (!isfinite(out_new[i]) || e > 1e-2) ok = 0;
            if (e > max_err_nax) max_err_nax = e;
        }
        const double t2 = now_ms();
        if (ok && ds4_gpu_begin_commands()) {
            for (int it = 0; ok && it < iters; it++)
                ok = ds4_gpu_ergo_rows_tensor(&args, tout, tkv, tq, NULL, NULL, NULL);
            const int e_ok = ds4_gpu_end_commands();
            ok = ok && e_ok;
        } else {
            ok = 0;
        }
        ms_nax = (now_ms() - t2) / iters;
    }
    restore_env("DS4_ERGO_ATTN_GQA", saved_gqa);
    restore_env("DS4_ERGO_ATTN_GQA_NAX", saved_nax);
    free(saved_nax);
    free(saved_gqa);
    printf("ergo_decode_64k B=%u H=%u/%u pos=%u old=%.3fms gqa=%.3fms(%.2fx err=%.3g) def=%.3fms(%.2fx err=%.3g): %s\n",
           B, H, HK, pos, ms_old, ms_gqa, ms_old / ms_gqa, max_err_gqa,
           ms_nax, ms_old / ms_nax, max_err_nax, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(tout);
    ds4_gpu_tensor_free(tkv);
    ds4_gpu_tensor_free(tq);
    free(kv);
    free(out_old);
    free(out_new);
    free(q);
    return ok;
}

static int check_ergo_fast_wide_and_prep(void) {
    enum { D = 4096, B = 5, H = 8, HK = 2, HD = 128, CAP = 32 };
    float *x = malloc((size_t)B * D * sizeof(float));
    float *aux = malloc((size_t)B * D * sizeof(float));
    float *w = malloc((size_t)D * sizeof(float));
    float *v = malloc((size_t)D * sizeof(float));
    float *out = malloc((size_t)B * D * sizeof(float));
    if (!x || !aux || !w || !v || !out) return 0;
    for (size_t i = 0; i < (size_t)B * D; i++) {
        x[i] = sinf((float)i * 0.03f) * 2.5f;
        aux[i] = cosf((float)i * 0.05f) * 1.5f;
    }
    for (size_t i = 0; i < D; i++) {
        w[i] = 0.8f + 0.3f * sinf((float)i * 0.07f);
        v[i] = 0.25f * cosf((float)i * 0.11f);
    }
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * D * sizeof(float));
    ds4_gpu_tensor *taux = ds4_gpu_tensor_alloc((uint64_t)B * D * sizeof(float));
    ds4_gpu_tensor *tw = ds4_gpu_tensor_alloc((uint64_t)D * sizeof(float));
    ds4_gpu_tensor *tv = ds4_gpu_tensor_alloc((uint64_t)D * sizeof(float));
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc((uint64_t)B * D * sizeof(float));
    int ok = tx && taux && tw && tv && tout &&
             ds4_gpu_tensor_write(tx, 0, x, (uint64_t)B * D * sizeof(float)) &&
             ds4_gpu_tensor_write(taux, 0, aux, (uint64_t)B * D * sizeof(float)) &&
             ds4_gpu_tensor_write(tw, 0, w, (uint64_t)D * sizeof(float)) &&
             ds4_gpu_tensor_write(tv, 0, v, (uint64_t)D * sizeof(float));
    const ds4_ergo_args mix_args = { .op = DS4_ERGO_MIX, .dim = D, .rows = B, .eps = 1e-6f };
    if (ok) poison_tensor(tout, (size_t)B * D);
    ok = ok && ds4_gpu_begin_commands() &&
         ds4_gpu_ergo_rows_tensor(&mix_args, tout, taux, tx, tw, tv, NULL) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(tout, 0, out, (uint64_t)B * D * sizeof(float));
    double worst = 0.0;
    for (uint32_t r = 0; r < B && ok; r++) {
        double ss = 0.0;
        for (uint32_t i = 0; i < D; i++) {
            const float a = ergo_bf(x[(size_t)r * D + i]);
            ss += (double)a * a;
        }
        const float inv = 1.0f / sqrtf((float)(ss / D) + 1e-6f);
        for (uint32_t i = 0; i < D; i++) {
            const float a = ergo_bf(x[(size_t)r * D + i]);
            const float norm = a * inv * w[i];
            const float g = v[i], br = 1.0f / (1.0f + expf(-g));
            const float ref = norm * br + aux[(size_t)r * D + i] * sqrtf((1.0f + br) / (1.0f + expf(g)));
            const double err = fabs((double)out[(size_t)r * D + i] - (double)ref);
            if (!isfinite(out[(size_t)r * D + i]) || err > 1e-4) ok = 0;
            if (err > worst) worst = err;
        }
    }
    const ds4_ergo_args norm_args = { .op = DS4_ERGO_NORM, .dim = D, .rows = B, .used = 1u, .eps = 1e-6f };
    if (ok) poison_tensor(tout, (size_t)B * D);
    ok = ok && ds4_gpu_begin_commands() &&
         ds4_gpu_ergo_rows_tensor(&norm_args, tout, NULL, tx, tw, NULL, NULL) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(tout, 0, out, (uint64_t)B * D * sizeof(float));
    for (uint32_t r = 0; r < B && ok; r++) {
        double ss = 0.0;
        for (uint32_t i = 0; i < D; i++) {
            const float a = ergo_bf(x[(size_t)r * D + i]);
            ss += (double)a * a;
        }
        const float inv = 1.0f / sqrtf((float)(ss / D) + 1e-6f);
        for (uint32_t i = 0; i < D; i++) {
            const float ref = ergo_bf(ergo_bf(x[(size_t)r * D + i]) * inv * w[i]);
            if (fabs((double)out[(size_t)r * D + i] - (double)ref) > 1e-3) ok = 0;
        }
    }
    int32_t rmap[B];
    float rprob[B];
    for (uint32_t r = 0; r < B; r++) { rmap[r] = 0; rprob[r] = 0.25f + 0.1f * (float)r; }
    ds4_gpu_tensor *trmap = ds4_gpu_tensor_alloc(sizeof(rmap));
    ds4_gpu_tensor *trprob = ds4_gpu_tensor_alloc(sizeof(rprob));
    const ds4_ergo_args route_args = { .op = DS4_ERGO_ROUTE, .dim = D, .rows = B, .used = 1u, .eps = 1e-6f, .theta = 2.0f };
    if (ok) poison_tensor(tout, (size_t)B * D);
    ok = ok && trmap && trprob &&
         ds4_gpu_tensor_write(trmap, 0, rmap, sizeof(rmap)) &&
         ds4_gpu_tensor_write(trprob, 0, rprob, sizeof(rprob)) &&
         ds4_gpu_begin_commands() &&
         ds4_gpu_ergo_rows_tensor(&route_args, tout, NULL, tx, tw, trprob, trmap) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(tout, 0, out, (uint64_t)B * D * sizeof(float));
    for (uint32_t r = 0; r < B && ok; r++) {
        double ss = 0.0;
        for (uint32_t i = 0; i < D; i++) {
            const float a = ergo_bf(x[(size_t)r * D + i]);
            ss += (double)a * a;
        }
        const float inv = 1.0f / sqrtf((float)(ss / D) + 1e-6f);
        const float ps = ergo_bf(rprob[r] * 2.0f);
        for (uint32_t i = 0; i < D; i++) {
            const float ref = ergo_bf(ergo_bf(x[(size_t)r * D + i]) * inv * w[i]) * ps;
            if (fabs((double)out[(size_t)r * D + i] - (double)ref) > 1e-3) ok = 0;
        }
    }
    ds4_gpu_tensor_free(trprob);
    ds4_gpu_tensor_free(trmap);
    const ds4_ergo_args relu_args = { .op = DS4_ERGO_RELU2, .dim = D, .rows = B };
    if (ok) poison_tensor(tout, (size_t)B * D);
    ok = ok && ds4_gpu_begin_commands() &&
         ds4_gpu_ergo_rows_tensor(&relu_args, tout, NULL, tx, NULL, NULL, NULL) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(tout, 0, out, (uint64_t)B * D * sizeof(float));
    for (size_t i = 0; i < (size_t)B * D && ok; i++) {
        const float a = fmaxf(ergo_bf(x[i]), 0.0f);
        const float ref = ergo_bf(a * a);
        if (out[i] != ref) ok = 0;
    }

    const size_t qkv_n = (size_t)B * (H + 2u * HK) * HD;
    float *qkv_split = malloc(qkv_n * sizeof(float));
    float *qkv_inter = malloc(qkv_n * sizeof(float));
    float *qn = malloc((size_t)HD * sizeof(float));
    float *kn = malloc((size_t)HD * sizeof(float));
    float *rope = malloc((size_t)B * HD * sizeof(float));
    float *q_out1 = malloc((size_t)B * H * HD * sizeof(float));
    float *q_out2 = malloc((size_t)B * H * HD * sizeof(float));
    float *q_out3 = malloc((size_t)B * H * HD * sizeof(float));
    uint16_t *kv_out1 = malloc((size_t)2u * HK * CAP * HD * sizeof(uint16_t));
    uint16_t *kv_out2 = malloc((size_t)2u * HK * CAP * HD * sizeof(uint16_t));
    uint16_t *kv_out3 = malloc((size_t)2u * HK * CAP * HD * sizeof(uint16_t));
    if (!qkv_split || !qkv_inter || !qn || !kn || !rope ||
        !q_out1 || !q_out2 || !q_out3 || !kv_out1 || !kv_out2 || !kv_out3) return 0;
    for (uint32_t t = 0; t < B; t++) {
        for (uint32_t h = 0; h < H + 2u * HK; h++) {
            for (uint32_t i = 0; i < HD; i++) {
                const float val = sinf((float)((t * 31u + h * 7u) * HD + i) * 0.09f);
                qkv_inter[((size_t)t * (H + 2u * HK) + h) * HD + i] = val;
                size_t dst;
                if (h < H) dst = ((size_t)t * H + h) * HD + i;
                else if (h < H + HK) dst = ((size_t)B * H + (size_t)t * HK + (h - H)) * HD + i;
                else dst = ((size_t)B * (H + HK) + (size_t)t * HK + (h - H - HK)) * HD + i;
                qkv_split[dst] = val;
            }
        }
        for (uint32_t i = 0; i < HD; i += 2u) {
            rope[(size_t)t * HD + i] = cosf((float)(t + 3u) * 0.1f * (float)(i + 1u));
            rope[(size_t)t * HD + i + 1u] = sinf((float)(t + 3u) * 0.1f * (float)(i + 1u));
        }
    }
    for (uint32_t i = 0; i < HD; i++) { qn[i] = 1.0f + 0.1f * sinf((float)i); kn[i] = 1.0f + 0.1f * cosf((float)i); }
    ds4_gpu_tensor *tqkv1 = ds4_gpu_tensor_alloc(qkv_n * sizeof(float));
    ds4_gpu_tensor *tqkv2 = ds4_gpu_tensor_alloc(qkv_n * sizeof(float));
    ds4_gpu_tensor *tqn = ds4_gpu_tensor_alloc((uint64_t)HD * sizeof(float));
    ds4_gpu_tensor *tkn = ds4_gpu_tensor_alloc((uint64_t)HD * sizeof(float));
    ds4_gpu_tensor *trope = ds4_gpu_tensor_alloc((uint64_t)B * HD * sizeof(float));
    ds4_gpu_tensor *tq1 = ds4_gpu_tensor_alloc((uint64_t)B * H * HD * sizeof(float));
    ds4_gpu_tensor *tq2 = ds4_gpu_tensor_alloc((uint64_t)B * H * HD * sizeof(float));
    ds4_gpu_tensor *tq3 = ds4_gpu_tensor_alloc((uint64_t)B * H * HD * sizeof(float));
    ds4_gpu_tensor *tkv1 = ds4_gpu_tensor_alloc((uint64_t)2u * HK * CAP * HD * sizeof(uint16_t));
    ds4_gpu_tensor *tkv2 = ds4_gpu_tensor_alloc((uint64_t)2u * HK * CAP * HD * sizeof(uint16_t));
    ds4_gpu_tensor *tkv3 = ds4_gpu_tensor_alloc((uint64_t)2u * HK * CAP * HD * sizeof(uint16_t));
    ok = ok && tqkv1 && tqkv2 && tqn && tkn && trope && tq1 && tq2 && tq3 && tkv1 && tkv2 && tkv3 &&
         ds4_gpu_tensor_write(tqkv1, 0, qkv_inter, qkv_n * sizeof(float)) &&
         ds4_gpu_tensor_write(tqkv2, 0, qkv_split, qkv_n * sizeof(float)) &&
         ds4_gpu_tensor_write(tqn, 0, qn, (uint64_t)HD * sizeof(float)) &&
         ds4_gpu_tensor_write(tkn, 0, kn, (uint64_t)HD * sizeof(float)) &&
         ds4_gpu_tensor_write(trope, 0, rope, (uint64_t)B * HD * sizeof(float));
    ds4_ergo_args prep1 = { .op = DS4_ERGO_PREP, .dim = H * HD, .rows = B * (H + 2u * HK),
                            .heads = H, .kv_heads = HK, .head_dim = HD, .pos = 3u, .cap = CAP,
                            .window = 512u, .used = 0u, .eps = 1e-6f };
    ds4_ergo_args prep2 = prep1;
    prep2.used = 1u;
    ok = ok && ds4_gpu_begin_commands() &&
         ds4_gpu_ergo_rows_tensor(&prep1, tq1, tkv1, tqkv1, tqn, tkn, trope) &&
         ds4_gpu_ergo_rows_tensor(&prep2, tq2, tkv2, tqkv2, tqn, tkn, trope);
    for (uint32_t r = 0; ok && r < B; r++) {
        ds4_gpu_tensor *q_r = ds4_gpu_tensor_view(tq3, (uint64_t)r * H * HD * sizeof(float),
                                                  (uint64_t)H * HD * sizeof(float));
        ds4_gpu_tensor *rope_r = ds4_gpu_tensor_view(trope, (uint64_t)r * HD * sizeof(float),
                                                     (uint64_t)HD * sizeof(float));
        ds4_ergo_args prep3 = prep1;
        prep3.rows = H + 2u * HK;
        prep3.pos = 3u + r;
        prep3.used = B;
        prep3.expert = r;
        ok = q_r && rope_r && ds4_gpu_ergo_rows_tensor(&prep3, q_r, tkv3, tqkv2, tqn, tkn, rope_r);
        ds4_gpu_tensor_free(rope_r);
        ds4_gpu_tensor_free(q_r);
    }
    ok = ok && ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(tq1, 0, q_out1, (uint64_t)B * H * HD * sizeof(float)) &&
         ds4_gpu_tensor_read(tq2, 0, q_out2, (uint64_t)B * H * HD * sizeof(float)) &&
         ds4_gpu_tensor_read(tq3, 0, q_out3, (uint64_t)B * H * HD * sizeof(float)) &&
         ds4_gpu_tensor_read(tkv1, 0, kv_out1, (uint64_t)2u * HK * CAP * HD * sizeof(uint16_t)) &&
         ds4_gpu_tensor_read(tkv2, 0, kv_out2, (uint64_t)2u * HK * CAP * HD * sizeof(uint16_t)) &&
         ds4_gpu_tensor_read(tkv3, 0, kv_out3, (uint64_t)2u * HK * CAP * HD * sizeof(uint16_t)) &&
         memcmp(q_out1, q_out2, (size_t)B * H * HD * sizeof(float)) == 0 &&
         memcmp(kv_out1, kv_out2, (size_t)2u * HK * CAP * HD * sizeof(uint16_t)) == 0 &&
         memcmp(q_out1, q_out3, (size_t)B * H * HD * sizeof(float)) == 0 &&
         memcmp(kv_out1, kv_out3, (size_t)2u * HK * CAP * HD * sizeof(uint16_t)) == 0;
    printf("ergo_fast_wide_and_prep mix_err=%.6g relu2+prep_split+prep_row=exact: %s\n", worst, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(tkv3); ds4_gpu_tensor_free(tkv2); ds4_gpu_tensor_free(tkv1);
    ds4_gpu_tensor_free(tq3); ds4_gpu_tensor_free(tq2); ds4_gpu_tensor_free(tq1);
    ds4_gpu_tensor_free(trope); ds4_gpu_tensor_free(tkn); ds4_gpu_tensor_free(tqn);
    ds4_gpu_tensor_free(tqkv2); ds4_gpu_tensor_free(tqkv1);
    ds4_gpu_tensor_free(tout); ds4_gpu_tensor_free(tv); ds4_gpu_tensor_free(tw);
    ds4_gpu_tensor_free(taux); ds4_gpu_tensor_free(tx);
    free(kv_out3); free(kv_out2); free(kv_out1); free(q_out3); free(q_out2); free(q_out1);
    free(rope); free(kn); free(qn); free(qkv_inter); free(qkv_split);
    free(out); free(v); free(w); free(aux); free(x);
    return ok;
}

static int check_moe_relu2_bf16(uint32_t up_qt, uint32_t dn_qt, unsigned B,
                                unsigned own_first, unsigned own_count, int alias_xs) {
    enum { IN_D = 512, FF_D = 256, OUT_D = 512, N_EXP = 8, K_USED = 2 };
    const size_t up_rb = ds4q_row_size((ds4q_type)up_qt, IN_D);
    const size_t dn_rb = ds4q_row_size((ds4q_type)dn_qt, FF_D);
    const size_t up_eb = up_rb * FF_D;
    const size_t dn_eb = dn_rb * OUT_D;
    const uint64_t up_off = 16384u;
    const uint64_t dn_off = up_off + ((up_eb * N_EXP + 16383u) & ~16383u);
    const size_t map_size = (size_t)(dn_off + dn_eb * N_EXP + 16384u);
    uint8_t *map = calloc(1, map_size);
    float *src_u = malloc((size_t)N_EXP * FF_D * IN_D * sizeof(float));
    float *deq_u = malloc((size_t)N_EXP * FF_D * IN_D * sizeof(float));
    float *src_d = malloc((size_t)N_EXP * OUT_D * FF_D * sizeof(float));
    float *deq_d = malloc((size_t)N_EXP * OUT_D * FF_D * sizeof(float));
    float *imp = malloc((size_t)IN_D * sizeof(float));
    float *x = malloc((size_t)B * IN_D * sizeof(float));
    int32_t *ids = malloc((size_t)B * K_USED * sizeof(int32_t));
    int32_t *owned = malloc((size_t)B * K_USED * sizeof(int32_t));
    float *out = malloc((size_t)B * K_USED * OUT_D * sizeof(float));
    float *sum_out = malloc((size_t)B * OUT_D * sizeof(float));
    float *nw = malloc((size_t)N_EXP * OUT_D * sizeof(float));
    float *prob = malloc((size_t)B * K_USED * sizeof(float));
    if (!map || !src_u || !deq_u || !src_d || !deq_d || !imp || !x || !ids ||
        !owned || !out || !sum_out || !nw || !prob) return 0;
    for (unsigned i = 0; i < IN_D; i++) imp[i] = 1.0f;
    ds4q_quantize_init((ds4q_type)up_qt);
    ds4q_quantize_init((ds4q_type)dn_qt);
    for (unsigned e = 0; e < N_EXP; e++) {
        float *eu = src_u + (size_t)e * FF_D * IN_D;
        uint8_t *du = map + up_off + (size_t)e * up_eb;
        for (unsigned i = 0; i < FF_D * IN_D; i++)
            eu[i] = sinf((float)(e * 73 + i) * 0.13f) * cosf((float)(i + e * 5) * 0.05f);
        if (ds4q_quantize_chunk((ds4q_type)up_qt, eu, du, 0, FF_D, IN_D, imp) != up_eb) return 0;
        for (unsigned r = 0; r < FF_D; r++) {
            ds4q_dequantize_row((ds4q_type)up_qt, du + (size_t)r * up_rb,
                                deq_u + ((size_t)e * FF_D + r) * IN_D, IN_D);
            for (unsigned k = 0; k < IN_D; k++)
                deq_u[((size_t)e * FF_D + r) * IN_D + k] = ergo_bf(deq_u[((size_t)e * FF_D + r) * IN_D + k]);
        }
        float *ed = src_d + (size_t)e * OUT_D * FF_D;
        uint8_t *dd = map + dn_off + (size_t)e * dn_eb;
        for (unsigned i = 0; i < OUT_D * FF_D; i++)
            ed[i] = cosf((float)(e * 41 + i) * 0.11f) * sinf((float)(i + e * 7) * 0.03f);
        if (ds4q_quantize_chunk((ds4q_type)dn_qt, ed, dd, 0, OUT_D, FF_D, imp) != dn_eb) return 0;
        for (unsigned r = 0; r < OUT_D; r++) {
            ds4q_dequantize_row((ds4q_type)dn_qt, dd + (size_t)r * dn_rb,
                                deq_d + ((size_t)e * OUT_D + r) * FF_D, FF_D);
            for (unsigned k = 0; k < FF_D; k++)
                deq_d[((size_t)e * OUT_D + r) * FF_D + k] = ergo_bf(deq_d[((size_t)e * OUT_D + r) * FF_D + k]);
        }
        for (unsigned i = 0; i < OUT_D; i++) nw[(size_t)e * OUT_D + i] = 0.8f + 0.2f * sinf((float)(e * 17 + i) * 0.07f);
    }
    for (unsigned i = 0; i < B * IN_D; i++) {
        float v = sinf((float)i * 0.07f) * 3.0f;
        if (i % IN_D == IN_D - 1 && (i / IN_D) % 5 == 0) v = 400.0f;
        x[i] = ergo_bf(v);
    }
    for (unsigned b = 0; b < B; b++) {
        ids[b * K_USED + 0] = (int32_t)((b * 3u) % N_EXP);
        ids[b * K_USED + 1] = (int32_t)((b * 3u + 5u) % N_EXP);
        prob[b * K_USED + 0] = 0.6f;
        prob[b * K_USED + 1] = 0.4f;
    }

    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * IN_D * sizeof(float));
    ds4_gpu_tensor *tids = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *towned = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *tpart = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * OUT_D * sizeof(float));
    ds4_gpu_tensor *tmids = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * FF_D * sizeof(uint16_t));
    ds4_gpu_tensor *tnw = ds4_gpu_tensor_alloc((uint64_t)N_EXP * OUT_D * sizeof(float));
    ds4_gpu_tensor *tprob = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * sizeof(float));
    ds4_gpu_tensor *tsum = ds4_gpu_tensor_alloc((uint64_t)B * OUT_D * sizeof(float));
    int ok = tx && tids && towned && tpart && tmids && tnw && tprob && tsum;
    if (ok) {
        poison_tensor(tpart, (size_t)B * K_USED * OUT_D);
        poison_tensor(tsum, (size_t)B * OUT_D);
    }
    const bool tp = own_count < N_EXP;
    ok = ok && ds4_gpu_set_model_map(map, map_size) &&
         ds4_gpu_tensor_write(tx, 0, x, (uint64_t)B * IN_D * sizeof(float)) &&
         ds4_gpu_tensor_write(tids, 0, ids, (uint64_t)B * K_USED * sizeof(int32_t)) &&
         ds4_gpu_tensor_write(tnw, 0, nw, (uint64_t)N_EXP * OUT_D * sizeof(float)) &&
         ds4_gpu_tensor_write(tprob, 0, prob, (uint64_t)B * K_USED * sizeof(float));
    if (ok) {
        if (ds4_gpu_begin_commands()) {
            const int dis_ok = ds4_gpu_core_moe_mm_relu2_bf16_tensor(
                tpart, tx, tids, towned,
                alias_xs ? tpart : NULL, alias_xs ? tmids : NULL,
                map, map_size, up_off, dn_off, up_qt, dn_qt,
                N_EXP, own_first, own_count, B, K_USED, IN_D, FF_D, OUT_D, 0.0f);
            const int end_ok = ds4_gpu_end_commands();
            ok = dis_ok && end_ok;
        } else {
            ok = 0;
        }
    }
    ok = ok &&
         ds4_gpu_tensor_read(tpart, 0, out, (uint64_t)B * K_USED * OUT_D * sizeof(float)) &&
         ds4_gpu_tensor_read(towned, 0, owned, (uint64_t)B * K_USED * sizeof(int32_t));

    double worst = 0.0;
    float mid_ref[FF_D];
    double mid_tol[FF_D];
    float *route_ref = calloc((size_t)B * K_USED * OUT_D, sizeof(float));
    if (!route_ref) ok = 0;
    for (unsigned b = 0; b < B && ok; b++) {
        for (unsigned s = 0; s < K_USED && ok; s++) {
            const unsigned ex = (unsigned)ids[b * K_USED + s];
            const int is_own = ex >= own_first && ex < own_first + own_count;
            if (owned[b * K_USED + s] != (is_own ? (int32_t)ex : -1)) { ok = 0; break; }
            if (!is_own) continue;
            for (unsigned m = 0; m < FF_D; m++) {
                double dot = 0.0, abs_u = 0.0;
                for (unsigned k = 0; k < IN_D; k++) {
                    const double term = (double)deq_u[((size_t)ex * FF_D + m) * IN_D + k] * (double)x[(size_t)b * IN_D + k];
                    dot += term;
                    abs_u += fabs(term);
                }
                const float a = fmaxf(ergo_bf((float)dot), 0.0f);
                const double eps_u = 1e-4 * (1.0 + abs_u);
                const float a_lo = fmaxf(ergo_bf((float)(dot - eps_u)), 0.0f);
                const float a_hi = fmaxf(ergo_bf((float)(dot + eps_u)), 0.0f);
                mid_ref[m] = ergo_bf(a * a);
                mid_tol[m] = fabs((double)ergo_bf(a_hi * a_hi) - (double)ergo_bf(a_lo * a_lo));
            }
            for (unsigned r = 0; r < OUT_D; r++) {
                double dot = 0.0, abs_sum = 0.0, tie_slack = 0.0;
                for (unsigned m = 0; m < FF_D; m++) {
                    const double w = (double)deq_d[((size_t)ex * OUT_D + r) * FF_D + m];
                    const double term = w * (double)mid_ref[m];
                    dot += term;
                    abs_sum += fabs(term);
                    tie_slack += fabs(w) * mid_tol[m];
                }
                const float got = out[((size_t)b * K_USED + s) * OUT_D + r];
                const double err = fabs((double)got - dot);
                const double bound = 2e-4 * (1.0 + abs_sum) + tie_slack;
                if (!isfinite(got) || err > bound) ok = 0;
                if (err > worst) worst = err;
                route_ref[((size_t)b * K_USED + s) * OUT_D + r] = (float)dot;
            }
        }
    }

    if (ok && tp) {
        const float eps = 1e-12f, theta = 2.8284271247461903f;
        const ds4_ergo_args rp = {
            .op = DS4_ERGO_ROUTE, .dim = OUT_D, .rows = B * K_USED,
            .used = 2u, .kv0 = own_first, .kv_stride = own_count, .eps = eps, .theta = theta,
        };
        const ds4_ergo_args sp = {
            .op = DS4_ERGO_SUM, .dim = OUT_D, .rows = B, .used = K_USED, .expert = 4u,
        };
        if (ds4_gpu_begin_commands()) {
            const int dis_ok =
                ds4_gpu_ergo_rows_tensor(&rp, tpart, NULL, tpart, tnw, tprob, towned) &&
                ds4_gpu_ergo_rows_tensor(&sp, tsum, NULL, tpart, NULL, NULL, towned);
            const int end_ok = ds4_gpu_end_commands();
            ok = dis_ok && end_ok &&
                 ds4_gpu_tensor_read(tsum, 0, sum_out, (uint64_t)B * OUT_D * sizeof(float));
        } else {
            ok = 0;
        }
        for (unsigned b = 0; b < B && ok; b++) {
            float ref_b[OUT_D];
            memset(ref_b, 0, sizeof(ref_b));
            for (unsigned s = 0; s < K_USED; s++) {
                const int ex = owned[b * K_USED + s];
                if (ex < 0) continue;
                const float *row = route_ref + ((size_t)b * K_USED + s) * OUT_D;
                double ss = 0.0;
                for (unsigned i = 0; i < OUT_D; i++) { const float a = ergo_bf(row[i]); ss += (double)a * a; }
                const float inv = 1.0f / sqrtf((float)(ss / OUT_D) + eps);
                const float ps = ergo_bf(prob[b * K_USED + s] * theta);
                for (unsigned i = 0; i < OUT_D; i++)
                    ref_b[i] += ergo_bf(ergo_bf(row[i]) * inv * nw[(size_t)ex * OUT_D + i]) * ps;
            }
            for (unsigned i = 0; i < OUT_D; i++) {
                const float got = sum_out[(size_t)b * OUT_D + i];
                if (!isfinite(got) || fabsf(got - ref_b[i]) > 2e-2f * (1.0f + fabsf(ref_b[i]))) ok = 0;
            }
        }
    }
    printf("moe_relu2_bf16 up=%u dn=%u B=%u own=[%u+%u] alias=%d max_err=%.6g: %s\n",
           up_qt, dn_qt, B, own_first, own_count, alias_xs, worst, ok ? "ok" : "FAIL");
    free(route_ref);
    ds4_gpu_tensor_free(tsum); ds4_gpu_tensor_free(tprob); ds4_gpu_tensor_free(tnw);
    ds4_gpu_tensor_free(tmids); ds4_gpu_tensor_free(tpart); ds4_gpu_tensor_free(towned);
    ds4_gpu_tensor_free(tids); ds4_gpu_tensor_free(tx);
    free(prob); free(nw); free(sum_out); free(out); free(owned); free(ids);
    free(x); free(imp); free(deq_d); free(src_d); free(deq_u); free(src_u); free(map);
    return ok;
}

static int check_moe_relu2_prefill_bench_qt(uint32_t up_qt, uint32_t dn_qt,
                                            unsigned IN_D, unsigned FF_D, unsigned OUT_D,
                                            unsigned B, unsigned N_EXP, unsigned own_count) {
    enum { K_USED = 8 };
    const size_t up_rb = ds4q_row_size((ds4q_type)up_qt, IN_D);
    const size_t dn_rb = ds4q_row_size((ds4q_type)dn_qt, FF_D);
    const size_t up_eb = up_rb * FF_D;
    const size_t dn_eb = dn_rb * OUT_D;
    const uint64_t up_off = 16384u;
    const uint64_t dn_off = up_off + ((up_eb * N_EXP + 16383u) & ~16383u);
    const size_t map_size = (size_t)(dn_off + dn_eb * N_EXP + 16384u);
    uint8_t *map = calloc(1, map_size);
    float *row_u = malloc((size_t)IN_D * sizeof(float));
    float *row_d = malloc((size_t)FF_D * sizeof(float));
    float *du = malloc((size_t)IN_D * sizeof(float));
    float *dd = malloc((size_t)FF_D * sizeof(float));
    float *imp = malloc((size_t)IN_D * sizeof(float));
    float *x = malloc((size_t)B * IN_D * sizeof(float));
    float *got0 = malloc((size_t)K_USED * OUT_D * sizeof(float));
    int32_t *ids = malloc((size_t)B * K_USED * sizeof(int32_t));
    if (!map || !row_u || !row_d || !du || !dd || !imp || !x || !got0 || !ids) return 0;
    for (unsigned i = 0; i < IN_D; i++) {
        imp[i] = 1.0f;
        row_u[i] = sinf((float)i * 0.13f) * 0.5f;
    }
    for (unsigned i = 0; i < FF_D; i++) row_d[i] = (cosf((float)i * 0.11f) + 0.4f) * 0.5f;
    ds4q_quantize_init((ds4q_type)up_qt);
    ds4q_quantize_init((ds4q_type)dn_qt);
    if (ds4q_quantize_chunk((ds4q_type)up_qt, row_u, map + up_off, 0, 1, IN_D, imp) != up_rb) return 0;
    if (ds4q_quantize_chunk((ds4q_type)dn_qt, row_d, map + dn_off, 0, 1, FF_D, imp) != dn_rb) return 0;
    if (!ds4q_dequantize_row((ds4q_type)up_qt, map + up_off, du, IN_D)) return 0;
    if (!ds4q_dequantize_row((ds4q_type)dn_qt, map + dn_off, dd, FF_D)) return 0;
    for (unsigned r = 1; r < FF_D; r++) memcpy(map + up_off + r * up_rb, map + up_off, up_rb);
    for (unsigned r = 1; r < OUT_D; r++) memcpy(map + dn_off + r * dn_rb, map + dn_off, dn_rb);
    for (unsigned e = 1; e < N_EXP; e++) {
        memcpy(map + up_off + e * up_eb, map + up_off, up_eb);
        memcpy(map + dn_off + e * dn_eb, map + dn_off, dn_eb);
    }
    for (size_t i = 0; i < (size_t)B * IN_D; i++) {
        x[i] = ergo_bf((sinf((float)(i % IN_D) * 0.13f) + 0.25f) * 0.5f);
    }
    for (unsigned b = 0; b < B; b++) {
        for (unsigned s = 0; s < K_USED; s++) {
            ids[(size_t)b * K_USED + s] = (int32_t)((b * 7u + s * 5u) % N_EXP);
        }
    }
    float up_dot = 0.0f;
    for (unsigned i = 0; i < IN_D; i++) up_dot += ergo_bf(du[i]) * x[i];
    const float up_act = ergo_bf(up_dot) > 0.0f ? ergo_bf(up_dot) : 0.0f;
    const float mid_v = ergo_bf(up_act * up_act);
    float ref0 = 0.0f;
    for (unsigned i = 0; i < FF_D; i++) ref0 += ergo_bf(dd[i]) * mid_v;
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * IN_D * sizeof(float));
    ds4_gpu_tensor *tids = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *towned = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *tpart = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * OUT_D * sizeof(float));
    ds4_gpu_tensor *tmids = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * FF_D * sizeof(uint16_t));
    int ok = tx && tids && towned && tpart && tmids && fabsf(ref0) > 1.0f &&
             ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(tx, 0, x, (uint64_t)B * IN_D * sizeof(float)) &&
             ds4_gpu_tensor_write(tids, 0, ids, (uint64_t)B * K_USED * sizeof(int32_t));
    double ms = 0.0;
    double max_err = 0.0;
    const int warmup = 20, iters = 8;
    const unsigned check_toks[2] = { 0u, B - 1u };
    for (int r = 0; r < warmup + iters && ok; r++) {
        if (r == warmup + iters - 1) poison_tensor(tpart, (size_t)B * K_USED * OUT_D);
        const double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) {
            ok = 0;
            break;
        }
        const int dis_ok = ds4_gpu_core_moe_mm_relu2_bf16_tensor(
            tpart, tx, tids, towned, tpart, tmids,
            map, map_size, up_off, dn_off, up_qt, dn_qt,
            N_EXP, 0u, own_count, B, K_USED, IN_D, FF_D, OUT_D, 0.0f);
        const int end_ok = ds4_gpu_end_commands();
        if (!dis_ok || !end_ok) {
            ok = 0;
            break;
        }
        if (r >= warmup) ms += now_ms() - t0;
    }
    for (unsigned ti = 0; ti < 2u && ok; ti++) {
        const unsigned tb = check_toks[ti];
        int32_t owned_b[K_USED];
        const uint64_t part_off = (uint64_t)tb * K_USED * OUT_D * sizeof(float);
        const uint64_t own_off = (uint64_t)tb * K_USED * sizeof(int32_t);
        if (!ds4_gpu_tensor_read(tpart, part_off, got0, (uint64_t)K_USED * OUT_D * sizeof(float)) ||
            !ds4_gpu_tensor_read(towned, own_off, owned_b, (uint64_t)K_USED * sizeof(int32_t))) {
            ok = 0;
            break;
        }
        for (unsigned s = 0; s < K_USED && ok; s++) {
            const int32_t id = ids[(size_t)tb * K_USED + s];
            const int is_own = (unsigned)id < own_count;
            if (owned_b[s] != (is_own ? id : -1)) { ok = 0; break; }
            if (!is_own) continue;
            const double lim = 0.02 * (1.0 + fabs((double)ref0));
            for (unsigned c = 0; c < OUT_D; c++) {
                const float v = got0[(size_t)s * OUT_D + c];
                const double err = fabs((double)v - (double)ref0);
                if (!isfinite(v) || err > lim) { ok = 0; break; }
                if (err > max_err) max_err = err;
            }
        }
    }
    const char *mode_env = getenv("DS4_CORE_MOE_RELU2_NAX_MODE");
    printf("moe_relu2_bench mode=%s q=%u/%u %ux%ux%u B=%u E=%u/%u avg=%u %.2fms err=%.6g: %s\n",
           mode_env ? mode_env : "auto", up_qt, dn_qt,
           IN_D, FF_D, OUT_D, B, own_count, N_EXP, (B * K_USED) / N_EXP,
           ms / iters, max_err, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(tmids); ds4_gpu_tensor_free(tpart);
    ds4_gpu_tensor_free(towned); ds4_gpu_tensor_free(tids); ds4_gpu_tensor_free(tx);
    free(ids); free(got0); free(x); free(imp); free(dd); free(du); free(row_d); free(row_u); free(map);
    return ok;
}

static int check_moe_relu2_prefill_bench(unsigned IN_D, unsigned FF_D, unsigned OUT_D,
                                         unsigned B, unsigned N_EXP, unsigned own_count) {
    return check_moe_relu2_prefill_bench_qt(16u, 10u, IN_D, FF_D, OUT_D, B, N_EXP, own_count);
}

static int check_ergo_moe_tiled_case(uint32_t up_qt, uint32_t dn_qt,
                                     unsigned IN_D, unsigned FF_D, unsigned OUT_D,
                                     unsigned N_EXP, unsigned K_USED, unsigned B,
                                     unsigned own_first, unsigned own_count, int id_mode) {
    const size_t up_rb = ds4q_row_size((ds4q_type)up_qt, IN_D);
    const size_t dn_rb = ds4q_row_size((ds4q_type)dn_qt, FF_D);
    const size_t up_eb = up_rb * FF_D;
    const size_t dn_eb = dn_rb * OUT_D;
    const uint64_t up_off = 16384u;
    const uint64_t dn_off = up_off + ((up_eb * N_EXP + 16383u) & ~16383u);
    const size_t map_size = (size_t)(dn_off + dn_eb * N_EXP + 16384u);
    uint8_t *map = calloc(1, map_size);
    float *src_u = malloc((size_t)N_EXP * FF_D * IN_D * sizeof(float));
    float *deq_u = malloc((size_t)N_EXP * FF_D * IN_D * sizeof(float));
    float *src_d = malloc((size_t)N_EXP * OUT_D * FF_D * sizeof(float));
    float *deq_d = malloc((size_t)N_EXP * OUT_D * FF_D * sizeof(float));
    float *imp = malloc((size_t)(IN_D > FF_D ? IN_D : FF_D) * sizeof(float));
    float *x = malloc((size_t)B * IN_D * sizeof(float));
    int32_t *ids = malloc((size_t)B * K_USED * sizeof(int32_t));
    float *out = malloc((size_t)B * K_USED * OUT_D * sizeof(float));
    float *ref_gpu = malloc((size_t)B * K_USED * OUT_D * sizeof(float));
    if (!map || !src_u || !deq_u || !src_d || !deq_d || !imp || !x || !ids || !out || !ref_gpu)
        return 0;
    for (unsigned i = 0; i < (IN_D > FF_D ? IN_D : FF_D); i++) imp[i] = 1.0f;
    ds4q_quantize_init((ds4q_type)up_qt);
    ds4q_quantize_init((ds4q_type)dn_qt);
    for (unsigned e = 0; e < N_EXP; e++) {
        float *eu = src_u + (size_t)e * FF_D * IN_D;
        uint8_t *pu = map + up_off + (size_t)e * up_eb;
        for (unsigned i = 0; i < FF_D * IN_D; i++)
            eu[i] = sinf((float)(e * 73u + i) * 0.13f) * cosf((float)(i + e * 3u) * 0.05f);
        if (ds4q_quantize_chunk((ds4q_type)up_qt, eu, pu, 0, FF_D, IN_D, imp) != up_eb) return 0;
        for (unsigned r = 0; r < FF_D; r++)
            ds4q_dequantize_row((ds4q_type)up_qt, pu + (size_t)r * up_rb,
                                deq_u + ((size_t)e * FF_D + r) * IN_D, IN_D);
        float *ed = src_d + (size_t)e * OUT_D * FF_D;
        uint8_t *pd = map + dn_off + (size_t)e * dn_eb;
        for (unsigned i = 0; i < OUT_D * FF_D; i++)
            ed[i] = cosf((float)(e * 59u + i) * 0.11f) * sinf((float)(i + e * 5u) * 0.07f);
        if (ds4q_quantize_chunk((ds4q_type)dn_qt, ed, pd, 0, OUT_D, FF_D, imp) != dn_eb) return 0;
        for (unsigned r = 0; r < OUT_D; r++)
            ds4q_dequantize_row((ds4q_type)dn_qt, pd + (size_t)r * dn_rb,
                                deq_d + ((size_t)e * OUT_D + r) * FF_D, FF_D);
    }
    for (unsigned i = 0; i < B * IN_D; i++) {
        x[i] = sinf((float)i * 0.07f + 0.15f);
        if (i % IN_D == IN_D - 1u) x[i] = 1024.0f;
    }
    for (unsigned b = 0; b < B; b++) {
        for (unsigned s = 0; s < K_USED; s++) {
            if (id_mode == 1) {
                ids[b * K_USED + s] = (int32_t)((s == 0 ? 1u : (b % 2u == 0u ? 2u : (b + s) % N_EXP)) % N_EXP);
            } else if (id_mode == 2) {
                ids[b * K_USED + s] = (int32_t)(s % own_first);
            } else {
                ids[b * K_USED + s] = (int32_t)((b * 3u + s * 2u) % N_EXP);
            }
        }
    }
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * IN_D * sizeof(float));
    ds4_gpu_tensor *tids = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *tmid = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * FF_D * sizeof(float));
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * OUT_D * sizeof(float));
    ds4_gpu_tensor *tref = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * OUT_D * sizeof(float));
    int ok = tx && tids && tmid && tout && tref &&
             ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(tx, 0, x, (uint64_t)B * IN_D * sizeof(float)) &&
             ds4_gpu_tensor_write(tids, 0, ids, (uint64_t)B * K_USED * sizeof(int32_t));
    const int has_ref_gpu = (FF_D % 4u) == 0u && (OUT_D % 4u) == 0u;
    if (ok) {
        poison_tensor(tmid, (size_t)B * K_USED * FF_D);
        poison_tensor(tout, (size_t)B * K_USED * OUT_D);
        poison_tensor(tref, (size_t)B * K_USED * OUT_D);
        const uint32_t tp_world = (own_first == 0u && own_count == N_EXP) ? 1u : 2u;
        ok = ds4_gpu_begin_commands() &&
             ds4_gpu_ergo_moe_tiled_map(tout, tmid, map, map_size,
                                        up_off, up_eb * N_EXP, dn_off, dn_eb * N_EXP,
                                        tx, tids, up_qt, dn_qt, IN_D, FF_D, OUT_D,
                                        N_EXP, K_USED, B, own_first, own_count) &&
             ds4_gpu_end_commands() &&
             ds4_gpu_tensor_read(tout, 0, out, (uint64_t)B * K_USED * OUT_D * sizeof(float));
        if (ok && has_ref_gpu) {
            poison_tensor(tmid, (size_t)B * K_USED * FF_D);
            const ds4_ergo_args ra = { .op = DS4_ERGO_RELU2, .dim = FF_D, .rows = B * K_USED };
            ok = ds4_gpu_begin_commands() &&
                 ds4_gpu_ergo_moe_id_map(tmid, map, map_size, up_off, up_eb * N_EXP,
                                         tx, tids, up_qt, IN_D, FF_D, N_EXP, 1u, K_USED, B,
                                         0u, tp_world, own_first, own_count) &&
                 ds4_gpu_ergo_rows_tensor(&ra, tmid, NULL, tmid, NULL, NULL, NULL) &&
                 ds4_gpu_ergo_moe_id_map(tref, map, map_size, dn_off, dn_eb * N_EXP,
                                         tmid, tids, dn_qt, FF_D, OUT_D, N_EXP, K_USED, K_USED, B,
                                         0u, tp_world, own_first, own_count) &&
                 ds4_gpu_end_commands() &&
                 ds4_gpu_tensor_read(tref, 0, ref_gpu, (uint64_t)B * K_USED * OUT_D * sizeof(float));
        }
    }
    double worst_cpu = 0.0, worst_gpu = 0.0;
    float *mid_cpu = malloc((size_t)FF_D * sizeof(float));
    if (!mid_cpu) ok = 0;
    for (unsigned b = 0; b < B && ok; b++) {
        for (unsigned s = 0; s < K_USED && ok; s++) {
            const unsigned ex = (unsigned)ids[b * K_USED + s];
            if (ex < own_first || ex >= own_first + own_count) continue;
            for (unsigned f = 0; f < FF_D; f++) {
                double dot = 0.0;
                for (unsigned k = 0; k < IN_D; k++)
                    dot += (double)deq_u[((size_t)ex * FF_D + f) * IN_D + k] * (double)x[(size_t)b * IN_D + k];
                const float a = fmaxf(ergo_bf((float)dot), 0.0f);
                mid_cpu[f] = ergo_bf(a * a);
            }
            double abs_m = 0.0;
            for (unsigned f = 0; f < FF_D; f++) abs_m += fabs((double)mid_cpu[f]);
            for (unsigned r = 0; r < OUT_D; r++) {
                double dot = 0.0, abs_s = 0.0;
                for (unsigned f = 0; f < FF_D; f++) {
                    const double term = (double)deq_d[((size_t)ex * OUT_D + r) * FF_D + f] * (double)mid_cpu[f];
                    dot += term;
                    abs_s += fabs(term);
                }
                const size_t idx = ((size_t)b * K_USED + s) * OUT_D + r;
                const float got = out[idx];
                const double ec = fabs((double)got - dot);
                const double bound = 5e-5 * (1.0 + abs_s + (dn_qt == 10u ? 2.0 * abs_m : 0.0));
                if (!isfinite(got) || ec > bound) ok = 0;
                if (has_ref_gpu) {
                    const float rg = ref_gpu[idx];
                    const double eg = fabs((double)got - (double)rg);
                    if (eg > bound) ok = 0;
                    if (eg > worst_gpu) worst_gpu = eg;
                }
                if (ec > worst_cpu) worst_cpu = ec;
            }
        }
    }
    printf("moe_tiled q=%u/%u %ux%ux%u B=%u own=[%u+%u] mode=%d cpu=%.3g gpu=%.3g: %s\n",
           up_qt, dn_qt, IN_D, FF_D, OUT_D, B, own_first, own_count, id_mode,
           worst_cpu, worst_gpu, ok ? "ok" : "FAIL");
    free(mid_cpu);
    ds4_gpu_tensor_free(tref); ds4_gpu_tensor_free(tout); ds4_gpu_tensor_free(tmid);
    ds4_gpu_tensor_free(tids); ds4_gpu_tensor_free(tx);
    free(ref_gpu); free(out); free(ids); free(x); free(imp);
    free(deq_d); free(src_d); free(deq_u); free(src_u); free(map);
    return ok;
}

static int check_ergo_moe_b8_bench_case(uint32_t up_qt, uint32_t dn_qt, unsigned B, int skewed) {
    enum { IN_D = 8192, FF_D = 4096, OUT_D = 8192, N_EXP = 64, K_USED = 8 };
    const size_t up_rb = ds4q_row_size((ds4q_type)up_qt, IN_D);
    const size_t dn_rb = ds4q_row_size((ds4q_type)dn_qt, FF_D);
    const size_t up_eb = up_rb * FF_D;
    const size_t dn_eb = dn_rb * OUT_D;
    const uint64_t up_off = 16384u;
    const uint64_t dn_off = up_off + ((up_eb * N_EXP + 16383u) & ~16383u);
    const size_t map_size = (size_t)(dn_off + dn_eb * N_EXP + 16384u);
    uint8_t *map = calloc(1, map_size);
    float *row_u = malloc((size_t)IN_D * sizeof(float));
    float *row_d = malloc((size_t)FF_D * sizeof(float));
    float *imp = malloc((size_t)IN_D * sizeof(float));
    float *x = malloc((size_t)B * IN_D * sizeof(float));
    int32_t *ids = malloc((size_t)B * K_USED * sizeof(int32_t));
    if (!map || !row_u || !row_d || !imp || !x || !ids) return 0;
    for (unsigned i = 0; i < IN_D; i++) {
        imp[i] = 1.0f;
        row_u[i] = sinf((float)i * 0.13f) * 0.4f;
    }
    for (unsigned i = 0; i < FF_D; i++) row_d[i] = (cosf((float)i * 0.11f) + 0.3f) * 0.4f;
    ds4q_quantize_init((ds4q_type)up_qt);
    ds4q_quantize_init((ds4q_type)dn_qt);
    if (ds4q_quantize_chunk((ds4q_type)up_qt, row_u, map + up_off, 0, 1, IN_D, imp) != up_rb) return 0;
    if (ds4q_quantize_chunk((ds4q_type)dn_qt, row_d, map + dn_off, 0, 1, FF_D, imp) != dn_rb) return 0;
    for (unsigned r = 1; r < FF_D; r++) memcpy(map + up_off + r * up_rb, map + up_off, up_rb);
    for (unsigned r = 1; r < OUT_D; r++) memcpy(map + dn_off + r * dn_rb, map + dn_off, dn_rb);
    for (unsigned e = 1; e < N_EXP; e++) {
        memcpy(map + up_off + e * up_eb, map + up_off, up_eb);
        memcpy(map + dn_off + e * dn_eb, map + dn_off, dn_eb);
    }
    for (size_t i = 0; i < (size_t)B * IN_D; i++) x[i] = ergo_bf(sinf((float)(i % IN_D) * 0.09f) * 0.5f);
    unsigned seen[N_EXP];
    memset(seen, 0, sizeof(seen));
    for (unsigned b = 0; b < B; b++) {
        for (unsigned s = 0; s < K_USED; s++) {
            unsigned e = skewed
                ? (s < 3u ? s : (s < 6u ? (3u + (b % 4u) * 3u + (s - 3u)) : ((15u + b * 5u + s) % N_EXP)))
                : ((b * 5u + s * 7u) % N_EXP);
            ids[(size_t)b * K_USED + s] = (int32_t)e;
            seen[e]++;
        }
    }
    unsigned uniq = 0;
    for (unsigned e = 0; e < N_EXP; e++) if (seen[e]) uniq++;

    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * IN_D * sizeof(float));
    ds4_gpu_tensor *tids = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *tmid = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * FF_D * sizeof(float));
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * OUT_D * sizeof(float));
    ds4_gpu_tensor *towned = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *tmids = ds4_gpu_tensor_alloc((uint64_t)B * K_USED * FF_D * sizeof(uint16_t));
    int ok = tx && tids && tmid && tout && towned && tmids &&
             ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(tx, 0, x, (uint64_t)B * IN_D * sizeof(float)) &&
             ds4_gpu_tensor_write(tids, 0, ids, (uint64_t)B * K_USED * sizeof(int32_t));
    const int warmup = 4, iters = 8;
    double ms_untiled = 0.0, ms_tiled = 0.0, ms_nax = 0.0;
    const ds4_ergo_args ra = { .op = DS4_ERGO_RELU2, .dim = FF_D, .rows = B * K_USED };
    for (int it = 0; it < warmup + iters && ok; it++) {
        const double t0 = now_ms();
        ok = ds4_gpu_begin_commands() &&
             ds4_gpu_ergo_moe_id_map(tmid, map, map_size, up_off, up_eb * N_EXP,
                                     tx, tids, up_qt, IN_D, FF_D, N_EXP, 1u, K_USED, B,
                                     0u, 1u, 0u, N_EXP) &&
             ds4_gpu_ergo_rows_tensor(&ra, tmid, NULL, tmid, NULL, NULL, NULL) &&
             ds4_gpu_ergo_moe_id_map(tout, map, map_size, dn_off, dn_eb * N_EXP,
                                     tmid, tids, dn_qt, FF_D, OUT_D, N_EXP, K_USED, K_USED, B,
                                     0u, 1u, 0u, N_EXP) &&
             ds4_gpu_end_commands() && ds4_gpu_synchronize();
        if (it >= warmup) ms_untiled += now_ms() - t0;
    }
    for (int it = 0; it < warmup + iters && ok; it++) {
        const double t0 = now_ms();
        ok = ds4_gpu_begin_commands() &&
             ds4_gpu_ergo_moe_tiled_map(tout, tmid, map, map_size,
                                        up_off, up_eb * N_EXP, dn_off, dn_eb * N_EXP,
                                        tx, tids, up_qt, dn_qt, IN_D, FF_D, OUT_D,
                                        N_EXP, K_USED, B, 0u, N_EXP) &&
             ds4_gpu_end_commands() && ds4_gpu_synchronize();
        if (it >= warmup) ms_tiled += now_ms() - t0;
    }
    if (ok && B >= 8u && ds4_gpu_core_moe_mm_relu2_bf16_available()) {
        for (int it = 0; it < warmup + iters && ok; it++) {
            const double t0 = now_ms();
            ok = ds4_gpu_begin_commands() &&
                 ds4_gpu_core_moe_mm_relu2_bf16_tensor(
                     tout, tx, tids, towned, tout, tmids,
                     map, map_size, up_off, dn_off, up_qt, dn_qt,
                     N_EXP, 0u, N_EXP, B, K_USED, IN_D, FF_D, OUT_D, 0.0f) &&
                 ds4_gpu_end_commands() && ds4_gpu_synchronize();
            if (it >= warmup) ms_nax += now_ms() - t0;
        }
    }
    ms_untiled /= iters;
    ms_tiled /= iters;
    ms_nax /= iters;
    const double uniq_mb = (double)uniq * (double)(up_eb + dn_eb) / 1e6;
    printf("moe_b8_bench q=%u/%u B=%u skew=%d uniq=%u/%.0fMB untiled=%.3fms tiled=%.3fms (%.2fx, %.0fGB/s)",
           up_qt, dn_qt, B, skewed, uniq, uniq_mb, ms_untiled, ms_tiled,
           ms_tiled > 0.0 ? ms_untiled / ms_tiled : 0.0,
           ms_tiled > 0.0 ? uniq_mb / ms_tiled : 0.0);
    if (ms_nax > 0.0) printf(" nax=%.3fms (tiled/nax=%.2fx)", ms_nax, ms_nax / ms_tiled);
    printf(": %s\n", ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(tmids); ds4_gpu_tensor_free(towned); ds4_gpu_tensor_free(tout);
    ds4_gpu_tensor_free(tmid); ds4_gpu_tensor_free(tids); ds4_gpu_tensor_free(tx);
    free(ids); free(x); free(imp); free(row_d); free(row_u); free(map);
    return ok;
}

static int check_ergo_attn_batch_case(unsigned B, unsigned H, unsigned HK, unsigned HD,
                                      unsigned window, bool split_qkv, unsigned kv0, unsigned kv_stride,
                                      int bench) {
    const unsigned total_heads = H + 2u * HK;
    const float eps = 1e-6f;
    const uint64_t qn_off = 16384u;
    const uint64_t kn_off = qn_off + 16384u;
    const size_t map_size = (size_t)kn_off + 16384u;
    uint8_t *map = calloc(1, map_size);
    float *qkv = malloc((size_t)B * total_heads * HD * sizeof(float));
    float *rope = malloc((size_t)B * HD * sizeof(float));
    float *out_b = malloc((size_t)B * H * HD * sizeof(float));
    float *out_r = malloc((size_t)B * H * HD * sizeof(float));
    float *q_b = malloc((size_t)B * H * HD * sizeof(float));
    float *q_r = malloc((size_t)B * H * HD * sizeof(float));
    if (!map || !qkv || !rope || !out_b || !out_r || !q_b || !q_r) return 0;
    float *qn = (float *)(map + qn_off);
    float *kn = (float *)(map + kn_off);
    for (unsigned i = 0; i < HD; i++) {
        qn[i] = 0.85f + 0.01f * (float)(i % 17u);
        kn[i] = 0.92f + 0.01f * (float)(i % 13u);
    }
    for (size_t i = 0; i < (size_t)B * total_heads * HD; i++)
        qkv[i] = sinf((float)i * 0.13f + 0.2f) * 0.6f;
    unsigned pos[16], cap[16];
    static const unsigned base_pos[16] = { 0u, 17u, 511u, 1025u, 63u, 520u, 3u, 777u,
                                           12u, 255u, 512u, 900u, 1u, 300u, 640u, 1023u };
    for (unsigned r = 0; r < B; r++) {
        pos[r] = bench ? (window ? 700u + r * 31u : 1024u + r * 17u) : base_pos[r % 16u];
        cap[r] = window ? (window + 32u) : (pos[r] + 32u);
        if (cap[r] < 64u) cap[r] = 64u;
        for (unsigned j = 0; j < HD; j += 2u) {
            const double ph = (double)pos[r] / pow(10000.0, (double)j / (double)HD);
            rope[(size_t)r * HD + j] = (float)cos(ph);
            rope[(size_t)r * HD + j + 1u] = (float)sin(ph);
        }
    }
    ds4_gpu_tensor *tqkv = ds4_gpu_tensor_alloc((uint64_t)B * total_heads * HD * sizeof(float));
    ds4_gpu_tensor *trope = ds4_gpu_tensor_alloc((uint64_t)B * HD * sizeof(float));
    ds4_gpu_tensor *tqb = ds4_gpu_tensor_alloc((uint64_t)B * H * HD * sizeof(float));
    ds4_gpu_tensor *tqr = ds4_gpu_tensor_alloc((uint64_t)B * H * HD * sizeof(float));
    ds4_gpu_tensor *tab = ds4_gpu_tensor_alloc((uint64_t)B * H * HD * sizeof(float));
    ds4_gpu_tensor *tar = ds4_gpu_tensor_alloc((uint64_t)B * H * HD * sizeof(float));
    ds4_gpu_tensor *kv_b[16], *kv_r[16];
    memset(kv_b, 0, sizeof(kv_b));
    memset(kv_r, 0, sizeof(kv_r));
    int ok = tqkv && trope && tqb && tqr && tab && tar &&
             ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(tqkv, 0, qkv, (uint64_t)B * total_heads * HD * sizeof(float)) &&
             ds4_gpu_tensor_write(trope, 0, rope, (uint64_t)B * HD * sizeof(float));
    for (unsigned r = 0; r < B && ok; r++) {
        const size_t n_u16 = (size_t)2u * cap[r] * kv_stride * HD;
        uint16_t *init_kv = malloc(n_u16 * sizeof(uint16_t));
        if (!init_kv) { ok = 0; break; }
        for (size_t i = 0; i < n_u16; i++)
            init_kv[i] = ergo_f32_to_bf16(sinf((float)((i + r * 37u) % 4093u) * 0.09f) * 0.4f);
        kv_b[r] = ds4_gpu_tensor_alloc((uint64_t)n_u16 * sizeof(uint16_t));
        kv_r[r] = ds4_gpu_tensor_alloc((uint64_t)n_u16 * sizeof(uint16_t));
        ok = kv_b[r] && kv_r[r] &&
             ds4_gpu_tensor_write(kv_b[r], 0, init_kv, (uint64_t)n_u16 * sizeof(uint16_t)) &&
             ds4_gpu_tensor_write(kv_r[r], 0, init_kv, (uint64_t)n_u16 * sizeof(uint16_t));
        free(init_kv);
    }
    ds4_gpu_ergo_attn_row arows[16];
    for (unsigned r = 0; r < B; r++) {
        arows[r] = (ds4_gpu_ergo_attn_row){
            .kv = kv_b[r], .pos = pos[r], .cap = cap[r], .kv0 = kv0, .kv_stride = kv_stride
        };
    }
    if (ok) {
        poison_tensor(tqb, (size_t)B * H * HD);
        poison_tensor(tab, (size_t)B * H * HD);
        poison_tensor(tqr, (size_t)B * H * HD);
        poison_tensor(tar, (size_t)B * H * HD);
        ok = ds4_gpu_begin_commands() &&
             ds4_gpu_ergo_attn_batch_map(arows, B, H, HK, HD, window, split_qkv, eps,
                                         tqb, tab, tqkv, trope, map, map_size,
                                         qn_off, (uint64_t)HD * sizeof(float),
                                         kn_off, (uint64_t)HD * sizeof(float)) &&
             ds4_gpu_end_commands() &&
             ds4_gpu_tensor_read(tqb, 0, q_b, (uint64_t)B * H * HD * sizeof(float)) &&
             ds4_gpu_tensor_read(tab, 0, out_b, (uint64_t)B * H * HD * sizeof(float));
    }
    if (ok && ds4_gpu_begin_commands()) {
        for (unsigned r = 0; r < B && ok; r++) {
            ds4_gpu_tensor *qkv_v = split_qkv ? NULL : ds4_gpu_tensor_view(tqkv, (uint64_t)r * total_heads * HD * sizeof(float),
                                                                           (uint64_t)total_heads * HD * sizeof(float));
            ds4_gpu_tensor *q_v = ds4_gpu_tensor_view(tqr, (uint64_t)r * H * HD * sizeof(float),
                                                      (uint64_t)H * HD * sizeof(float));
            ds4_gpu_tensor *a_v = ds4_gpu_tensor_view(tar, (uint64_t)r * H * HD * sizeof(float),
                                                      (uint64_t)H * HD * sizeof(float));
            ds4_gpu_tensor *rp_v = ds4_gpu_tensor_view(trope, (uint64_t)r * HD * sizeof(float),
                                                       (uint64_t)HD * sizeof(float));
            ds4_ergo_args p = {
                .op = DS4_ERGO_PREP, .dim = H * HD, .rows = total_heads,
                .heads = H, .kv_heads = HK, .head_dim = HD,
                .pos = pos[r], .cap = cap[r], .window = window,
                .used = split_qkv ? B : 0u, .expert = split_qkv ? r : 0u,
                .kv0 = kv0, .kv_stride = kv_stride, .eps = eps,
            };
            ok = (split_qkv || qkv_v) && q_v && a_v && rp_v &&
                 ds4_gpu_ergo_rows_map(&p, q_v, kv_r[r], split_qkv ? tqkv : qkv_v,
                                       map, map_size, qn_off, (uint64_t)HD * sizeof(float),
                                       kn_off, (uint64_t)HD * sizeof(float), NULL, rp_v);
            if (ok) {
                p.op = DS4_ERGO_ATTN;
                p.rows = H;
                p.used = 0u;
                p.expert = 0u;
                ok = ds4_gpu_ergo_rows_map(&p, a_v, kv_r[r], q_v, NULL, 0u, 0u, 0u, 0u, 0u, NULL, NULL);
            }
            ds4_gpu_tensor_free(rp_v); ds4_gpu_tensor_free(a_v);
            ds4_gpu_tensor_free(q_v); ds4_gpu_tensor_free(qkv_v);
        }
        const int end_ok = ds4_gpu_end_commands();
        ok = ok && end_ok &&
             ds4_gpu_tensor_read(tqr, 0, q_r, (uint64_t)B * H * HD * sizeof(float)) &&
             ds4_gpu_tensor_read(tar, 0, out_r, (uint64_t)B * H * HD * sizeof(float));
    } else {
        ok = 0;
    }
    double max_q = 0.0, max_a = 0.0;
    unsigned kv_diffs = 0;
    for (size_t i = 0; ok && i < (size_t)B * H * HD; i++) {
        const double eq = fabs((double)q_b[i] - (double)q_r[i]);
        const double ea = fabs((double)out_b[i] - (double)out_r[i]);
        if (!isfinite(q_b[i]) || eq > 1e-6) ok = 0;
        if (!isfinite(out_b[i]) || ea > 5e-3 * (1.0 + fabs((double)out_r[i]))) ok = 0;
        if (eq > max_q) max_q = eq;
        if (ea > max_a) max_a = ea;
    }
    for (unsigned r = 0; ok && r < B; r++) {
        const size_t n_u16 = (size_t)2u * cap[r] * kv_stride * HD;
        uint16_t *kb = malloc(n_u16 * sizeof(uint16_t));
        uint16_t *kr = malloc(n_u16 * sizeof(uint16_t));
        if (!kb || !kr ||
            !ds4_gpu_tensor_read(kv_b[r], 0, kb, (uint64_t)n_u16 * sizeof(uint16_t)) ||
            !ds4_gpu_tensor_read(kv_r[r], 0, kr, (uint64_t)n_u16 * sizeof(uint16_t))) {
            ok = 0;
        } else {
            for (size_t i = 0; i < n_u16; i++) if (kb[i] != kr[i]) kv_diffs++;
        }
        free(kr); free(kb);
    }
    if (kv_diffs) ok = 0;
    double ms_batch = 0.0, ms_loop = 0.0;
    if (ok && bench) {
        const int warmup = 4, iters = 12;
        for (int it = 0; it < warmup + iters && ok; it++) {
            const double t0 = now_ms();
            ok = ds4_gpu_begin_commands() &&
                 ds4_gpu_ergo_attn_batch_map(arows, B, H, HK, HD, window, split_qkv, eps,
                                             tqb, tab, tqkv, trope, map, map_size,
                                             qn_off, (uint64_t)HD * sizeof(float),
                                             kn_off, (uint64_t)HD * sizeof(float)) &&
                 ds4_gpu_end_commands() && ds4_gpu_synchronize();
            if (it >= warmup) ms_batch += now_ms() - t0;
        }
        for (int it = 0; it < warmup + iters && ok; it++) {
            const double t0 = now_ms();
            if (!ds4_gpu_begin_commands()) { ok = 0; break; }
            for (unsigned r = 0; r < B && ok; r++) {
                ds4_gpu_tensor *qkv_v = split_qkv ? NULL : ds4_gpu_tensor_view(tqkv, (uint64_t)r * total_heads * HD * sizeof(float),
                                                                               (uint64_t)total_heads * HD * sizeof(float));
                ds4_gpu_tensor *q_v = ds4_gpu_tensor_view(tqr, (uint64_t)r * H * HD * sizeof(float),
                                                          (uint64_t)H * HD * sizeof(float));
                ds4_gpu_tensor *a_v = ds4_gpu_tensor_view(tar, (uint64_t)r * H * HD * sizeof(float),
                                                          (uint64_t)H * HD * sizeof(float));
                ds4_gpu_tensor *rp_v = ds4_gpu_tensor_view(trope, (uint64_t)r * HD * sizeof(float),
                                                           (uint64_t)HD * sizeof(float));
                ds4_ergo_args p = {
                    .op = DS4_ERGO_PREP, .dim = H * HD, .rows = total_heads,
                    .heads = H, .kv_heads = HK, .head_dim = HD,
                    .pos = pos[r], .cap = cap[r], .window = window,
                    .used = split_qkv ? B : 0u, .expert = split_qkv ? r : 0u,
                    .kv0 = kv0, .kv_stride = kv_stride, .eps = eps,
                };
                ok = (split_qkv || qkv_v) && q_v && a_v && rp_v &&
                     ds4_gpu_ergo_rows_map(&p, q_v, kv_r[r], split_qkv ? tqkv : qkv_v,
                                           map, map_size, qn_off, (uint64_t)HD * sizeof(float),
                                           kn_off, (uint64_t)HD * sizeof(float), NULL, rp_v);
                if (ok) {
                    p.op = DS4_ERGO_ATTN;
                    p.rows = H;
                    p.used = 0u;
                    p.expert = 0u;
                    ok = ds4_gpu_ergo_rows_map(&p, a_v, kv_r[r], q_v, NULL, 0u, 0u, 0u, 0u, 0u, NULL, NULL);
                }
                ds4_gpu_tensor_free(rp_v); ds4_gpu_tensor_free(a_v);
                ds4_gpu_tensor_free(q_v); ds4_gpu_tensor_free(qkv_v);
            }
            const int end_ok = ds4_gpu_end_commands();
            ok = ok && end_ok && ds4_gpu_synchronize();
            if (it >= warmup) ms_loop += now_ms() - t0;
        }
        ms_batch /= iters;
        ms_loop /= iters;
    }
    printf("attn_batch B=%u H=%u/%u D=%u win=%u split=%d kv=%u/%u q=%.2g a=%.2g kv_diff=%u",
           B, H, HK, HD, window, split_qkv ? 1 : 0, kv0, kv_stride, max_q, max_a, kv_diffs);
    if (bench) printf(" (%.3fms vs %.3fms, %.2fx)", ms_batch, ms_loop, ms_batch > 0.0 ? ms_loop / ms_batch : 0.0);
    printf(": %s\n", ok ? "ok" : "FAIL");
    for (unsigned r = 0; r < B; r++) { ds4_gpu_tensor_free(kv_r[r]); ds4_gpu_tensor_free(kv_b[r]); }
    ds4_gpu_tensor_free(tar); ds4_gpu_tensor_free(tab); ds4_gpu_tensor_free(tqr);
    ds4_gpu_tensor_free(tqb); ds4_gpu_tensor_free(trope); ds4_gpu_tensor_free(tqkv);
    free(q_r); free(q_b); free(out_r); free(out_b); free(rope); free(qkv); free(map);
    return ok;
}

static int check_ergo_bf16_qkv_and_wide_bench(void) {
    const char *orig_wide = getenv("DS4_ERGO_BF16_MV_WIDE");
    const char *orig_staged = getenv("DS4_ERGO_BF16_STAGED");
    char *saved_wide = orig_wide ? strdup(orig_wide) : NULL;
    char *saved_staged = orig_staged ? strdup(orig_staged) : NULL;
    int ok = 1;
    {
        enum { IN_D = 512, Q_R = 128, KV_R = 32, B_MAX = 16 };
        const size_t q_bytes = (size_t)Q_R * IN_D * sizeof(uint16_t);
        const size_t kv_bytes = (size_t)KV_R * IN_D * sizeof(uint16_t);
        const uint64_t q_off = 16384u;
        const uint64_t k_off = q_off + ((q_bytes + 32767u) & ~16383u);
        const uint64_t v_off = k_off + ((kv_bytes + 32767u) & ~16383u);
        const size_t map_size = (size_t)(v_off + kv_bytes + 16384u);
        uint8_t *map = calloc(1, map_size);
        float *wtmp = malloc((size_t)Q_R * IN_D * sizeof(float));
        float *x = malloc((size_t)B_MAX * IN_D * sizeof(float));
        const size_t out_n = (size_t)B_MAX * (Q_R + 2u * KV_R);
        float *of = malloc(out_n * sizeof(float));
        float *or_ = malloc(out_n * sizeof(float));
        if (!map || !wtmp || !x || !of || !or_) ok = 0;
        if (ok) {
            for (unsigned i = 0; i < Q_R * IN_D; i++) wtmp[i] = sinf((float)i * 0.13f) * 0.5f;
            ds4q_f32_to_bf16_row(wtmp, (uint16_t *)(map + q_off), (int64_t)Q_R * IN_D);
            for (unsigned i = 0; i < KV_R * IN_D; i++) wtmp[i] = cosf((float)i * 0.17f) * 0.5f;
            ds4q_f32_to_bf16_row(wtmp, (uint16_t *)(map + k_off), (int64_t)KV_R * IN_D);
            for (unsigned i = 0; i < KV_R * IN_D; i++) wtmp[i] = sinf((float)i * 0.19f + 0.4f) * 0.5f;
            ds4q_f32_to_bf16_row(wtmp, (uint16_t *)(map + v_off), (int64_t)KV_R * IN_D);
            for (unsigned i = 0; i < B_MAX * IN_D; i++) x[i] = ergo_bf(sinf((float)i * 0.07f));
        }
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B_MAX * IN_D * sizeof(float));
        ds4_gpu_tensor *tof = ds4_gpu_tensor_alloc((uint64_t)out_n * sizeof(float));
        ds4_gpu_tensor *tor = ds4_gpu_tensor_alloc((uint64_t)out_n * sizeof(float));
        ok = ok && tx && tof && tor && ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(tx, 0, x, (uint64_t)B_MAX * IN_D * sizeof(float));
        static const unsigned bs[] = { 1u, 2u, 3u, 4u, 7u, 8u, 9u, 12u, 16u };
        for (size_t bi = 0; ok && bi < sizeof(bs) / sizeof(bs[0]); bi++) {
            const unsigned B = bs[bi];
            const size_t n_el = (size_t)B * (Q_R + 2u * KV_R);
            const uint64_t qo_b = (uint64_t)B * Q_R * sizeof(float);
            const uint64_t ko_b = (uint64_t)B * KV_R * sizeof(float);
            poison_tensor(tof, n_el);
            poison_tensor(tor, n_el);
            ds4_gpu_tensor *qv = ds4_gpu_tensor_view(tor, 0u, qo_b);
            ds4_gpu_tensor *kv = ds4_gpu_tensor_view(tor, qo_b, ko_b);
            ds4_gpu_tensor *vv = ds4_gpu_tensor_view(tor, qo_b + ko_b, ko_b);
            setenv("DS4_ERGO_BF16_MV_WIDE", "0", 1);
            setenv("DS4_ERGO_BF16_STAGED", "0", 1);
            ok = qv && kv && vv && ds4_gpu_begin_commands() &&
                 ds4_gpu_ergo_project_qkv_map(tof, map, map_size, q_off, k_off, v_off, tx, IN_D, Q_R, KV_R, B) &&
                 ds4_gpu_ergo_project_map(qv, map, map_size, q_off, q_bytes, tx, 30u, IN_D, Q_R, B) &&
                 ds4_gpu_ergo_project_map(kv, map, map_size, k_off, kv_bytes, tx, 30u, IN_D, KV_R, B) &&
                 ds4_gpu_ergo_project_map(vv, map, map_size, v_off, kv_bytes, tx, 30u, IN_D, KV_R, B) &&
                 ds4_gpu_end_commands() &&
                 ds4_gpu_tensor_read(tof, 0, of, (uint64_t)n_el * sizeof(float)) &&
                 ds4_gpu_tensor_read(tor, 0, or_, (uint64_t)n_el * sizeof(float));
            ds4_gpu_tensor_free(vv); ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(qv);
            double worst = 0.0;
            for (size_t i = 0; ok && i < n_el; i++) {
                const double e = fabs((double)of[i] - (double)or_[i]);
                if (!isfinite(of[i]) || e > 2e-4 * (1.0 + fabs((double)or_[i]))) ok = 0;
                if (e > worst) worst = e;
            }
            printf("project_qkv_tp B=%u max_err=%.3g: %s\n", B, worst, ok ? "ok" : "FAIL");
        }
        ds4_gpu_tensor_free(tor); ds4_gpu_tensor_free(tof); ds4_gpu_tensor_free(tx);
        free(or_); free(of); free(x); free(wtmp); free(map);
    }
    if (ok) {
        enum { IN_D = 512, MAX_R = 96, B_MAX = 33 };
        const size_t w_bytes = (size_t)MAX_R * IN_D * sizeof(uint16_t);
        const uint64_t w_off = 16384u;
        const size_t map_size = (size_t)(w_off + w_bytes + 16384u);
        uint8_t *map = calloc(1, map_size);
        float *wtmp = malloc((size_t)MAX_R * IN_D * sizeof(float));
        float *x = malloc((size_t)B_MAX * IN_D * sizeof(float));
        float *of = malloc((size_t)B_MAX * MAX_R * sizeof(float));
        float *or_ = malloc((size_t)B_MAX * MAX_R * sizeof(float));
        if (!map || !wtmp || !x || !of || !or_) ok = 0;
        if (ok) {
            for (unsigned i = 0; i < MAX_R * IN_D; i++) wtmp[i] = sinf((float)i * 0.11f + 0.3f) * 0.4f;
            ds4q_f32_to_bf16_row(wtmp, (uint16_t *)(map + w_off), (int64_t)MAX_R * IN_D);
            for (unsigned i = 0; i < B_MAX * IN_D; i++) x[i] = ergo_bf(cosf((float)i * 0.05f));
        }
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B_MAX * IN_D * sizeof(float));
        ds4_gpu_tensor *tof = ds4_gpu_tensor_alloc((uint64_t)B_MAX * MAX_R * sizeof(float));
        ds4_gpu_tensor *tor = ds4_gpu_tensor_alloc((uint64_t)B_MAX * MAX_R * sizeof(float));
        ok = ok && tx && tof && tor && ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(tx, 0, x, (uint64_t)B_MAX * IN_D * sizeof(float));
        static const struct { unsigned R; unsigned B; unsigned k_off; unsigned width; } wcases[] = {
            { 96u,  9u,   0u, 512u },
            { 96u, 12u, 256u, 256u },
            { 96u, 16u,   0u, 512u },
            { 70u, 16u, 256u, 256u },
            { 96u, 17u,   0u, 512u },
            { 96u, 33u, 256u, 256u },
        };
        for (size_t ci = 0; ok && ci < sizeof(wcases) / sizeof(wcases[0]); ci++) {
            const unsigned R = wcases[ci].R, B = wcases[ci].B;
            const unsigned ko = wcases[ci].k_off, wd = wcases[ci].width;
            const size_t n_el = (size_t)B * R;
            poison_tensor(tof, n_el);
            poison_tensor(tor, n_el);
            setenv("DS4_ERGO_BF16_STAGED", "0", 1);
            setenv("DS4_ERGO_BF16_MV_WIDE", "1", 1);
            ok = ds4_gpu_begin_commands() &&
                 ds4_gpu_ergo_project_slice_map(tof, map, map_size, w_off, (uint64_t)R * IN_D * 2u,
                                                tx, 30u, IN_D, ko, wd, R, R, 0u, B) &&
                 ds4_gpu_end_commands() &&
                 ds4_gpu_tensor_read(tof, 0, of, (uint64_t)n_el * sizeof(float));
            setenv("DS4_ERGO_BF16_MV_WIDE", "0", 1);
            ok = ok && ds4_gpu_begin_commands() &&
                 ds4_gpu_ergo_project_slice_map(tor, map, map_size, w_off, (uint64_t)R * IN_D * 2u,
                                                tx, 30u, IN_D, ko, wd, R, R, 0u, B) &&
                 ds4_gpu_end_commands() &&
                 ds4_gpu_tensor_read(tor, 0, or_, (uint64_t)n_el * sizeof(float));
            double worst = 0.0;
            for (size_t i = 0; ok && i < n_el; i++) {
                const double e = fabs((double)of[i] - (double)or_[i]);
                if (!isfinite(of[i]) || e > 2e-4 * (1.0 + fabs((double)or_[i]))) ok = 0;
                if (e > worst) worst = e;
            }
            printf("bf16_wide1 R=%u B=%u k=%u+%u max_err=%.3g: %s\n", R, B, ko, wd, worst, ok ? "ok" : "FAIL");
        }
        ds4_gpu_tensor_free(tor); ds4_gpu_tensor_free(tof); ds4_gpu_tensor_free(tx);
        free(or_); free(of); free(x); free(wtmp); free(map);
    }
    if (ok) {
        enum { IN_D = 8192, MAX_R = 16384, B_MAX = 16 };
        const size_t w_bytes = (size_t)MAX_R * IN_D * sizeof(uint16_t);
        const uint64_t w_off = 16384u;
        const size_t map_size = (size_t)(w_off + w_bytes + 16384u);
        uint8_t *map = calloc(1, map_size);
        float *x = malloc((size_t)B_MAX * IN_D * sizeof(float));
        if (!map || !x) ok = 0;
        if (ok) {
            uint16_t *w16 = (uint16_t *)(map + w_off);
            for (size_t i = 0; i < (size_t)IN_D; i++) w16[i] = ergo_f32_to_bf16(sinf((float)i * 0.11f) * 0.25f);
            for (unsigned r = 1u; r < MAX_R; r++) memcpy(w16 + (size_t)r * IN_D, w16, (size_t)IN_D * sizeof(uint16_t));
            for (size_t i = 0; i < (size_t)B_MAX * IN_D; i++) x[i] = ergo_bf(cosf((float)(i % IN_D) * 0.07f) * 0.5f);
        }
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B_MAX * IN_D * sizeof(float));
        ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)B_MAX * MAX_R * sizeof(float));
        ok = ok && tx && to && ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(tx, 0, x, (uint64_t)B_MAX * IN_D * sizeof(float));
        static const struct { const char *name; unsigned R; unsigned B; int slice; } cases[] = {
            { "qkv_solo",   10240u,  4u, 0 },
            { "qkv_solo",   10240u,  8u, 0 },
            { "qkv_solo",   10240u, 12u, 0 },
            { "qkv_solo",   10240u, 16u, 0 },
            { "dense_8k",    8192u,  4u, 0 },
            { "dense_8k",    8192u,  8u, 0 },
            { "dense_8k",    8192u, 12u, 0 },
            { "dense_8k",    8192u, 16u, 0 },
            { "router",       256u,  8u, 0 },
            { "router",       256u, 16u, 0 },
            { "head_16k",   16384u,  8u, 0 },
            { "head_16k",   16384u, 12u, 0 },
            { "head_16k",   16384u, 16u, 0 },
            { "vocab_o32",  16352u, 16u, 0 },
            { "tp_kslice",   8192u,  4u, 1 },
            { "tp_kslice",   8192u,  8u, 1 },
            { "tp_kslice",   8192u, 12u, 1 },
            { "tp_kslice",   8192u, 16u, 1 },
            { "tp_qkv",      6400u,  8u, 2 },
            { "tp_qkv",      6400u, 12u, 2 },
            { "tp_qkv",      6400u, 16u, 2 },
        };
        const int warmup = 6, iters = 10;
        restore_env("DS4_ERGO_BF16_STAGED", saved_staged);
        if (ok) {
            setenv("DS4_ERGO_BF16_MV_WIDE", "1", 1);
            ok = ds4_gpu_begin_commands() &&
                 ds4_gpu_ergo_project_map(to, map, map_size, w_off, (uint64_t)MAX_R * IN_D * 2u,
                                          tx, 30u, IN_D, MAX_R, 4u) &&
                 ds4_gpu_end_commands() && ds4_gpu_synchronize();
        }
        for (size_t ci = 0; ok && ci < sizeof(cases) / sizeof(cases[0]); ci++) {
            const unsigned R = cases[ci].R, B = cases[ci].B;
            const int sl = cases[ci].slice;
            double ms_new = 0.0, ms_old = 0.0;
            for (int mode = 0; mode < 2 && ok; mode++) {
                setenv("DS4_ERGO_BF16_MV_WIDE", mode == 0 ? "1" : "0", 1);
                double acc = 0.0;
                for (int it = 0; it < warmup + iters && ok; it++) {
                    const double t0 = now_ms();
                    if (sl == 0) {
                        ok = ds4_gpu_begin_commands() &&
                             ds4_gpu_ergo_project_map(to, map, map_size, w_off, (uint64_t)R * IN_D * 2u,
                                                      tx, 30u, IN_D, R, B) &&
                             ds4_gpu_end_commands() && ds4_gpu_synchronize();
                    } else if (sl == 1) {
                        ok = ds4_gpu_begin_commands() &&
                             ds4_gpu_ergo_project_slice_map(to, map, map_size, w_off, (uint64_t)R * IN_D * 2u,
                                                            tx, 30u, IN_D, 4096u, 4096u, R, R, 0u, B) &&
                             ds4_gpu_end_commands() && ds4_gpu_synchronize();
                    } else if (mode == 0) {
                        ok = ds4_gpu_begin_commands() &&
                             ds4_gpu_ergo_project_qkv_map(to, map, map_size, w_off,
                                                          w_off + (uint64_t)5120u * IN_D * 2u,
                                                          w_off + (uint64_t)5760u * IN_D * 2u,
                                                          tx, IN_D, 5120u, 640u, B) &&
                             ds4_gpu_end_commands() && ds4_gpu_synchronize();
                    } else {
                        const uint64_t qb = (uint64_t)B * 5120u * sizeof(float);
                        const uint64_t kb = (uint64_t)B * 640u * sizeof(float);
                        ds4_gpu_tensor *qv = ds4_gpu_tensor_view(to, 0u, qb);
                        ds4_gpu_tensor *kv = ds4_gpu_tensor_view(to, qb, kb);
                        ds4_gpu_tensor *vv = ds4_gpu_tensor_view(to, qb + kb, kb);
                        if (B >= 9u) ds4_gpu_core_mm_same_input(1);
                        ok = qv && kv && vv && ds4_gpu_begin_commands() &&
                             ds4_gpu_ergo_project_map(qv, map, map_size, w_off, (uint64_t)5120u * IN_D * 2u,
                                                      tx, 30u, IN_D, 5120u, B) &&
                             ds4_gpu_ergo_project_map(kv, map, map_size, w_off + (uint64_t)5120u * IN_D * 2u,
                                                      (uint64_t)640u * IN_D * 2u, tx, 30u, IN_D, 640u, B) &&
                             ds4_gpu_ergo_project_map(vv, map, map_size, w_off + (uint64_t)5760u * IN_D * 2u,
                                                      (uint64_t)640u * IN_D * 2u, tx, 30u, IN_D, 640u, B) &&
                             ds4_gpu_end_commands() && ds4_gpu_synchronize();
                        if (B >= 9u) ds4_gpu_core_mm_same_input(0);
                        ds4_gpu_tensor_free(vv); ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(qv);
                    }
                    if (it >= warmup) acc += now_ms() - t0;
                }
                if (mode == 0) ms_new = acc / iters;
                else ms_old = acc / iters;
            }
            const double mb = (double)R * (sl == 1 ? 4096.0 : (double)IN_D) * 2.0 / 1e6;
            printf("bf16_bench %-9s R=%u B=%u %.1fMB new=%.3fms (%.0fGB/s) old=%.3fms (%.0fGB/s) ratio=%.2fx: %s\n",
                   cases[ci].name, R, B, mb, ms_new, ms_new > 0.0 ? mb / ms_new : 0.0,
                   ms_old, ms_old > 0.0 ? mb / ms_old : 0.0,
                   ms_new > 0.0 ? ms_old / ms_new : 0.0, ok ? "ok" : "FAIL");
        }
        ds4_gpu_tensor_free(to); ds4_gpu_tensor_free(tx);
        free(x); free(map);
    }
    restore_env("DS4_ERGO_BF16_STAGED", saved_staged);
    restore_env("DS4_ERGO_BF16_MV_WIDE", saved_wide);
    free(saved_staged);
    free(saved_wide);
    return ok;
}

static int check_q8_staged_prefill(void) {
    const char *orig_q8 = getenv("DS4_ERGO_Q8_STAGED");
    char *saved_q8 = orig_q8 ? strdup(orig_q8) : NULL;
    int ok = 1;
    static const struct {
        unsigned R, FULL_K, K_OFF, W, B, out_stride, out_col0;
    } cases[] = {
        {  64u,  512u,   0u,  512u,   9u,  64u,  0u },
        {  64u,  512u,   0u,  512u,  17u,  96u, 16u },
        {  64u,  448u,  64u,  384u,  17u,  96u, 16u },
        {  64u,  448u,  64u,  384u,  65u, 128u, 32u },
        {  64u,  320u,  32u,  288u,  17u,  64u,  0u },
        {  64u,  320u,  32u,  288u,  32u,  96u, 16u },
        {  64u,  320u,  32u,  288u,  65u, 128u, 32u },
        {  80u,  512u,  32u,  480u,  17u, 112u, 16u },
        { 128u, 1536u, 256u, 1024u,  65u, 192u, 32u },
        { 128u, 2048u,   0u, 2048u, 128u, 128u,  0u },
    };
    for (size_t ci = 0; ok && ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const unsigned R = cases[ci].R, FULL_K = cases[ci].FULL_K, K_OFF = cases[ci].K_OFF;
        const unsigned W = cases[ci].W, B = cases[ci].B;
        const unsigned out_stride = cases[ci].out_stride, out_col0 = cases[ci].out_col0;
        const size_t stride = ds4q_row_size(DS4Q_TYPE_Q8_0, FULL_K);
        const size_t w_bytes = (size_t)R * stride;
        const size_t map_size = 65536u + w_bytes;
        const uint64_t w_off = 16384u;
        uint8_t *map = calloc(1, map_size);
        float *src = malloc((size_t)R * FULL_K * sizeof(float));
        float *deq = malloc((size_t)R * FULL_K * sizeof(float));
        float *x = malloc((size_t)B * W * sizeof(float));
        float *init_out = malloc((size_t)B * out_stride * sizeof(float));
        float *out_new = malloc((size_t)B * out_stride * sizeof(float));
        float *out_ref = malloc((size_t)B * out_stride * sizeof(float));
        float *importance = malloc((size_t)FULL_K * sizeof(float));
        if (!map || !src || !deq || !x || !init_out || !out_new || !out_ref || !importance) {
            free(importance); free(out_ref); free(out_new); free(init_out);
            free(x); free(deq); free(src); free(map);
            ok = 0;
            break;
        }
        for (unsigned i = 0; i < R * FULL_K; i++) src[i] = sinf(i * 0.037f) * cosf(i * 0.19f);
        for (unsigned i = 0; i < FULL_K; i++) importance[i] = 1.0f;
        ds4q_quantize_init(DS4Q_TYPE_Q8_0);
        if (ds4q_quantize_chunk(DS4Q_TYPE_Q8_0, src, map + w_off, 0, R, FULL_K, importance) != R * stride) ok = 0;
        for (unsigned r = 0; ok && r < R; r++) {
            if (!deq_row_any(DS4Q_TYPE_Q8_0, map + w_off + (size_t)r * stride,
                             deq + (size_t)r * FULL_K, FULL_K)) {
                ok = 0;
            }
        }
        for (unsigned i = 0; i < B * W; i++) {
            float v = sinf(i * 0.043f) * 2.0f;
            if (i % 257u == 0u) v = 131072.0f;
            x[i] = ergo_bf(v);
        }
        for (unsigned b = 0; b < B; b++) {
            for (unsigned c = 0; c < out_stride; c++) {
                init_out[(size_t)b * out_stride + c] = (c < out_col0 || c >= out_col0 + R) ? 9.5f : NAN;
            }
        }
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)B * W * sizeof(float));
        ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)B * out_stride * sizeof(float));
        ok = ok && xt && ot && ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(xt, 0, x, (uint64_t)B * W * sizeof(float));
        if (ok) {
            setenv("DS4_ERGO_Q8_STAGED", "1", 1);
            ok = ds4_gpu_tensor_write(ot, 0, init_out, (uint64_t)B * out_stride * sizeof(float)) &&
                 ds4_gpu_ergo_project_slice_map(ot, map, map_size, w_off, w_bytes, xt,
                                                DS4Q_TYPE_Q8_0, FULL_K, K_OFF, W, R, out_stride, out_col0, B) &&
                 ds4_gpu_tensor_read(ot, 0, out_new, (uint64_t)B * out_stride * sizeof(float));
        }
        if (ok) {
            setenv("DS4_ERGO_Q8_STAGED", "0", 1);
            ok = ds4_gpu_tensor_write(ot, 0, init_out, (uint64_t)B * out_stride * sizeof(float)) &&
                 ds4_gpu_ergo_project_slice_map(ot, map, map_size, w_off, w_bytes, xt,
                                                DS4Q_TYPE_Q8_0, FULL_K, K_OFF, W, R, out_stride, out_col0, B) &&
                 ds4_gpu_tensor_read(ot, 0, out_ref, (uint64_t)B * out_stride * sizeof(float));
        }
        double worst = 0.0, worst_cpu = 0.0;
        for (unsigned b = 0; ok && b < B; b++) {
            for (unsigned c = 0; c < out_stride; c++) {
                const float a = out_new[(size_t)b * out_stride + c];
                const float r = out_ref[(size_t)b * out_stride + c];
                if (c < out_col0 || c >= out_col0 + R) {
                    if (a != 9.5f || r != 9.5f) ok = 0;
                    continue;
                }
                const unsigned row = c - out_col0;
                double dot = 0.0, abs_sum = 0.0;
                for (unsigned k = 0; k < W; k++) {
                    const double term = (double)deq[(size_t)row * FULL_K + K_OFF + k] *
                                        (double)x[(size_t)b * W + k];
                    dot += term;
                    abs_sum += fabs(term);
                }
                const double tol = 2e-6 * (1.0 + abs_sum);
                const double err_cpu = fabs((double)a - dot);
                const double err_ref = fabs((double)a - (double)r);
                if (!isfinite(a) || !isfinite(r) || err_cpu > tol || err_ref > 2.0 * tol) ok = 0;
                if (err_ref > worst) worst = err_ref;
                if (err_cpu > worst_cpu) worst_cpu = err_cpu;
            }
        }
        printf("q8_staged parity R=%u K=%u+%u/%u B=%u stride=%u col0=%u cpu_err=%.6g ref_diff=%.6g: %s\n",
               R, K_OFF, W, FULL_K, B, out_stride, out_col0, worst_cpu, worst, ok ? "ok" : "FAIL");
        ds4_gpu_tensor_free(ot);
        ds4_gpu_tensor_free(xt);
        free(importance); free(out_ref); free(out_new); free(init_out);
        free(x); free(deq); free(src); free(map);
    }
    if (ok) {
        enum { R = 64, W = 256, B = 17 };
        const size_t stride = ds4q_row_size(DS4Q_TYPE_Q8_0, W);
        const size_t w_bytes = (size_t)R * stride;
        const size_t map_size = 65536u + w_bytes;
        const uint64_t w_off = 16384u;
        uint8_t *map = calloc(1, map_size);
        float *src = malloc((size_t)R * W * sizeof(float));
        float *x = malloc((size_t)B * W * sizeof(float));
        float *out_fast = malloc((size_t)B * R * sizeof(float));
        float *out_qual = malloc((size_t)B * R * sizeof(float));
        float *importance = malloc((size_t)W * sizeof(float));
        if (!map || !src || !x || !out_fast || !out_qual || !importance) {
            ok = 0;
        } else {
            for (unsigned i = 0; i < R * W; i++) src[i] = 1.0f;
            for (unsigned i = 0; i < W; i++) importance[i] = 1.0f;
            ds4q_quantize_init(DS4Q_TYPE_Q8_0);
            if (ds4q_quantize_chunk(DS4Q_TYPE_Q8_0, src, map + w_off, 0, R, W, importance) != w_bytes) ok = 0;
            for (unsigned i = 0; i < B * W; i++) x[i] = 1.0f + 1.0f / 1024.0f;
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)B * W * sizeof(float));
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)B * R * sizeof(float));
            ok = ok && xt && ot && ds4_gpu_set_model_map(map, map_size) &&
                 ds4_gpu_tensor_write(xt, 0, x, (uint64_t)B * W * sizeof(float));
            const bool saved_qual = ds4_gpu_quality_mode() != 0;
            setenv("DS4_ERGO_Q8_STAGED", "1", 1);
            if (ok) {
                ds4_gpu_set_quality(false);
                poison_tensor(ot, (size_t)B * R);
                ok = ds4_gpu_ergo_project_map(ot, map, map_size, w_off, w_bytes,
                                              xt, DS4Q_TYPE_Q8_0, W, R, B) &&
                     ds4_gpu_tensor_read(ot, 0, out_fast, (uint64_t)B * R * sizeof(float));
            }
            if (ok) {
                ds4_gpu_set_quality(true);
                poison_tensor(ot, (size_t)B * R);
                ok = ds4_gpu_ergo_project_map(ot, map, map_size, w_off, w_bytes,
                                              xt, DS4Q_TYPE_Q8_0, W, R, B) &&
                     ds4_gpu_tensor_read(ot, 0, out_qual, (uint64_t)B * R * sizeof(float));
            }
            ds4_gpu_set_quality(saved_qual);
            float deq_row[W];
            if (!deq_row_any(DS4Q_TYPE_Q8_0, map + w_off, deq_row, W)) ok = 0;
            const double w_val = (double)deq_row[0];
            double max_fast_err = 0.0, max_qual_err = 0.0;
            for (size_t i = 0; ok && i < (size_t)B * R; i++) {
                const double ef = fabs((double)out_fast[i] - (double)W * w_val);
                const double eq = fabs((double)out_qual[i] - (double)W * w_val * (1.0 + 1.0 / 1024.0));
                if (!isfinite(out_fast[i]) || !isfinite(out_qual[i]) || ef > 1e-3 || eq > 1e-3) ok = 0;
                if (ef > max_fast_err) max_fast_err = ef;
                if (eq > max_qual_err) max_qual_err = eq;
            }
            printf("q8_staged quality_bypass B=%u fast_err=%.6g qual_err=%.6g: %s\n",
                   B, max_fast_err, max_qual_err, ok ? "ok" : "FAIL");
            ds4_gpu_tensor_free(ot);
            ds4_gpu_tensor_free(xt);
        }
        free(importance); free(out_qual); free(out_fast); free(x); free(src); free(map);
    }
    if (ok) {
        enum { IN_D = 512, Q_R = 256, KV_R = 128, B = 64 };
        const size_t stride = ds4q_row_size(DS4Q_TYPE_Q8_0, IN_D);
        const size_t total_rows = Q_R + 2u * KV_R;
        const size_t w_bytes = total_rows * stride;
        const size_t map_size = 65536u + w_bytes;
        const uint64_t w_off = 16384u;
        uint8_t *map = calloc(1, map_size);
        float *src = malloc(total_rows * IN_D * sizeof(float));
        float *deq = malloc(total_rows * IN_D * sizeof(float));
        float *x = malloc((size_t)B * IN_D * sizeof(float));
        float *out_new = malloc((size_t)B * total_rows * sizeof(float));
        float *out_ref = malloc((size_t)B * total_rows * sizeof(float));
        float *importance = malloc(IN_D * sizeof(float));
        if (!map || !src || !deq || !x || !out_new || !out_ref || !importance) {
            ok = 0;
        } else {
            for (size_t i = 0; i < total_rows * IN_D; i++) src[i] = sinf(i * 0.023f) * cosf(i * 0.13f);
            for (unsigned i = 0; i < IN_D; i++) importance[i] = 1.0f;
            ds4q_quantize_init(DS4Q_TYPE_Q8_0);
            if (ds4q_quantize_chunk(DS4Q_TYPE_Q8_0, src, map + w_off, 0, total_rows, IN_D, importance) != w_bytes) ok = 0;
            for (size_t r = 0; ok && r < total_rows; r++) {
                if (!deq_row_any(DS4Q_TYPE_Q8_0, map + w_off + r * stride, deq + r * IN_D, IN_D)) ok = 0;
            }
            for (unsigned i = 0; i < B * IN_D; i++) x[i] = ergo_bf(sinf(i * 0.031f) + (i % 199u == 0u ? 131072.0f : 0.0f));
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)B * IN_D * sizeof(float));
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)B * total_rows * sizeof(float));
            const uint64_t qb = (uint64_t)B * Q_R * sizeof(float);
            const uint64_t kb = (uint64_t)B * KV_R * sizeof(float);
            ds4_gpu_tensor *qv = ot ? ds4_gpu_tensor_view(ot, 0u, qb) : NULL;
            ds4_gpu_tensor *kv = ot ? ds4_gpu_tensor_view(ot, qb, kb) : NULL;
            ds4_gpu_tensor *vv = ot ? ds4_gpu_tensor_view(ot, qb + kb, kb) : NULL;
            const uint64_t q_off = w_off;
            const uint64_t k_off = w_off + (uint64_t)Q_R * stride;
            const uint64_t v_off = k_off + (uint64_t)KV_R * stride;
            ok = ok && xt && ot && qv && kv && vv &&
                 ds4_gpu_set_model_map(map, map_size) &&
                 ds4_gpu_tensor_write(xt, 0, x, (uint64_t)B * IN_D * sizeof(float));
            for (int mode = 0; ok && mode < 2; mode++) {
                setenv("DS4_ERGO_Q8_STAGED", mode == 0 ? "1" : "0", 1);
                poison_tensor(ot, (size_t)B * total_rows);
                ds4_gpu_core_mm_same_input(1);
                if (ds4_gpu_begin_commands()) {
                    const int b_ok =
                        ds4_gpu_ergo_project_map(qv, map, map_size, q_off, (uint64_t)Q_R * stride,
                                                 xt, DS4Q_TYPE_Q8_0, IN_D, Q_R, B) &&
                        ds4_gpu_ergo_project_map(kv, map, map_size, k_off, (uint64_t)KV_R * stride,
                                                 xt, DS4Q_TYPE_Q8_0, IN_D, KV_R, B) &&
                        ds4_gpu_ergo_project_map(vv, map, map_size, v_off, (uint64_t)KV_R * stride,
                                                 xt, DS4Q_TYPE_Q8_0, IN_D, KV_R, B);
                    ok = ds4_gpu_end_commands() && b_ok && ds4_gpu_synchronize() &&
                         ds4_gpu_tensor_read(ot, 0, mode == 0 ? out_new : out_ref,
                                             (uint64_t)B * total_rows * sizeof(float));
                } else {
                    ok = 0;
                }
                ds4_gpu_core_mm_same_input(0);
            }
            const size_t seg_out[3] = { 0u, (size_t)B * Q_R, (size_t)B * (Q_R + KV_R) };
            const size_t seg_row0[3] = { 0u, Q_R, Q_R + KV_R };
            const size_t seg_rows[3] = { Q_R, KV_R, KV_R };
            double worst = 0.0, worst_cpu = 0.0;
            for (int s = 0; ok && s < 3; s++) {
                for (unsigned b = 0; ok && b < B; b++) {
                    for (size_t r = 0; r < seg_rows[s]; r++) {
                        const size_t idx = seg_out[s] + (size_t)b * seg_rows[s] + r;
                        const float a = out_new[idx];
                        const float rf = out_ref[idx];
                        double dot = 0.0, abs_sum = 0.0;
                        for (unsigned k = 0; k < IN_D; k++) {
                            const double term = (double)deq[(seg_row0[s] + r) * IN_D + k] *
                                                (double)x[(size_t)b * IN_D + k];
                            dot += term;
                            abs_sum += fabs(term);
                        }
                        const double tol = 2e-6 * (1.0 + abs_sum);
                        const double err_cpu = fabs((double)a - dot);
                        const double err_ref = fabs((double)a - (double)rf);
                        if (!isfinite(a) || !isfinite(rf) || err_cpu > tol || err_ref > 2.0 * tol) ok = 0;
                        if (err_ref > worst) worst = err_ref;
                        if (err_cpu > worst_cpu) worst_cpu = err_cpu;
                    }
                }
            }
            printf("q8_staged qkv same_input B=%u cpu_err=%.6g ref_diff=%.6g: %s\n",
                   B, worst_cpu, worst, ok ? "ok" : "FAIL");
            ds4_gpu_tensor_free(vv); ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(qv);
            ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(xt);
        }
        free(importance); free(out_ref); free(out_new); free(x); free(deq); free(src); free(map);
    }
    if (ok && getenv("DS4_ERGO_Q8_PREFILL_BENCH")) {
        enum { MAX_K = 8192, MAX_R = 16384, MAX_B = 2048 };
        const size_t q8_stride = ds4q_row_size(DS4Q_TYPE_Q8_0, MAX_K);
        const size_t bf_stride = (size_t)MAX_K * 2u;
        const size_t w_q8_bytes = (size_t)MAX_R * q8_stride;
        const size_t w_bf_bytes = (size_t)MAX_R * bf_stride;
        const size_t map_size = 65536u + w_q8_bytes + w_bf_bytes;
        const uint64_t q8_off = 16384u;
        const uint64_t bf_off = 32768u + w_q8_bytes;
        uint8_t *map = calloc(1, map_size);
        float *x = malloc((size_t)MAX_B * MAX_K * sizeof(float));
        if (!map || !x) {
            ok = 0;
        } else {
            for (size_t i = 0; i < (size_t)MAX_B * MAX_K; i++) x[i] = ergo_bf(sinf((float)(i & 1023u) * 0.01f));
            for (size_t i = 0; i < w_q8_bytes; i += 34u) {
                map[q8_off + i] = 0x00u;
                map[q8_off + i + 1u] = 0x3cu;
                for (size_t j = 2u; j < 34u; j++) map[q8_off + i + j] = (uint8_t)((i + j) & 0x3fu);
            }
            for (size_t i = 0; i < w_bf_bytes; i += 2u) {
                map[bf_off + i] = 0x80u;
                map[bf_off + i + 1u] = 0x3fu;
            }
            ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)MAX_B * MAX_K * sizeof(float));
            ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)MAX_B * MAX_R * sizeof(float));
            ok = tx && to && ds4_gpu_set_model_map(map, map_size) &&
                 ds4_gpu_tensor_write(tx, 0, x, (uint64_t)MAX_B * MAX_K * sizeof(float));
            static const struct { const char *name; unsigned K, R, B; } bcases[] = {
                { "qkv_5120",  5120u, 10240u,  512u },
                { "qkv_5120",  5120u, 10240u, 2048u },
                { "out_8192",  8192u,  5120u,  512u },
                { "out_8192",  8192u,  5120u, 2048u },
                { "ffn_16k",   5120u, 16384u,  512u },
                { "ffn_16k",   5120u, 16384u, 2048u },
                { "b16_5120",  5120u,  5120u,   16u },
                { "b64_5120",  5120u,  5120u,   64u },
            };
            const int warmup = 4, iters = 8;
            for (size_t ci = 0; ok && ci < sizeof(bcases) / sizeof(bcases[0]); ci++) {
                const unsigned K = bcases[ci].K, R = bcases[ci].R, B = bcases[ci].B;
                double ms[3] = { 0.0, 0.0, 0.0 };
                for (int mode = 0; mode < 3 && ok; mode++) {
                    if (mode == 0) setenv("DS4_ERGO_Q8_STAGED", "1", 1);
                    else if (mode == 1) setenv("DS4_ERGO_Q8_STAGED", "0", 1);
                    else restore_env("DS4_ERGO_Q8_STAGED", saved_q8);
                    double acc = 0.0;
                    for (int it = 0; it < warmup + iters && ok; it++) {
                        const double t0 = now_ms();
                        if (ds4_gpu_begin_commands()) {
                            const int b_ok = mode < 2
                                ? ds4_gpu_ergo_project_map(to, map, map_size, q8_off,
                                                           (uint64_t)R * ds4q_row_size(DS4Q_TYPE_Q8_0, K),
                                                           tx, DS4Q_TYPE_Q8_0, K, R, B)
                                : ds4_gpu_ergo_project_map(to, map, map_size, bf_off,
                                                           (uint64_t)R * K * 2u,
                                                           tx, DS4Q_TYPE_BF16, K, R, B);
                            ok = ds4_gpu_end_commands() && b_ok && ds4_gpu_synchronize();
                        } else {
                            ok = 0;
                        }
                        if (it >= warmup) acc += now_ms() - t0;
                    }
                    ms[mode] = acc / iters;
                }
                printf("q8_prefill_bench %-9s K=%u R=%u B=%u q8_new=%.3fms q8_old=%.3fms bf16=%.3fms speedup=%.2fx vs_bf16=%.2fx\n",
                       bcases[ci].name, K, R, B, ms[0], ms[1], ms[2],
                       ms[0] > 0.0 ? ms[1] / ms[0] : 0.0,
                       ms[0] > 0.0 ? ms[2] / ms[0] : 0.0);
            }
            ds4_gpu_tensor_free(to);
            ds4_gpu_tensor_free(tx);
        }
        free(x);
        free(map);
    }
    restore_env("DS4_ERGO_Q8_STAGED", saved_q8);
    free(saved_q8);
    return ok;
}

static int check_ergo_embed_map_case(uint32_t vocab, uint32_t embd, uint32_t n_tok) {
    const uint64_t tbl_off = 16384u;
    const uint64_t tbl_bytes = (uint64_t)vocab * embd * sizeof(float);
    const size_t map_size = (size_t)(tbl_off + tbl_bytes + 16384u);
    uint8_t *map = calloc(1, map_size);
    int32_t *toks = malloc((size_t)n_tok * sizeof(int32_t));
    float *got = malloc((size_t)n_tok * embd * sizeof(float));
    if (!map || !toks || !got) return 0;
    float *tbl = (float *)(map + tbl_off);
    for (size_t i = 0; i < (size_t)vocab * embd; i++)
        tbl[i] = sinf((float)(i % 9973u) * 0.13f) + (float)(i / embd) * 0.01f;
    for (uint32_t t = 0; t < n_tok; t++) {
        if (t == n_tok - 1u && n_tok >= 4u) toks[t] = (int32_t)vocab + 5;
        else if (t == n_tok - 2u && n_tok >= 8u) toks[t] = -1;
        else toks[t] = (int32_t)((t * 37u + 3u) % vocab);
    }
    ds4_gpu_tensor *ttok = ds4_gpu_tensor_alloc((uint64_t)n_tok * sizeof(int32_t));
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc((uint64_t)n_tok * embd * sizeof(float));
    int ok = ttok && tout && ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(ttok, 0, toks, (uint64_t)n_tok * sizeof(int32_t));
    if (ok) poison_tensor(tout, (size_t)n_tok * embd);
    ok = ok && ds4_gpu_begin_commands() &&
         ds4_gpu_ergo_embed_map(tout, ttok, map, map_size, tbl_off, tbl_bytes, vocab, n_tok, embd) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(tout, 0, got, (uint64_t)n_tok * embd * sizeof(float));
    for (uint32_t t = 0; ok && t < n_tok; t++) {
        const int32_t id = toks[t];
        const bool valid = id >= 0 && (uint32_t)id < vocab;
        for (uint32_t c = 0; c < embd; c++) {
            const float want = valid ? tbl[(size_t)(uint32_t)id * embd + c] : 0.0f;
            if (memcmp(&got[(size_t)t * embd + c], &want, sizeof(float)) != 0) { ok = 0; break; }
        }
    }
    printf("ergo_embed_map V=%u E=%u B=%u: %s\n", vocab, embd, n_tok, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(tout);
    ds4_gpu_tensor_free(ttok);
    free(got);
    free(toks);
    free(map);
    return ok;
}

static int check_ergo_embed_map(void) {
    return check_ergo_embed_map_case(64u, 8192u, 1u) &&
           check_ergo_embed_map_case(64u, 8192u, 9u) &&
           check_ergo_embed_map_case(64u, 8192u, 16u) &&
           check_ergo_embed_map_case(128u, 70u, 7u);
}

static int run_ergo_resident_layer_bench(void) {
    enum {
        NLAYER = 2, E = 8192, H = 64, HK = 8, HD = 128,
        QKV_R = (H + 2 * HK) * HD, NE = 256, K_USED = 8,
        FF_EXP = 4096, FF_SH = 8192, KV_CAP = 32768, MAX_B = 512
    };
    const uint64_t q8_e = ds4q_row_size(DS4Q_TYPE_Q8_0, E);
    const uint64_t iq2_e = ds4q_row_size((ds4q_type)16, E);
    const uint64_t q2k_f = ds4q_row_size((ds4q_type)10, FF_EXP);
    const uint64_t qkv_b = (uint64_t)QKV_R * q8_e;
    const uint64_t out_b = (uint64_t)E * q8_e;
    const uint64_t sh_up_b = (uint64_t)FF_SH * q8_e;
    const uint64_t sh_dn_b = (uint64_t)E * q8_e;
    const uint64_t rtr_b = (uint64_t)NE * E * sizeof(uint16_t);
    const uint64_t up_exp_b = (uint64_t)NE * FF_EXP * iq2_e;
    const uint64_t dn_exp_b = (uint64_t)NE * E * q2k_f;
    const uint64_t meta_b = 16384u * 8u;
    const uint64_t layer_stride = ((qkv_b + out_b + sh_up_b + sh_dn_b + rtr_b + up_exp_b + dn_exp_b + meta_b + 16383ull) & ~16383ull);
    const uint64_t base_off = 16384ull;
    const uint64_t map_size = base_off + (uint64_t)NLAYER * layer_stride + 16384ull;
    printf("ergo_resident_layer_bench: allocating %u rotating production MoE layers (%.2f GB > SLC)...\n",
           (unsigned)NLAYER, (double)map_size / 1e9);
    uint8_t *map = calloc(1, (size_t)map_size);
    if (!map) {
        fprintf(stderr, "ergo_resident_layer_bench: failed to allocate %.2f GB arena\n", (double)map_size / 1e9);
        return 0;
    }
    uint64_t qkv_off[NLAYER], out_off[NLAYER], sh_up_off[NLAYER], sh_dn_off[NLAYER];
    uint64_t rtr_off[NLAYER], up_off[NLAYER], dn_off[NLAYER];
    uint64_t an_off[NLAYER], qn_off[NLAYER], kn_off[NLAYER], pan_off[NLAYER], ar_off[NLAYER];
    uint64_t fn_off[NLAYER], rb_off[NLAYER], en_off[NLAYER], pfn_off[NLAYER], fr_off[NLAYER];
    for (unsigned l = 0; l < NLAYER; l++) {
        uint64_t cur = base_off + (uint64_t)l * layer_stride;
        qkv_off[l] = cur; cur += (qkv_b + 16383ull) & ~16383ull;
        out_off[l] = cur; cur += (out_b + 16383ull) & ~16383ull;
        sh_up_off[l] = cur; cur += (sh_up_b + 16383ull) & ~16383ull;
        sh_dn_off[l] = cur; cur += (sh_dn_b + 16383ull) & ~16383ull;
        rtr_off[l] = cur; cur += (rtr_b + 16383ull) & ~16383ull;
        up_off[l] = cur; cur += (up_exp_b + 16383ull) & ~16383ull;
        dn_off[l] = cur; cur += (dn_exp_b + 16383ull) & ~16383ull;
        an_off[l] = cur; cur += 16384ull;
        qn_off[l] = cur; cur += 4096ull;
        kn_off[l] = cur; cur += 4096ull;
        pan_off[l] = cur; cur += 32768ull;
        ar_off[l] = cur; cur += 32768ull;
        fn_off[l] = cur; cur += 32768ull;
        rb_off[l] = cur; cur += 4096ull;
        en_off[l] = cur; cur += (uint64_t)NE * E * sizeof(float);
        cur = (cur + 16383ull) & ~16383ull;
        pfn_off[l] = cur; cur += 32768ull;
        fr_off[l] = cur;

        const uint64_t q8_spans[4][2] = {
            { qkv_off[l], qkv_b }, { out_off[l], out_b },
            { sh_up_off[l], sh_up_b }, { sh_dn_off[l], sh_dn_b }
        };
        for (int s = 0; s < 4; s++) {
            uint8_t *p = map + q8_spans[s][0];
            for (uint64_t i = 0; i < q8_spans[s][1]; i += 34ull) {
                p[i] = 0x00u; p[i + 1u] = 0x30u;
                for (uint64_t j = 2u; j < 34u; j++) p[i + j] = (uint8_t)((i + j + l * 13u) & 0x1fu);
            }
        }
        uint16_t *rp = (uint16_t *)(map + rtr_off[l]);
        for (size_t i = 0; i < (size_t)NE * E; i++)
            rp[i] = ergo_f32_to_bf16(sinf((float)((i + l * 71u) % 4093u) * 0.03f) * 0.05f);
        float *norms[] = {
            (float *)(map + an_off[l]), (float *)(map + pan_off[l]),
            (float *)(map + fn_off[l]), (float *)(map + pfn_off[l])
        };
        for (int s = 0; s < 4; s++)
            for (unsigned i = 0; i < E; i++) norms[s][i] = 0.9f + 0.1f * sinf((float)(i + s) * 0.05f);
        float *qnp = (float *)(map + qn_off[l]), *knp = (float *)(map + kn_off[l]);
        for (unsigned i = 0; i < HD; i++) { qnp[i] = 1.0f; knp[i] = 1.0f; }
        float *arp = (float *)(map + ar_off[l]), *frp = (float *)(map + fr_off[l]);
        for (unsigned i = 0; i < E; i++) { arp[i] = 0.1f; frp[i] = 0.1f; }
        float *enp = (float *)(map + en_off[l]);
        for (size_t i = 0; i < (size_t)NE * E; i++) enp[i] = 1.0f;
    }

    int ok = ds4_gpu_set_model_map(map, map_size);
    ds4_gpu_tensor *state = ds4_gpu_tensor_alloc((uint64_t)MAX_B * E * sizeof(float));
    ds4_gpu_tensor *norm = ds4_gpu_tensor_alloc((uint64_t)MAX_B * E * sizeof(float));
    ds4_gpu_tensor *qkv = ds4_gpu_tensor_alloc((uint64_t)MAX_B * QKV_R * sizeof(float));
    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc((uint64_t)MAX_B * H * HD * sizeof(float));
    ds4_gpu_tensor *attn = ds4_gpu_tensor_alloc((uint64_t)MAX_B * H * HD * sizeof(float));
    ds4_gpu_tensor *branch = ds4_gpu_tensor_alloc((uint64_t)MAX_B * E * sizeof(float));
    ds4_gpu_tensor *shared = ds4_gpu_tensor_alloc((uint64_t)MAX_B * E * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)MAX_B * K_USED * FF_SH * sizeof(float));
    ds4_gpu_tensor *mids_bf16 = ds4_gpu_tensor_alloc((uint64_t)MAX_B * K_USED * FF_EXP * sizeof(uint16_t));
    ds4_gpu_tensor *routes = ds4_gpu_tensor_alloc((uint64_t)MAX_B * K_USED * E * sizeof(float));
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc((uint64_t)MAX_B * NE * sizeof(float));
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc(2ull * MAX_B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *owned = ds4_gpu_tensor_alloc((uint64_t)MAX_B * K_USED * sizeof(int32_t));
    ds4_gpu_tensor *prob = ds4_gpu_tensor_alloc((uint64_t)MAX_B * K_USED * sizeof(float));
    ds4_gpu_tensor *rope = ds4_gpu_tensor_alloc((uint64_t)MAX_B * HD * sizeof(float));
    ds4_gpu_tensor *kv[NLAYER];
    for (unsigned l = 0; l < NLAYER; l++)
        kv[l] = ds4_gpu_tensor_alloc(2ull * HK * KV_CAP * HD * sizeof(uint16_t));
    ok = ok && state && norm && qkv && q && attn && branch && shared && mid && mids_bf16 &&
         routes && scores && sel && owned && prob && rope && kv[0] && kv[1];

    float *init_x = calloc((size_t)MAX_B * E, sizeof(float));
    float *init_rope = calloc((size_t)MAX_B * HD, sizeof(float));
    uint16_t *init_kv = calloc((size_t)2u * HK * KV_CAP * HD, sizeof(uint16_t));
    if (!init_x || !init_rope || !init_kv) ok = 0;
    if (ok) {
        for (size_t i = 0; i < (size_t)MAX_B * E; i++) init_x[i] = ergo_bf(sinf((float)(i % 4093u) * 0.03f) * 0.5f);
        for (size_t i = 0; i < (size_t)MAX_B * HD; i += 2u) { init_rope[i] = 1.0f; init_rope[i + 1u] = 0.0f; }
        ok = ds4_gpu_tensor_write(state, 0, init_x, (uint64_t)MAX_B * E * sizeof(float)) &&
             ds4_gpu_tensor_write(rope, 0, init_rope, (uint64_t)MAX_B * HD * sizeof(float)) &&
             ds4_gpu_tensor_write(kv[0], 0, init_kv, 2ull * HK * KV_CAP * HD * sizeof(uint16_t)) &&
             ds4_gpu_tensor_write(kv[1], 0, init_kv, 2ull * HK * KV_CAP * HD * sizeof(uint16_t));
    }

    static const struct { unsigned B; unsigned pos; const char *label; } cases[] = {
        { 1u,   4096u,  "decode_B1_4K" },
        { 1u,   32750u, "decode_B1_32K" },
        { 8u,   4096u,  "verify_B8_4K" },
        { 12u,  4096u,  "verify_B12_4K" },
        { 12u,  32750u, "verify_B12_32K" },
        { 16u,  4096u,  "verify_B16_4K" },
        { 512u, 0u,     "prefill_B512" },
    };

    const double dense_active_bytes = (double)(qkv_b + out_b + sh_up_b + sh_dn_b + rtr_b);
    const double one_exp_bytes = (double)(FF_EXP * iq2_e + E * q2k_f);
    const double flops_per_tok = 2.0 * (double)E *
        (double)(QKV_R + E + 2u * FF_SH + NE + 2u * K_USED * FF_EXP);

    for (size_t ci = 0; ok && ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const unsigned B = cases[ci].B, pos = cases[ci].pos;
        const int iters = B >= 512u ? 4 : 12;
        double warmup_ms = 0.0;
        while (ok && warmup_ms < 200.0) {
            const double w0 = now_ms();
            if (!ds4_gpu_begin_commands()) { ok = 0; break; }
            for (unsigned l = 0; ok && l < NLAYER; l++) {
                const ds4_ergo_args na = { .op = DS4_ERGO_NORM, .dim = E, .rows = B, .eps = 1e-6f };
                const ds4_ergo_args pa = {
                    .op = DS4_ERGO_PREP, .dim = E, .rows = H + 2u * HK,
                    .heads = H, .kv_heads = HK, .head_dim = HD, .pos = pos, .cap = KV_CAP, .eps = 1e-6f
                };
                const ds4_ergo_args aa = {
                    .op = DS4_ERGO_ATTN, .dim = E, .rows = B * H,
                    .heads = H, .kv_heads = HK, .head_dim = HD, .pos = pos, .cap = KV_CAP, .eps = 1e-6f
                };
                const ds4_ergo_args ma = { .op = DS4_ERGO_MIX, .dim = E, .rows = B, .eps = 1e-6f };
                const ds4_ergo_args ra = { .op = DS4_ERGO_RELU2, .dim = FF_SH, .rows = B };
                const ds4_ergo_args rta = { .op = DS4_ERGO_ROUTE, .dim = E, .rows = B * K_USED, .used = 1u, .eps = 1e-6f, .theta = 2.828427f };
                const ds4_ergo_args sa = { .op = DS4_ERGO_SUM, .dim = E, .rows = B, .used = K_USED };
                ok = ds4_gpu_ergo_rows_map(&na, norm, NULL, state, map, map_size, an_off[l], E * 4u, 0, 0, NULL, NULL) &&
                     ds4_gpu_ergo_project_map(qkv, map, map_size, qkv_off[l], qkv_b, norm, DS4Q_TYPE_Q8_0, E, QKV_R, B) &&
                     (B == 1u ? ds4_gpu_ergo_rows_map(&pa, q, kv[l], qkv, map, map_size, qn_off[l], HD * 4u, kn_off[l], HD * 4u, NULL, rope) : 1) &&
                     ds4_gpu_ergo_rows_map(&aa, attn, kv[l], q, NULL, 0, 0, 0, 0, 0, NULL, NULL) &&
                     ds4_gpu_ergo_project_map(branch, map, map_size, out_off[l], out_b, attn, DS4Q_TYPE_Q8_0, H * HD, E, B) &&
                     ds4_gpu_ergo_rows_map(&ma, state, state, branch, map, map_size, pan_off[l], E * 4u, ar_off[l], E * 4u, NULL, NULL) &&
                     ds4_gpu_ergo_rows_map(&na, norm, NULL, state, map, map_size, fn_off[l], E * 4u, 0, 0, NULL, NULL) &&
                     ds4_gpu_ergo_project_map(scores, map, map_size, rtr_off[l], rtr_b, norm, DS4Q_TYPE_BF16, E, NE, B) &&
                     ds4_gpu_core_moe_router_sigmoid_topk_tensor(sel, prob, scores, map, map_size, rb_off[l], B, NE, K_USED, 1e-20f) &&
                     ds4_gpu_ergo_project_map(mid, map, map_size, sh_up_off[l], sh_up_b, norm, DS4Q_TYPE_Q8_0, E, FF_SH, B) &&
                     ds4_gpu_ergo_rows_tensor(&ra, mid, NULL, mid, NULL, NULL, NULL) &&
                     ds4_gpu_ergo_project_map(shared, map, map_size, sh_dn_off[l], sh_dn_b, mid, DS4Q_TYPE_Q8_0, FF_SH, E, B) &&
                     (B == 1u
                        ? (ds4_gpu_ergo_moe_id_map(mid, map, map_size, up_off[l], up_exp_b, norm, sel, 16u, E, FF_EXP, NE, 1u, K_USED, 1u, 0u, 1u, 0u, NE) &&
                           ds4_gpu_ergo_rows_tensor(&(const ds4_ergo_args){ .op = DS4_ERGO_RELU2, .dim = FF_EXP, .rows = K_USED }, mid, NULL, mid, NULL, NULL, NULL) &&
                           ds4_gpu_ergo_moe_id_map(routes, map, map_size, dn_off[l], dn_exp_b, mid, sel, 10u, FF_EXP, E, NE, K_USED, K_USED, 1u, 0u, 1u, 0u, NE))
                        : (B <= 16u
                            ? ds4_gpu_ergo_moe_tiled_map(routes, mid, map, map_size, up_off[l], up_exp_b, dn_off[l], dn_exp_b, norm, sel, 16u, 10u, E, FF_EXP, E, NE, K_USED, B, 0u, NE)
                            : ds4_gpu_core_moe_mm_relu2_bf16_tensor(routes, norm, sel, owned, routes, mids_bf16, map, map_size, up_off[l], dn_off[l], 16u, 10u, NE, 0u, NE, B, K_USED, E, FF_EXP, E, 0.0f))) &&
                     ds4_gpu_ergo_rows_map(&rta, routes, NULL, routes, map, map_size, en_off[l], (uint64_t)NE * E * 4u, 0, 0, prob, sel) &&
                     ds4_gpu_ergo_rows_tensor(&sa, branch, NULL, routes, NULL, shared, NULL) &&
                     ds4_gpu_ergo_rows_map(&ma, state, state, branch, map, map_size, pfn_off[l], E * 4u, fr_off[l], E * 4u, NULL, NULL);
            }
            ok = ds4_gpu_end_commands() && ok && ds4_gpu_synchronize();
            warmup_ms += now_ms() - w0;
        }
        if (!ok) break;
        const double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) { ok = 0; break; }
        for (int it = 0; ok && it < iters; it++) {
            const unsigned l = (unsigned)it % NLAYER;
            const ds4_ergo_args na = { .op = DS4_ERGO_NORM, .dim = E, .rows = B, .eps = 1e-6f };
            const ds4_ergo_args pa = {
                .op = DS4_ERGO_PREP, .dim = E, .rows = H + 2u * HK,
                .heads = H, .kv_heads = HK, .head_dim = HD, .pos = pos, .cap = KV_CAP, .eps = 1e-6f
            };
            const ds4_ergo_args aa = {
                .op = DS4_ERGO_ATTN, .dim = E, .rows = B * H,
                .heads = H, .kv_heads = HK, .head_dim = HD, .pos = pos, .cap = KV_CAP, .eps = 1e-6f
            };
            const ds4_ergo_args ma = { .op = DS4_ERGO_MIX, .dim = E, .rows = B, .eps = 1e-6f };
            const ds4_ergo_args ra = { .op = DS4_ERGO_RELU2, .dim = FF_SH, .rows = B };
            const ds4_ergo_args rta = { .op = DS4_ERGO_ROUTE, .dim = E, .rows = B * K_USED, .used = 1u, .eps = 1e-6f, .theta = 2.828427f };
            const ds4_ergo_args sa = { .op = DS4_ERGO_SUM, .dim = E, .rows = B, .used = K_USED };
            ok = ds4_gpu_ergo_rows_map(&na, norm, NULL, state, map, map_size, an_off[l], E * 4u, 0, 0, NULL, NULL) &&
                 ds4_gpu_ergo_project_map(qkv, map, map_size, qkv_off[l], qkv_b, norm, DS4Q_TYPE_Q8_0, E, QKV_R, B) &&
                 (B == 1u ? ds4_gpu_ergo_rows_map(&pa, q, kv[l], qkv, map, map_size, qn_off[l], HD * 4u, kn_off[l], HD * 4u, NULL, rope) : 1) &&
                 ds4_gpu_ergo_rows_map(&aa, attn, kv[l], q, NULL, 0, 0, 0, 0, 0, NULL, NULL) &&
                 ds4_gpu_ergo_project_map(branch, map, map_size, out_off[l], out_b, attn, DS4Q_TYPE_Q8_0, H * HD, E, B) &&
                 ds4_gpu_ergo_rows_map(&ma, state, state, branch, map, map_size, pan_off[l], E * 4u, ar_off[l], E * 4u, NULL, NULL) &&
                 ds4_gpu_ergo_rows_map(&na, norm, NULL, state, map, map_size, fn_off[l], E * 4u, 0, 0, NULL, NULL) &&
                 ds4_gpu_ergo_project_map(scores, map, map_size, rtr_off[l], rtr_b, norm, DS4Q_TYPE_BF16, E, NE, B) &&
                 ds4_gpu_core_moe_router_sigmoid_topk_tensor(sel, prob, scores, map, map_size, rb_off[l], B, NE, K_USED, 1e-20f) &&
                 ds4_gpu_ergo_project_map(mid, map, map_size, sh_up_off[l], sh_up_b, norm, DS4Q_TYPE_Q8_0, E, FF_SH, B) &&
                 ds4_gpu_ergo_rows_tensor(&ra, mid, NULL, mid, NULL, NULL, NULL) &&
                 ds4_gpu_ergo_project_map(shared, map, map_size, sh_dn_off[l], sh_dn_b, mid, DS4Q_TYPE_Q8_0, FF_SH, E, B) &&
                 (B == 1u
                    ? (ds4_gpu_ergo_moe_id_map(mid, map, map_size, up_off[l], up_exp_b, norm, sel, 16u, E, FF_EXP, NE, 1u, K_USED, 1u, 0u, 1u, 0u, NE) &&
                       ds4_gpu_ergo_rows_tensor(&(const ds4_ergo_args){ .op = DS4_ERGO_RELU2, .dim = FF_EXP, .rows = K_USED }, mid, NULL, mid, NULL, NULL, NULL) &&
                       ds4_gpu_ergo_moe_id_map(routes, map, map_size, dn_off[l], dn_exp_b, mid, sel, 10u, FF_EXP, E, NE, K_USED, K_USED, 1u, 0u, 1u, 0u, NE))
                    : (B <= 16u
                        ? ds4_gpu_ergo_moe_tiled_map(routes, mid, map, map_size, up_off[l], up_exp_b, dn_off[l], dn_exp_b, norm, sel, 16u, 10u, E, FF_EXP, E, NE, K_USED, B, 0u, NE)
                        : ds4_gpu_core_moe_mm_relu2_bf16_tensor(routes, norm, sel, owned, routes, mids_bf16, map, map_size, up_off[l], dn_off[l], 16u, 10u, NE, 0u, NE, B, K_USED, E, FF_EXP, E, 0.0f))) &&
                 ds4_gpu_ergo_rows_map(&rta, routes, NULL, routes, map, map_size, en_off[l], (uint64_t)NE * E * 4u, 0, 0, prob, sel) &&
                 ds4_gpu_ergo_rows_tensor(&sa, branch, NULL, routes, NULL, shared, NULL) &&
                 ds4_gpu_ergo_rows_map(&ma, state, state, branch, map, map_size, pfn_off[l], E * 4u, fr_off[l], E * 4u, NULL, NULL);
        }
        ok = ds4_gpu_end_commands() && ok && ds4_gpu_synchronize();
        const double ms = (now_ms() - t0) / iters;
        int32_t host_sel[16 * K_USED];
        unsigned uniq_exp = K_USED;
        if (ok && B <= 16u && ds4_gpu_tensor_read(sel, 0, host_sel, (uint64_t)B * K_USED * sizeof(int32_t))) {
            uint8_t seen[NE];
            memset(seen, 0, sizeof(seen));
            uniq_exp = 0u;
            for (unsigned i = 0; i < B * K_USED; i++) {
                const int32_t id = host_sel[i];
                if (id >= 0 && id < NE && !seen[id]) { seen[id] = 1u; uniq_exp++; }
            }
        }
        const double kv_bytes = B <= 16u ? (double)(pos + B) * 2.0 * HK * HD * 2.0 : 0.0;
        const double weight_bytes = dense_active_bytes + (double)uniq_exp * one_exp_bytes + kv_bytes;
        const double gbs = (weight_bytes / 1e9) / (ms / 1e3);
        const double tflops = ((flops_per_tok * (double)B) / 1e12) / (ms / 1e3);
        printf("ergo_resident_layer %-15s B=%-3u pos=%-5u uniq_exp=%-3u ms/layer=%.3f  BW=%.1f GB/s (%.1f%% of 1228.8)  TF=%.1f TFLOPS\n",
               cases[ci].label, B, pos, uniq_exp, ms, gbs, 100.0 * gbs / 1228.8, tflops);
    }

    free(init_kv); free(init_rope); free(init_x);
    for (unsigned l = 0; l < NLAYER; l++) ds4_gpu_tensor_free(kv[l]);
    ds4_gpu_tensor_free(rope); ds4_gpu_tensor_free(prob); ds4_gpu_tensor_free(owned);
    ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(scores); ds4_gpu_tensor_free(routes);
    ds4_gpu_tensor_free(mids_bf16); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(shared);
    ds4_gpu_tensor_free(branch); ds4_gpu_tensor_free(attn); ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(qkv); ds4_gpu_tensor_free(norm); ds4_gpu_tensor_free(state);
    free(map);
    return ok;
}

int main(int argc, char **argv) {
    if (!ds4_gpu_init()) return 1;
    if (argc > 1 && strcmp(argv[1], "--bench-resident-layer") == 0) {
        const int ok = run_ergo_resident_layer_bench();
        ds4_gpu_cleanup();
        return !ok;
    }
    int ok = check_project(30, 7, 1, 768) && check_project(30, 64, 1, 768) &&
             check_project(30, 64, 4, 768) && check_project(30, 64, 8, 768) &&
             check_project(30, 64, 9, 768) && check_project(30, 64, 13, 768) &&
             check_project(30, 64, 15, 768) && check_project(30, 64, 17, 768) &&
             check_project(30, 64, 17, 384) && check_project(30, 64, 32, 1024) &&
             check_project(30, 64, 64, 1024) && check_project(30, 128, 64, 512) &&
             check_project(30, 128, 65, 256) && check_project(30, 128, 65, 768) &&
             check_project(16, 7, 3, 768) && check_project(10, 7, 3, 768) && check_project(39, 7, 3, 768) &&
             check_project(16, 12, 1, 768) && check_project(10, 12, 1, 768) && check_project(39, 12, 1, 768) &&
             check_project(16, 64, 8, 768) && check_project(10, 64, 8, 768) && check_project(39, 64, 8, 768) &&
             check_project(16, 64, 9, 768) && check_project(10, 64, 9, 768) && check_project(39, 64, 9, 768) &&
             check_project(16, 32, 13, 768) && check_project(10, 32, 13, 768) && check_project(39, 32, 13, 768) &&
             check_project(16, 20, 13, 768) && check_project(10, 20, 13, 768) && check_project(39, 20, 13, 768) &&
             check_project(16, 64, 15, 768) && check_project(10, 64, 15, 768) && check_project(39, 64, 15, 768) &&
             check_project(16, 64, 16, 768) && check_project(10, 64, 16, 768) && check_project(39, 64, 16, 768) &&
             check_project(16, 128, 33, 768) && check_project(10, 128, 33, 768) && check_project(39, 128, 33, 768) &&
             check_project(16, 128, 65, 768) && check_project(10, 128, 65, 768) && check_project(39, 128, 65, 768) &&
             check_project(8, 7, 1, 768) && check_project(8, 12, 1, 768) && check_project(8, 64, 1, 768) &&
             check_project(8, 7, 3, 768) && check_project(8, 64, 4, 768) && check_project(8, 64, 8, 768) &&
             check_project(8, 64, 9, 768) && check_project(8, 64, 13, 768) && check_project(8, 20, 13, 768) &&
             check_project(8, 64, 17, 384) && check_project(8, 64, 32, 1024) && check_project(8, 128, 65, 768) &&
             check_slice_map_type(8, 1, 512, 128u, 32u) && check_slice_map_type(8, 4, 512, 128u, 32u) &&
             check_slice_map_type(8, 8, 256, 64u, 0u) && check_slice_map_type(8, 9, 512, 128u, 32u) &&
             check_slice_map_type(8, 17, 256, 64u, 0u) && check_slice_map_type(8, 65, 512, 64u, 0u) &&
             check_q8_rows_exact(64, 768, 0, 768) && check_q8_rows_exact(64, 768, 256, 512) &&
             check_q8_rows_exact(128, 8192, 0, 8192) && check_q8_rows_exact(256, 8192, 3072, 2048) &&
             check_q8_rows_exact(10, 1024, 64, 96) &&
             check_q8_rows_exact(4096, 8192, 2048, 4096) && check_q8_rows_exact(1024, 8192, 4096, 4096) &&
             check_q8_rows_exact(8192, 8192, 0, 8192) && check_q8_rows_exact(4096, 4096, 0, 4096) &&
             check_q8_rows_exact(64, 32768, 16384, 16384) && check_q8_rows_exact(64, 1024, 96, 160) &&
             check_project(8, 64, 1, 32768) && check_project(8, 64, 9, 32768) &&
             check_q8_staged_prefill() &&
             check_slice_map(1, 512) && check_slice_map(4, 512) && check_slice_map(9, 512) &&
             check_slice_map(13, 512) && check_slice_map(17, 256) && check_slice_map(17, 512) &&
             check_slice_map(32, 256) && check_slice_map(32, 512) &&
             check_slice_map(64, 256) && check_slice_map(64, 512) && check_slice_map(65, 512) &&
             check_moe_id_map(16, 1, 1, 1, 0, 8) && check_moe_id_map(16, 1, 4, 2, 0, 5) &&
             check_moe_id_map(16, 1, 8, 3, 4, 2) &&
             check_moe_id_map(16, 1, 12, 2, 0, 5) && check_moe_id_map(16, 1, 16, 1, 0, 8) &&
             check_moe_id_map(10, 2, 1, 1, 0, 8) && check_moe_id_map(10, 2, 4, 2, 5, 3) &&
             check_moe_id_map(10, 2, 8, 3, 6, 2) && check_moe_id_map(10, 2, 16, 2, 5, 3) &&
             check_moe_id_map(39, 1, 1, 1, 0, 8) && check_moe_id_map(39, 1, 4, 2, 0, 5) &&
             check_moe_id_map(39, 2, 8, 3, 4, 2) && check_moe_id_map(39, 2, 16, 3, 4, 2);
    ok = ok && ds4_gpu_core_moe_mm_relu2_bf16_available() &&
         check_moe_relu2_bf16(16, 10, 9, 0, 8, 1) &&
         check_moe_relu2_bf16(16, 10, 17, 0, 5, 1) &&
         check_moe_relu2_bf16(16, 10, 32, 0, 8, 1) &&
         check_moe_relu2_bf16(16, 10, 64, 0, 5, 1) &&
         check_moe_relu2_bf16(16, 10, 65, 5, 3, 1) &&
         check_moe_relu2_bf16(16, 10, 129, 0, 8, 1) &&
         check_moe_relu2_bf16(16, 16, 33, 2, 4, 0) &&
         check_moe_relu2_bf16(10, 10, 65, 0, 8, 1) &&
         check_moe_relu2_bf16(10, 10, 129, 0, 8, 1) &&
         check_moe_relu2_bf16(39, 39, 17, 0, 5, 1) &&
         check_moe_relu2_bf16(39, 39, 129, 4, 4, 1);
    if (ok) {
        const char *orig_tiles = getenv("DS4_CORE_MOE_RELU2_TILES");
        char *saved_tiles = orig_tiles ? strdup(orig_tiles) : NULL;
        setenv("DS4_CORE_MOE_RELU2_TILES", "1", 1);
        ok = check_moe_relu2_bf16(16, 16, 261, 0, 8, 1);
        restore_env("DS4_CORE_MOE_RELU2_TILES", saved_tiles);
        free(saved_tiles);
    }
    if (ok) {
        const char *orig_mode = getenv("DS4_CORE_MOE_RELU2_NAX_MODE");
        char *saved_mode = orig_mode ? strdup(orig_mode) : NULL;
        static const char *const modes[] = { "old", "routed64", "routed128" };
        for (size_t mi = 0; ok && mi < sizeof(modes) / sizeof(modes[0]); mi++) {
            setenv("DS4_CORE_MOE_RELU2_NAX_MODE", modes[mi], 1);
            ok = check_moe_relu2_bf16(16, 10, 17, 0, 5, 1) &&
                 check_moe_relu2_bf16(16, 10, 65, 5, 3, 1) &&
                 check_moe_relu2_bf16(16, 10, 129, 0, 8, 1) &&
                 check_moe_relu2_bf16(39, 39, 129, 4, 4, 1) &&
                 check_moe_relu2_prefill_bench_qt(16u, 10u, 8192, 4096, 8192, 128, 32, 16) &&
                 check_moe_relu2_prefill_bench_qt(16u, 10u, 8192, 4096, 8192, 256, 32, 16) &&
                 check_moe_relu2_prefill_bench_qt(16u, 10u, 8192, 4096, 8192, 512, 32, 16) &&
                 check_moe_relu2_prefill_bench_qt(39u, 39u, 8192, 4096, 8192, 128, 32, 16) &&
                 check_moe_relu2_prefill_bench_qt(39u, 39u, 8192, 4096, 8192, 256, 32, 16) &&
                 check_moe_relu2_prefill_bench_qt(39u, 39u, 8192, 4096, 8192, 512, 32, 16);
        }
        restore_env("DS4_CORE_MOE_RELU2_NAX_MODE", saved_mode);
        free(saved_mode);
    }
    ok = ok &&
         check_moe_relu2_prefill_bench(8192, 4096, 8192, 256, 32, 16);
    ok = ok &&
             check_rows_ops() &&
             check_ergo_fast_wide_and_prep() &&
             check_ergo_fast_attn_case(1, 8, 2, 64, 0, 64, 0, 0, 2) &&
             check_ergo_fast_attn_case(1, 12, 1, 128, 73, 128, 0, 0, 1) &&
             check_ergo_fast_attn_case(1, 16, 2, 128, 17, 64, 0, 0, 2) &&
             check_ergo_fast_attn_case(1, 24, 3, 128, 700, 512, 512, 2, 6) &&
             check_ergo_fast_attn_case(1, 40, 5, 128, 1025, 2048, 0, 1, 8) &&
             check_ergo_fast_attn_case(2, 16, 2, 128, 37, 64, 0, 0, 2) &&
             check_ergo_fast_attn_case(2, 40, 5, 128, 520, 512, 512, 0, 5) &&
             check_ergo_fast_attn_case(3, 8, 2, 64, 190, 128, 128, 0, 2) &&
             check_ergo_fast_attn_case(3, 24, 3, 128, 1020, 2048, 0, 2, 6) &&
             check_ergo_fast_attn_case(4, 16, 2, 128, 1020, 2048, 0, 1, 4) &&
             check_ergo_fast_attn_case(5, 24, 3, 128, 700, 512, 512, 1, 5) &&
             check_ergo_fast_attn_case(7, 40, 5, 128, 1020, 2048, 0, 0, 5) &&
             check_ergo_fast_attn_case(8, 8, 4, 64, 0, 24, 4, 0, 4) &&
             check_ergo_fast_attn_case(8, 8, 4, 64, 0, 32, 0, 0, 4) &&
             check_ergo_fast_attn_case(8, 8, 2, 64, 190, 128, 128, 0, 2) &&
             check_ergo_fast_attn_case(8, 12, 1, 64, 250, 256, 0, 0, 1) &&
             check_ergo_fast_attn_case(8, 40, 5, 128, 700, 512, 512, 1, 8) &&
             check_ergo_fast_attn_case(8, 64, 8, 128, 1020, 2048, 0, 0, 8) &&
             check_ergo_decode_64k_bench(1, 24, 3, 65528, 65536) &&
             check_ergo_decode_64k_bench(8, 24, 3, 65528, 65536) &&
             check_ergo_decode_64k_bench(1, 40, 5, 65528, 65536) &&
             check_ergo_decode_64k_bench(8, 40, 5, 65528, 65536) &&
             check_ergo_decode_64k_bench(12, 64, 8, 65520, 65536) &&
             check_ergo_decode_64k_bench(16, 64, 8, 65520, 65536) &&
             check_ergo_fast_attn_case(9, 16, 2, 128, 0, 64, 0, 0, 2) &&
             check_ergo_fast_attn_case(12, 64, 8, 128, 1020, 2048, 0, 0, 8) &&
             check_ergo_fast_attn_case(12, 64, 8, 128, 700, 512, 512, 0, 8) &&
             check_ergo_fast_attn_case(16, 64, 8, 128, 1020, 2048, 0, 0, 8) &&
             check_ergo_fast_attn_case(16, 64, 8, 128, 700, 512, 512, 1, 10) &&
             check_ergo_embed_map() &&
             check_ergo_fast_attn_case(17, 16, 2, 128, 37, 256, 512, 1, 4) &&
             check_ergo_fast_attn_case(32, 16, 2, 128, 128, 512, 0, 0, 2) &&
             check_ergo_fast_attn_case(33, 16, 2, 128, 700, 512, 512, 1, 4) &&
             check_ergo_fast_attn_case(64, 8, 2, 64, 520, 128, 128, 0, 2) &&
             check_ergo_fast_attn_case(64, 16, 2, 128, 128, 512, 0, 0, 2) &&
             check_ergo_fast_attn_case(65, 16, 2, 128, 700, 512, 512, 1, 4) &&
             check_ergo_fast_attn_case(129, 16, 2, 128, 200, 512, 0, 0, 2) &&
             check_dspark_causal_attn() &&
             check_dflash_flash_attn_case(3, 4, 2, 64, 16, 12, 6, 6, 8, true, false) &&
             check_dflash_flash_attn_case(3, 4, 2, 64, 16, 12, 6, 6, 8, true, true) &&
             check_dflash_flash_attn_case(3, 4, 2, 128, 64, 70, 20, 50, 64, true, false) &&
             check_dflash_flash_attn_case(3, 4, 2, 128, 64, 70, 20, 50, 64, true, true) &&
             check_dflash_flash_attn_case(5, 8, 2, 64, 16, 0, 0, 0, 16, false, false) &&
             check_dflash_flash_attn_case(5, 8, 2, 64, 16, 0, 0, 0, 16, true, true) &&
             check_dflash_flash_attn_case(5, 4, 2, 64, 8, 10, 4, 6, 5, false, false) &&
             check_dflash_flash_attn_case(5, 4, 2, 64, 8, 10, 4, 6, 5, true, false) &&
             check_dflash_flash_attn_case(5, 4, 2, 64, 8, 10, 4, 6, 5, true, true) &&
             check_dflash_flash_attn_case(7, 64, 8, 128, 512, 700, 189, 511, 512, true, false) &&
             check_dflash_flash_attn_case(7, 64, 8, 128, 512, 700, 189, 511, 512, true, true) &&
             check_dflash_flash_attn_case(11, 24, 2, 64, 256, 300, 45, 255, 256, true, true) &&
             check_dflash_flash_attn_case(8, 128, 16, 64, 2048, 3000, 953, 2047, 2048, false, false) &&
             check_dflash_flash_attn_case(8, 64, 8, 128, 32768, 65536, 32769, 32767, 32768, true, false) &&
             check_dflash_flash_attn_case(8, 64, 8, 128, 32768, 65536, 32769, 32767, 32768, true, true) &&
             check_dspark_markov_bias() &&
             check_ergo_moe_tiled_case(16u, 10u, 512u, 256u, 64u, 8u, 2u, 2u, 0u, 8u, 0) &&
             check_ergo_moe_tiled_case(16u, 10u, 512u, 256u, 70u, 8u, 2u, 8u, 0u, 8u, 1) &&
             check_ergo_moe_tiled_case(16u, 10u, 512u, 256u, 64u, 8u, 2u, 12u, 2u, 4u, 1) &&
             check_ergo_moe_tiled_case(16u, 10u, 512u, 256u, 64u, 8u, 2u, 16u, 0u, 8u, 1) &&
             check_ergo_moe_tiled_case(16u, 10u, 512u, 256u, 64u, 8u, 2u, 4u, 4u, 4u, 2) &&
             check_ergo_moe_tiled_case(16u, 16u, 512u, 256u, 64u, 8u, 2u, 8u, 1u, 5u, 1) &&
             check_ergo_moe_tiled_case(10u, 10u, 512u, 256u, 64u, 8u, 2u, 8u, 0u, 8u, 1) &&
             check_ergo_moe_tiled_case(39u, 39u, 512u, 256u, 70u, 8u, 2u, 8u, 2u, 4u, 1) &&
             check_ergo_moe_tiled_case(39u, 39u, 512u, 256u, 70u, 8u, 2u, 16u, 2u, 4u, 1) &&
             check_ergo_moe_b8_bench_case(16u, 10u, 4u, 0) &&
             check_ergo_moe_b8_bench_case(16u, 10u, 8u, 0) &&
             check_ergo_moe_b8_bench_case(16u, 10u, 8u, 1) &&
             check_ergo_moe_b8_bench_case(16u, 10u, 12u, 0) &&
             check_ergo_moe_b8_bench_case(16u, 10u, 16u, 0) &&
             check_ergo_moe_b8_bench_case(39u, 39u, 8u, 1) &&
             check_ergo_moe_b8_bench_case(39u, 39u, 12u, 0) &&
             check_ergo_moe_b8_bench_case(39u, 39u, 16u, 0) &&
             check_ergo_attn_batch_case(2u, 8u, 4u, 64u, 0u, false, 0u, 4u, 0) &&
             check_ergo_attn_batch_case(8u, 16u, 2u, 128u, 512u, false, 0u, 2u, 0) &&
             check_ergo_attn_batch_case(8u, 24u, 3u, 128u, 512u, true, 2u, 8u, 0) &&
             check_ergo_attn_batch_case(8u, 24u, 3u, 128u, 0u, true, 0u, 3u, 0) &&
             check_ergo_attn_batch_case(16u, 16u, 2u, 128u, 0u, false, 0u, 2u, 0) &&
             check_ergo_attn_batch_case(16u, 32u, 4u, 128u, 512u, true, 0u, 4u, 0) &&
             check_ergo_attn_batch_case(8u, 64u, 8u, 128u, 512u, false, 0u, 8u, 1) &&
             check_ergo_attn_batch_case(8u, 64u, 8u, 128u, 0u, false, 0u, 8u, 1) &&
             check_ergo_attn_batch_case(16u, 64u, 8u, 128u, 512u, false, 0u, 8u, 1) &&
             check_ergo_attn_batch_case(16u, 64u, 8u, 128u, 0u, false, 0u, 8u, 1) &&
             check_ergo_bf16_qkv_and_wide_bench();
    if (ok) {
        const char *orig_df_nax = getenv("DS4_DFLASH_ATTN_NAX");
        char *saved_df_nax = orig_df_nax ? strdup(orig_df_nax) : NULL;
        setenv("DS4_DFLASH_ATTN_NAX", "0", 1);
        ok = check_dflash_flash_attn_case(7, 64, 8, 128, 512, 700, 189, 511, 512, true, true);
        restore_env("DS4_DFLASH_ATTN_NAX", saved_df_nax);
        free(saved_df_nax);
    }
    ds4_gpu_cleanup();
    return !ok;
}
