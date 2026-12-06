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

static int check_slice_map(unsigned B, unsigned k_w) {
    enum { FULL_K = 768, K_OFF = 256, ROWS = 64, OUT_STRIDE = 128, OUT_COL0 = 32 };
    const size_t w_bytes = (size_t)ROWS * FULL_K * sizeof(uint16_t);
    const size_t map_size = 65536u + w_bytes;
    const uint64_t w_off = 16384u;
    uint8_t *map = calloc(1, map_size);
    float *src = malloc((size_t)ROWS * FULL_K * sizeof(float));
    float *deq = malloc((size_t)ROWS * FULL_K * sizeof(float));
    float *x = malloc((size_t)B * k_w * sizeof(float));
    float *out = malloc((size_t)B * OUT_STRIDE * sizeof(float));
    if (!map || !src || !deq || !x || !out) return 0;
    for (unsigned i = 0; i < ROWS * FULL_K; i++) src[i] = cosf(i * 0.09f) * 0.5f;
    ds4q_f32_to_bf16_row(src, (uint16_t *)(map + w_off), (int64_t)ROWS * FULL_K);
    for (unsigned r = 0; r < ROWS; r++)
        deq_row_any(DS4Q_TYPE_BF16, map + w_off + (size_t)r * FULL_K * 2, deq + (size_t)r * FULL_K, FULL_K);
    for (unsigned i = 0; i < B * k_w; i++) x[i] = ergo_bf(sinf(i * 0.05f) + (i % 131 == 0 ? 131072.0f : 0.0f));
    for (unsigned i = 0; i < B * OUT_STRIDE; i++) out[i] = 7.25f;

    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)B * k_w * sizeof(float));
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)B * OUT_STRIDE * sizeof(float));
    int ok = xt && ot &&
             ds4_gpu_set_model_map(map, map_size) &&
             ds4_gpu_tensor_write(xt, 0, x, (uint64_t)B * k_w * sizeof(float)) &&
             ds4_gpu_tensor_write(ot, 0, out, (uint64_t)B * OUT_STRIDE * sizeof(float)) &&
             ds4_gpu_ergo_project_slice_map(ot, map, map_size, w_off, w_bytes, xt,
                                            30u, FULL_K, K_OFF, k_w, ROWS, OUT_STRIDE, OUT_COL0, B) &&
             ds4_gpu_tensor_read(ot, 0, out, (uint64_t)B * OUT_STRIDE * sizeof(float));
    double worst = 0.0;
    for (unsigned b = 0; b < B && ok; b++) {
        for (unsigned c = 0; c < OUT_STRIDE; c++) {
            const float got = out[(size_t)b * OUT_STRIDE + c];
            if (c < OUT_COL0 || c >= OUT_COL0 + ROWS) {
                if (got != 7.25f) ok = 0;
                continue;
            }
            const unsigned r = c - OUT_COL0;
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
    printf("slice_map B=%u W=%u max_err=%.6g: %s\n", B, k_w, worst, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(ot);
    ds4_gpu_tensor_free(xt);
    free(out);
    free(x);
    free(deq);
    free(src);
    free(map);
    return ok;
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
    uint16_t *kv_out1 = malloc((size_t)2u * HK * CAP * HD * sizeof(uint16_t));
    uint16_t *kv_out2 = malloc((size_t)2u * HK * CAP * HD * sizeof(uint16_t));
    if (!qkv_split || !qkv_inter || !qn || !kn || !rope || !q_out1 || !q_out2 || !kv_out1 || !kv_out2) return 0;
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
    ds4_gpu_tensor *tkv1 = ds4_gpu_tensor_alloc((uint64_t)2u * HK * CAP * HD * sizeof(uint16_t));
    ds4_gpu_tensor *tkv2 = ds4_gpu_tensor_alloc((uint64_t)2u * HK * CAP * HD * sizeof(uint16_t));
    ok = ok && tqkv1 && tqkv2 && tqn && tkn && trope && tq1 && tq2 && tkv1 && tkv2 &&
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
         ds4_gpu_ergo_rows_tensor(&prep2, tq2, tkv2, tqkv2, tqn, tkn, trope) &&
         ds4_gpu_end_commands() &&
         ds4_gpu_tensor_read(tq1, 0, q_out1, (uint64_t)B * H * HD * sizeof(float)) &&
         ds4_gpu_tensor_read(tq2, 0, q_out2, (uint64_t)B * H * HD * sizeof(float)) &&
         ds4_gpu_tensor_read(tkv1, 0, kv_out1, (uint64_t)2u * HK * CAP * HD * sizeof(uint16_t)) &&
         ds4_gpu_tensor_read(tkv2, 0, kv_out2, (uint64_t)2u * HK * CAP * HD * sizeof(uint16_t)) &&
         memcmp(q_out1, q_out2, (size_t)B * H * HD * sizeof(float)) == 0 &&
         memcmp(kv_out1, kv_out2, (size_t)2u * HK * CAP * HD * sizeof(uint16_t)) == 0;
    printf("ergo_fast_wide_and_prep mix_err=%.6g relu2+prep_split=exact: %s\n", worst, ok ? "ok" : "FAIL");
    ds4_gpu_tensor_free(tkv2); ds4_gpu_tensor_free(tkv1);
    ds4_gpu_tensor_free(tq2); ds4_gpu_tensor_free(tq1);
    ds4_gpu_tensor_free(trope); ds4_gpu_tensor_free(tkn); ds4_gpu_tensor_free(tqn);
    ds4_gpu_tensor_free(tqkv2); ds4_gpu_tensor_free(tqkv1);
    ds4_gpu_tensor_free(tout); ds4_gpu_tensor_free(tv); ds4_gpu_tensor_free(tw);
    ds4_gpu_tensor_free(taux); ds4_gpu_tensor_free(tx);
    free(kv_out2); free(kv_out1); free(q_out2); free(q_out1);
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
                N_EXP, own_first, own_count, B, K_USED, IN_D, FF_D, OUT_D);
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
            N_EXP, 0u, own_count, B, K_USED, IN_D, FF_D, OUT_D);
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

int main(void) {
    if (!ds4_gpu_init()) return 1;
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
             check_slice_map(1, 512) && check_slice_map(4, 512) && check_slice_map(9, 512) &&
             check_slice_map(13, 512) && check_slice_map(17, 256) && check_slice_map(17, 512) &&
             check_slice_map(32, 256) && check_slice_map(32, 512) &&
             check_slice_map(64, 256) && check_slice_map(64, 512) && check_slice_map(65, 512) &&
             check_moe_id_map(16, 1, 1, 1, 0, 8) && check_moe_id_map(16, 1, 4, 2, 0, 5) &&
             check_moe_id_map(16, 1, 8, 3, 4, 2) &&
             check_moe_id_map(10, 2, 1, 1, 0, 8) && check_moe_id_map(10, 2, 4, 2, 5, 3) &&
             check_moe_id_map(10, 2, 8, 3, 6, 2) &&
             check_moe_id_map(39, 1, 1, 1, 0, 8) && check_moe_id_map(39, 1, 4, 2, 0, 5) &&
             check_moe_id_map(39, 2, 8, 3, 4, 2);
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
             check_ergo_fast_attn_case(8, 8, 2, 64, 190, 128, 128, 0, 2) &&
             check_ergo_fast_attn_case(8, 12, 1, 64, 250, 256, 0, 0, 1) &&
             check_ergo_fast_attn_case(8, 40, 5, 128, 700, 512, 512, 1, 8) &&
             check_ergo_fast_attn_case(8, 64, 8, 128, 1020, 2048, 0, 0, 8) &&
             check_ergo_decode_64k_bench(1, 24, 3, 65528, 65536) &&
             check_ergo_decode_64k_bench(8, 24, 3, 65528, 65536) &&
             check_ergo_decode_64k_bench(1, 40, 5, 65528, 65536) &&
             check_ergo_decode_64k_bench(8, 40, 5, 65528, 65536) &&
             check_ergo_fast_attn_case(9, 16, 2, 128, 0, 64, 0, 0, 2) &&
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
             check_dspark_markov_bias();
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
