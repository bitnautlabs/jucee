#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) { (void)fp; return false; }

static void check(int ok, const char *what) {
    if (!ok) { fprintf(stderr, "%s failed\n", what); exit(1); }
}

static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static ds4_gpu_tensor *upload(const void *data, size_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    check(t && ds4_gpu_tensor_write(t, 0, data, bytes), "tensor upload");
    return t;
}

static ds4_gpu_tensor *upload_cache(const float *data, size_t count, bool f16) {
    if (!f16) return upload(data, count * sizeof(float));
    _Float16 *half = malloc(count * sizeof(*half));
    check(half != NULL, "half cache allocation");
    for (size_t i = 0; i < count; i++) half[i] = data[i];
    ds4_gpu_tensor *t = upload(half, count * sizeof(*half));
    free(half);
    return t;
}

static void attention_reference(float *out, const float *q, const float *low,
        const float *kv, const float *kr,
        const int32_t *ids, uint32_t tokens, uint32_t heads, uint32_t dim,
        uint32_t pos, uint32_t cap, uint32_t count, uint32_t nope,
        uint32_t rope, bool selected) {
    double *weights = calloc(count, sizeof(*weights));
    check(weights != NULL, "reference allocation");
    for (uint32_t t = 0; t < tokens; t++) {
        uint32_t visible = selected ? count : (pos + t + 1);
        if (visible > count) visible = count;
        for (uint32_t h = 0; h < heads; h++) {
            const size_t base = ((size_t)t * heads + h) * dim;
            double sum = 0;
            for (uint32_t i = 0; i < visible; i++) {
                const uint32_t row = selected ? (uint32_t)ids[t * count + i] : i;
                double dot = 0;
                weights[i] = 0;
                if (row >= cap) continue;
                for (uint32_t d = 0; d < dim; d++)
                    dot += (double)low[base + d] * kv[(size_t)row * dim + d];
                for (uint32_t d = 0; d < rope; d += 2) {
                    const double theta = row * pow(10000.0, -(double)d / rope);
                    const double x = kr[(size_t)row * rope + d];
                    const double y = kr[(size_t)row * rope + d + 1];
                    const size_t qi = ((size_t)t * heads + h) * (nope + rope) + nope + d;
                    dot += q[qi] * (x * cos(theta) - y * sin(theta)) +
                           q[qi + 1] * (x * sin(theta) + y * cos(theta));
                }
                sum += weights[i] = exp(dot / sqrt(nope + rope));
            }
            for (uint32_t d = 0; d < dim; d++) {
                double value = 0;
                for (uint32_t i = 0; i < visible; i++) {
                    const uint32_t row = selected ? (uint32_t)ids[t * count + i] : i;
                    if (row < cap) value += weights[i] * kv[(size_t)row * dim + d];
                }
                out[base + d] = sum > 0 ? value / sum : 0;
            }
        }
    }
    free(weights);
}

static void attention_case(uint32_t tokens, uint32_t heads, uint32_t dim,
                           uint32_t pos, uint32_t cap, bool selected,
                           bool zero_rope, bool f16) {
    const uint32_t nope = zero_rope ? 256 : 32, rope = zero_rope ? 0 : 64;
    const uint32_t count = selected ? (cap > 2048 ? 2051 : 8) : cap;
    const bool known_answer = selected && !f16;
    const size_t out_n = (size_t)tokens * heads * dim;
    const size_t q_n = (size_t)tokens * heads * (nope + rope);
    const size_t kv_n = (size_t)cap * dim;
    const size_t rope_n = (size_t)cap * rope;
    float *q = calloc(q_n, sizeof(float));
    float *low = calloc(out_n, sizeof(float));
    float *kv = malloc(kv_n * sizeof(float));
    float *kr = calloc(rope_n ? rope_n : 1, sizeof(float));
    int32_t *ids = malloc((size_t)tokens * count * sizeof(int32_t));
    float *ref = malloc(out_n * sizeof(float));
    float *actual = malloc(out_n * sizeof(float));
    float *repeat = malloc(out_n * sizeof(float));
    check(q && low && kv && kr && ids && ref && actual && repeat,
          "host allocation");
    for (size_t i = 0; i < kv_n; i++)
        kv[i] = known_answer ? 1.0f : ((int)(i % 31) - 15) * 0.03125f;
    if (!known_answer) {
        for (size_t i = 0; i < out_n; i++)
            low[i] = ((int)(i % 23) - 11) * 0.015625f;
        for (size_t i = 0; i < q_n; i++)
            q[i] = ((int)(i % 17) - 8) * 0.03125f;
        for (size_t i = 0; i < rope_n; i++)
            kr[i] = ((int)(i % 13) - 6) * 0.0625f;
    }
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t i = 0; i < count; i++) {
            ids[(size_t)t * count + i] = t % 3 == 0 ? -1 :
                (t % 3 == 1 && i % 2 == 0 ? (i == 0 ? -1 : (int32_t)cap) :
                 (int32_t)(i % cap));
        }
    }
    ds4_gpu_tensor *qg = upload(q, q_n * sizeof(float));
    ds4_gpu_tensor *lg = upload(low, out_n * sizeof(float));
    ds4_gpu_tensor *kg = upload_cache(kv, kv_n, f16);
    ds4_gpu_tensor *rg = upload_cache(kr, rope_n ? rope_n : 1, f16);
    ds4_gpu_tensor *ig = selected ? upload(ids, (size_t)tokens * count * sizeof(int32_t)) : NULL;
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_n * sizeof(float));
    check(out != NULL, "output allocation");
    float *oracle = malloc(out_n * sizeof(float));
    check(oracle != NULL, "attention oracle allocation");
    attention_reference(oracle, q, low, kv, kr, ids, tokens, heads, dim,
                        pos, cap, count, nope, rope, selected);
    double elapsed = 0;
    const int runs = 3;
    for (int run = 0; run < runs; run++) {
        check(ds4_gpu_synchronize(), "attention pre-sync");
        const double start = seconds();
        int ok = selected ? ds4_gpu_glm_attention_indexed_batch_lora_tensor(
            out, qg, lg, kg, rg, ig, tokens, count, cap, f16,
            heads, dim, nope, rope, 4096, 10000, 1, 0, 1, 32, 1) :
            ds4_gpu_glm_attention_indexed_batch_lora_causal_tensor(
                out, qg, lg, kg, rg, tokens, pos, count, cap, f16,
                heads, dim, nope, rope, 4096, 10000, 1, 0, 1, 32, 1);
        check(ok && ds4_gpu_synchronize(), "attention launch");
        if (run > 0) elapsed += seconds() - start;
        float *result = run == 0 ? ref : (run == 1 ? actual : repeat);
        check(ds4_gpu_tensor_read(out, 0, result, out_n * sizeof(float)),
              "attention read");
        for (size_t i = 0; i < out_n; i++) {
            const float expected = known_answer ?
                (i / (heads * dim) % 3 == 0 ? 0.0f : 1.0f) : oracle[i];
            if (!isfinite(result[i]) || fabsf(result[i] - expected) > 0.002f) {
                fprintf(stderr, "attention selected=%d tokens=%u heads=%u pos=%u "
                        "run=%d index=%zu: %.9g != %.9g\n", selected, tokens,
                        heads, pos, run, i, result[i], expected);
                exit(1);
            }
        }
        if (run >= 2)
            check(memcmp(actual, repeat, out_n * sizeof(float)) == 0,
                  "attention repeat determinism");
    }
    if (!selected && zero_rope && f16) {
        for (int run = 0; run < 3; run++) {
            check(ds4_gpu_glm_attention_dense_compact_lora_causal_tensor(
                out, lg, kg, pos, tokens, cap, cap, f16, heads, dim, nope),
                "dense compact GEMM attention");
            float *result = run == 0 ? actual : repeat;
            check(ds4_gpu_tensor_read(out, 0, result, out_n * sizeof(float)),
                  "dense compact attention read");
            for (size_t i = 0; i < out_n; i++)
                check(isfinite(result[i]) && fabsf(result[i] - oracle[i]) < 0.002f,
                      "dense compact attention reference");
            if (run > 0)
                check(memcmp(actual, repeat, out_n * sizeof(float)) == 0,
                      "dense compact attention repeat determinism");
        }
    }
    printf("attention selected=%d tokens=%u heads=%u dim=%u pos=%u cap=%u rope=%u f16=%d: "
           "PASS, %.3f ms\n", selected, tokens, heads, dim, pos, cap, rope,
           f16, elapsed * 1000 / (runs - 1));
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(ig);
    ds4_gpu_tensor_free(rg);
    ds4_gpu_tensor_free(kg);
    ds4_gpu_tensor_free(lg);
    ds4_gpu_tensor_free(qg);
    free(oracle);
    free(repeat); free(actual); free(ref); free(ids);
    free(kr); free(kv); free(low); free(q);
}

static void pooled_decode_cases(void) {
#ifdef __APPLE__
    enum { D = 512, H = 8, V = 4, R = 64, C = 2056, S = 2051, B = 17,
           MODEL_BYTES = 65536 };
    unsigned char *model = mmap(NULL, MODEL_BYTES, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANON, -1, 0);
    check(model != MAP_FAILED, "pooled model allocation");
    for (int i = 0; i < H * V * (D / 32); i++) {
        _Float16 scale = 1;
        memcpy(model + i * 34, &scale, sizeof(scale));
        memset(model + i * 34 + 2, 1, 32);
    }
    check(ds4_gpu_set_model_map(model, MODEL_BYTES), "pooled model registration");
    float *kv = malloc(C * D * sizeof(float));
    float *kr = calloc(C * R, sizeof(float));
    float low[H * D], q[H * (32 + R)] = {0}, ref[H * D], actual[H * V];
    int32_t ids[S];
    check(kv && kr, "pooled host allocation");
    for (int i = 0; i < C * D; i++) kv[i] = (i % 31 - 15) * 0.03125f;
    for (int i = 0; i < H * D; i++) low[i] = (i % 23 - 11) * 0.015625f;
    ds4_gpu_tensor *kg = upload_cache(kv, C * D, true);
    ds4_gpu_tensor *rg = upload_cache(kr, C * R, true);
    ds4_gpu_tensor *lg = upload(low, sizeof(low)), *qg = upload(q, sizeof(q));
    ds4_gpu_tensor *ig = ds4_gpu_tensor_alloc(sizeof(ids));
    ds4_gpu_tensor *pl = ds4_gpu_tensor_alloc(B * H * D * sizeof(float));
    ds4_gpu_tensor *pm = ds4_gpu_tensor_alloc(B * H * 2 * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(actual));
    check(ig && pl && pm && out, "pooled workspace allocation");
    for (int tail = 0; tail <= 3; tail++) {
        for (int i = 0; i < S; i++) ids[i] = i < 2048 + tail ? i : -1;
        attention_reference(ref, q, low, kv, kr, ids, 1, H, D, C - 1,
                            C, S, 32, R, true);
        check(ds4_gpu_tensor_write(ig, 0, ids, sizeof(ids)), "pooled ids");
        for (int run = 0; run < 3; run++) {
            check(ds4_gpu_glm_attention_indexed_decode_split_group8_tensor(
                  out, pl, pm, qg, lg, kg, rg, model, MODEL_BYTES, 0,
                  ig, S, false, C, true, H, D, 32, R, V, 4096,
                  128, B, 10000, 1, 0, 1, 32, 1), "pooled split attention");
            check(ds4_gpu_tensor_read(out, 0, actual, sizeof(actual)), "pooled read");
            for (int h = 0; h < H; h++) {
                double expected = 0;
                for (int d = 0; d < D; d++) expected += ref[h * D + d];
                for (int v = 0; v < V; v++)
                    check(isfinite(actual[h * V + v]) &&
                          fabs(actual[h * V + v] - expected) < 0.002,
                          "pooled tail attention reference");
            }
        }
    }
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(pm); ds4_gpu_tensor_free(pl);
    ds4_gpu_tensor_free(ig); ds4_gpu_tensor_free(qg); ds4_gpu_tensor_free(lg);
    ds4_gpu_tensor_free(rg); ds4_gpu_tensor_free(kg);
    ds4_gpu_cleanup();
    free(kr); free(kv); munmap(model, MODEL_BYTES);
    puts("pooled decode padding: PASS");
#endif
}

static void reduction_cases(void) {
    enum { D = 512, N = 128, T = 3, C = 521, H = 8, V = 4, R = 64, MODEL_BYTES = 65536 };
    unsigned char *model = mmap(NULL, MODEL_BYTES, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANON, -1, 0);
    check(model != MAP_FAILED, "test model allocation");
    float *weight = (float *)model, *bias = weight + N;
    float raw[T * N], result[T * N];
    for (int i = 0; i < N; i++) { weight[i] = 1; bias[i] = 0.25f; }
    for (int i = 0; i < T * N; i++) raw[i] = 128 + (i % 29) * 0.125f;
    for (int i = 0; i < H * V * (D / 32); i++) {
        unsigned char *block = model + 4096 + i * 34;
        _Float16 scale = 1;
        memcpy(block, &scale, sizeof(scale));
        memset(block + 2, 1, 32);
    }
    check(ds4_gpu_set_model_map(model, MODEL_BYTES), "test model registration");
    ds4_gpu_tensor *x = upload(raw, sizeof(raw));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(raw));
    for (int run = 0; run < 20; run++) {
        check(ds4_gpu_core_indexer_key_store_tensor(out, x, model, MODEL_BYTES,
              0, N * sizeof(float), 0, T, T, N, R, 4096,
              1e-5f, 10000, 1, 0, 1, 32, 1, false), "indexer normalization");
        check(ds4_gpu_tensor_read(out, 0, result, sizeof(result)), "indexer read");
        for (int t = 0; t < T; t++) {
            double mean = 0, variance = 0;
            for (int i = 0; i < N; i++) mean += raw[t * N + i];
            mean /= N;
            for (int i = 0; i < N; i++) {
                double d = raw[t * N + i] - mean;
                variance += d * d;
            }
            for (int i = 0; i < N; i++) {
                double expected = (raw[t * N + i] - mean) /
                    sqrt(variance / N + 1e-5) + 0.25;
                if (i < R) {
                    const int pair = i ^ 1;
                    const double other = (raw[t * N + pair] - mean) /
                        sqrt(variance / N + 1e-5) + 0.25;
                    const double theta = t * pow(10000, -(double)(i & ~1) / R);
                    expected = expected * cos(theta) +
                        (i & 1 ? other : -other) * sin(theta);
                }
                check(isfinite(result[t * N + i]) &&
                      fabs(result[t * N + i] - expected) < 1e-4,
                      "indexer normalization reference");
            }
        }
    }
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(x);

    float q[T * R], keys[C * R], values[C * V], full[T * V];
    for (int i = 0; i < T * R; i++) q[i] = (i % 7 - 3) * 0.125f;
    for (int i = 0; i < C * R; i++) keys[i] = (i % 11 - 5) * 0.125f;
    for (int i = 0; i < C * V; i++) values[i] = (i % 19 - 9) * 0.125f;
    ds4_gpu_tensor *qg = upload(q, sizeof(q));
    ds4_gpu_tensor *kg = upload(keys, sizeof(keys));
    ds4_gpu_tensor *vg = upload(values, sizeof(values));
    out = ds4_gpu_tensor_alloc(sizeof(full));
    for (int run = 0; run < 20; run++) {
        check(ds4_gpu_core_attention_full_tensor(out, qg, kg, vg,
              C - T, T, C, C, 1, R, V, false), "full attention");
        check(ds4_gpu_tensor_read(out, 0, full, sizeof(full)), "full attention read");
        for (int t = 0; t < T; t++) {
            double sum = 0, acc[V] = {0};
            for (int r = 0; r <= C - T + t; r++) {
                double score = 0;
                for (int d = 0; d < R; d++) score += q[t * R + d] * keys[r * R + d];
                double p = exp(score / sqrt(R));
                sum += p;
                for (int d = 0; d < V; d++) acc[d] += p * values[r * V + d];
            }
            for (int d = 0; d < V; d++)
                check(isfinite(full[t * V + d]) &&
                      fabs(full[t * V + d] - acc[d] / sum) < 1e-5,
                      "full attention reference");
        }
    }
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(vg);
    ds4_gpu_tensor_free(kg); ds4_gpu_tensor_free(qg);

#ifdef __APPLE__
    float *kv = malloc(C * D * sizeof(float));
    float low[H * D] = {0}, sq[H * (32 + R)] = {0}, rope[C * R] = {0};
    int32_t selected[C];
    check(kv != NULL, "split cache allocation");
    for (int i = 0; i < C * D; i++) kv[i] = 1;
    kg = upload_cache(kv, C * D, true);
    ds4_gpu_tensor *rg = upload_cache(rope, C * R, true);
    qg = upload(sq, sizeof(sq));
    ds4_gpu_tensor *lg = upload(low, sizeof(low));
    ds4_gpu_tensor *ig = ds4_gpu_tensor_alloc(sizeof(selected));
    ds4_gpu_tensor *pl = ds4_gpu_tensor_alloc(4 * H * D * sizeof(float));
    ds4_gpu_tensor *pm = ds4_gpu_tensor_alloc(4 * H * 2 * sizeof(float));
    out = ds4_gpu_tensor_alloc(H * V * sizeof(float));
    float split[H * V];
    for (int mode = 0; mode < 3; mode++) {
        for (int i = 0; i < C; i++) selected[i] = mode == 2 ? -1 :
            (mode == 1 && i % 2 == 0 ? (i % 4 == 0 ? -1 : C) : i);
        check(ds4_gpu_tensor_write(ig, 0, selected, sizeof(selected)), "split ids");
        for (int f16 = 0; f16 < 2; f16++) {
            ds4_gpu_tensor *cache = upload_cache(kv, C * D, f16);
            for (int count = C - 3; count <= C; count++) {
                check(ds4_gpu_glm_attention_indexed_decode_tensor(
                      out, qg, lg, cache, rg, model, MODEL_BYTES, 4096,
                      ig, count, C, f16, H, D, 32, 0, V, 4096,
                      10000, 1, 0, 1, 32, 1), "indexed decode attention");
                check(ds4_gpu_tensor_read(out, 0, split, sizeof(split)), "indexed decode read");
                for (int i = 0; i < H * V; i++)
                    check(isfinite(split[i]) && fabsf(split[i] - (mode == 2 ? 0 : D)) < 0.01f,
                          "indexed decode reference");
            }
            ds4_gpu_tensor_free(cache);
        }
        for (int run = 0; run < 20; run++) {
            check(ds4_gpu_glm_attention_indexed_decode_split_group8_tensor(
                  out, pl, pm, qg, lg, kg, rg, model, MODEL_BYTES, 4096,
                  ig, C, mode == 0, C, true, H, D, 32, R, V, 4096,
                  192, 4, 10000, 1, 0, 1, 32, 1), "split attention");
            check(ds4_gpu_tensor_read(out, 0, split, sizeof(split)), "split read");
            for (int i = 0; i < H * V; i++)
                check(isfinite(split[i]) && fabsf(split[i] - (mode == 2 ? 0 : D)) < 0.01f,
                      "split attention reference");
        }
    }
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(pm); ds4_gpu_tensor_free(pl);
    ds4_gpu_tensor_free(ig); ds4_gpu_tensor_free(lg); ds4_gpu_tensor_free(qg);
    ds4_gpu_tensor_free(rg); ds4_gpu_tensor_free(kg); free(kv);
#endif
    ds4_gpu_cleanup();
    munmap(model, MODEL_BYTES);
    puts("normalization and attention reductions: PASS");
}

static void verify_rows_cases(void) {
#ifdef __APPLE__
    enum { D = 512, H = 8, NOPE = 32, R = 64, V = 4, C = 520, MAXR = 8, MODEL_BYTES = 65536 };
    const uint32_t QD = NOPE + R;
    const uint32_t Q8_0 = 8u;
    unsigned char *model = mmap(NULL, MODEL_BYTES, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANON, -1, 0);
    check(model != MAP_FAILED, "rows model allocation");
    uint32_t seed = 12345u;
#define RNDF() (seed = seed * 1664525u + 1013904223u, ((float)(seed >> 9) / 8388608.0f) - 0.5f)
    for (int i = 0; i < H * V * (D / 32); i++) {
        unsigned char *block = model + 4096 + i * 34;
        _Float16 scale = (_Float16)(0.015625f * (1 + (i % 5)));
        memcpy(block, &scale, sizeof(scale));
        for (int k = 0; k < 32; k++) block[2 + k] = (unsigned char)(int8_t)((int)(RNDF() * 200));
    }
    check(ds4_gpu_set_model_map(model, MODEL_BYTES), "rows model registration");
    float *q = malloc(sizeof(float) * MAXR * H * QD), *low = malloc(sizeof(float) * MAXR * H * D);
    float *kv = malloc(sizeof(float) * C * D), *rope = malloc(sizeof(float) * C * R);
    float *rows_out = malloc(sizeof(float) * MAXR * H * V), *one_out = malloc(sizeof(float) * H * V);
    uint32_t selected[C];
    check(q && low && kv && rope && rows_out && one_out, "rows host allocation");
    for (uint32_t i = 0; i < MAXR * H * QD; i++) q[i] = RNDF();
    for (uint32_t i = 0; i < MAXR * H * D; i++) low[i] = RNDF() * 0.25f;
    for (uint32_t i = 0; i < C * D; i++) kv[i] = RNDF();
    for (uint32_t i = 0; i < C * R; i++) rope[i] = RNDF();
    for (uint32_t i = 0; i < C; i++) selected[i] = i;
    ds4_gpu_tensor *qg = upload(q, sizeof(float) * MAXR * H * QD);
    ds4_gpu_tensor *lg = upload(low, sizeof(float) * MAXR * H * D);
    ds4_gpu_tensor *kg = upload_cache(kv, C * D, true);
    ds4_gpu_tensor *rg = upload_cache(rope, C * R, true);
    ds4_gpu_tensor *ig = upload(selected, sizeof(selected));
    ds4_gpu_tensor *og = ds4_gpu_tensor_alloc(sizeof(float) * MAXR * H * V);
    ds4_gpu_tensor *o1 = ds4_gpu_tensor_alloc(sizeof(float) * H * V);
    const uint32_t firsts[] = {1, 2, 3, 31, 64, 255, 256, 500, 505};
    uint32_t checked = 0;
    for (size_t fi = 0; fi < sizeof(firsts) / sizeof(firsts[0]); fi++) {
        for (uint32_t n = 1; n <= MAXR; n++) {
            const uint32_t first = firsts[fi];
            if (first + n - 1u > 512u) continue;
            for (uint32_t i = 0; i < MAXR * H * V; i++) { uint32_t nan = 0x7fc00001u; memcpy(&rows_out[i], &nan, 4); }
            check(ds4_gpu_tensor_write(og, 0, rows_out, sizeof(float) * MAXR * H * V), "rows poison");
            check(ds4_gpu_glm_attention_indexed_decode_rows_typed_tensor(
                  og, qg, lg, kg, rg, model, MODEL_BYTES, 4096, Q8_0,
                  ig, first, 1, n, C, true, H, D, NOPE, R, V, 4096,
                  10000, 1, 0, 1, 32, 1), "rows attention");
            check(ds4_gpu_tensor_read(og, 0, rows_out, sizeof(float) * MAXR * H * V), "rows read");
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *qv = ds4_gpu_tensor_view(qg, (uint64_t)r * H * QD * sizeof(float), H * QD * sizeof(float));
                ds4_gpu_tensor *lv = ds4_gpu_tensor_view(lg, (uint64_t)r * H * D * sizeof(float), H * D * sizeof(float));
                check(qv && lv, "row views");
                check(ds4_gpu_glm_attention_indexed_decode_typed_tensor(
                      o1, qv, lv, kg, rg, model, MODEL_BYTES, 4096, Q8_0,
                      ig, first + r, C, true, H, D, NOPE, R, V, 4096,
                      10000, 1, 0, 1, 32, 1), "one-row attention");
                check(ds4_gpu_tensor_read(o1, 0, one_out, sizeof(float) * H * V), "one-row read");
                ds4_gpu_tensor_free(lv); ds4_gpu_tensor_free(qv);
                for (uint32_t i = 0; i < H * V; i++) {
                    if (memcmp(&rows_out[r * H * V + i], &one_out[i], 4) != 0 || !isfinite(one_out[i])) {
                        fprintf(stderr, "rows attention: first %u, %u rows, row %u value %u: %.9g against %.9g\n",
                                first, n, r, i, rows_out[r * H * V + i], one_out[i]);
                        exit(1);
                    }
                }
                checked++;
            }
        }
    }
#undef RNDF
    ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(og); ds4_gpu_tensor_free(ig);
    ds4_gpu_tensor_free(rg); ds4_gpu_tensor_free(kg); ds4_gpu_tensor_free(lg); ds4_gpu_tensor_free(qg);
    free(one_out); free(rows_out); free(rope); free(kv); free(low); free(q);
    ds4_gpu_cleanup();
    munmap(model, MODEL_BYTES);
    printf("verify rows in one dispatch, %u rows against the one-row call: PASS\n", checked);
#endif
}

static void verify_split_rows_cases(void) {
#ifdef __APPLE__
    enum { D = 512, H = 8, NOPE = 32, V = 4, C = 2064, MAXR = 8, MAXB = 32, MODEL_BYTES = 65536 };
    const uint32_t Q8_0 = 8u;
    unsigned char *model = mmap(NULL, MODEL_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    check(model != MAP_FAILED, "split rows model allocation");
    uint32_t seed = 777u;
#define RNDF() (seed = seed * 1664525u + 1013904223u, ((float)(seed >> 9) / 8388608.0f) - 0.5f)
    for (int i = 0; i < H * V * (D / 32); i++) {
        unsigned char *block = model + 4096 + i * 34;
        _Float16 scale = (_Float16)(0.015625f * (1 + (i % 5)));
        memcpy(block, &scale, sizeof(scale));
        for (int k = 0; k < 32; k++) block[2 + k] = (unsigned char)(int8_t)((int)(RNDF() * 200));
    }
    check(ds4_gpu_set_model_map(model, MODEL_BYTES), "split rows model registration");
    const uint32_t firsts[] = {513, 600, 1000, 1017, 1025, 1500, 1921, 2040, 2044, 2049};
    uint32_t checked = 0;
    for (int ri = 0; ri < 2; ri++) {
        const uint32_t R = ri ? 0u : 64u, QD = NOPE + R;
        float *q = malloc(sizeof(float) * MAXR * H * QD), *low = malloc(sizeof(float) * MAXR * H * D);
        float *kv = malloc(sizeof(float) * C * D), *rope = malloc(sizeof(float) * C * 64);
        float *rows_out = malloc(sizeof(float) * MAXR * H * V), *one_out = malloc(sizeof(float) * H * V);
        uint32_t *selected = malloc(sizeof(uint32_t) * C);
        check(q && low && kv && rope && rows_out && one_out && selected, "split rows host allocation");
        for (uint32_t i = 0; i < MAXR * H * QD; i++) q[i] = RNDF();
        for (uint32_t i = 0; i < MAXR * H * D; i++) low[i] = RNDF() * 0.25f;
        for (uint32_t i = 0; i < C * D; i++) kv[i] = RNDF();
        for (uint32_t i = 0; i < C * 64; i++) rope[i] = RNDF();
        for (uint32_t i = 0; i < C; i++) selected[i] = i;
        ds4_gpu_tensor *qg = upload(q, sizeof(float) * MAXR * H * QD);
        ds4_gpu_tensor *lg = upload(low, sizeof(float) * MAXR * H * D);
        ds4_gpu_tensor *kg = upload_cache(kv, C * D, true);
        ds4_gpu_tensor *rg = upload_cache(rope, C * 64, true);
        ds4_gpu_tensor *ig = upload(selected, sizeof(uint32_t) * C);
        ds4_gpu_tensor *og = ds4_gpu_tensor_alloc(sizeof(float) * MAXR * H * V);
        ds4_gpu_tensor *o1 = ds4_gpu_tensor_alloc(sizeof(float) * H * V);
        ds4_gpu_tensor *pl = ds4_gpu_tensor_alloc(sizeof(float) * MAXR * MAXB * H * D);
        ds4_gpu_tensor *pm = ds4_gpu_tensor_alloc(sizeof(float) * MAXR * MAXB * H * 2);
        ds4_gpu_tensor *pl1 = ds4_gpu_tensor_alloc(sizeof(float) * MAXB * H * D);
        ds4_gpu_tensor *pm1 = ds4_gpu_tensor_alloc(sizeof(float) * MAXB * H * 2);
        check(qg && lg && kg && rg && ig && og && o1 && pl && pm && pl1 && pm1, "split rows tensors");
        for (size_t fi = 0; fi < sizeof(firsts) / sizeof(firsts[0]); fi++) {
            for (uint32_t n = 1; n <= MAXR; n++) {
                const uint32_t first = firsts[fi], last = first + n - 1u;
                const uint32_t block_rows = first <= 1024u ? 32u : 128u;
                if (last > 2051u || (last <= 1024u ? 32u : 128u) != block_rows ||
                    (first <= 2048u && last >= 2048u)) continue;
                const uint32_t blocks = (last + block_rows - 1u) / block_rows;
                for (uint32_t i = 0; i < MAXR * H * V; i++) { uint32_t nan = 0x7fc00001u; memcpy(&rows_out[i], &nan, 4); }
                check(ds4_gpu_tensor_write(og, 0, rows_out, sizeof(float) * MAXR * H * V), "split rows poison");
                check(ds4_gpu_tensor_fill_f32(pl, NAN, (uint64_t)MAXR * MAXB * H * D) &&
                      ds4_gpu_tensor_fill_f32(pm, NAN, (uint64_t)MAXR * MAXB * H * 2), "split rows partial poison");
                check(ds4_gpu_glm_attention_indexed_decode_split_rows_typed_tensor(
                      og, pl, pm, qg, lg, kg, rg, model, MODEL_BYTES, 4096, Q8_0,
                      ig, first, 1, n, true, C, true, H, D, NOPE, R, V, 4096,
                      block_rows, blocks, 10000, 1, 0, 1, 32, 1), "split rows attention");
                check(ds4_gpu_tensor_read(og, 0, rows_out, sizeof(float) * MAXR * H * V), "split rows read");
                for (uint32_t r = 0; r < n; r++) {
                    const uint32_t count = first + r, cb = (count + block_rows - 1u) / block_rows;
                    ds4_gpu_tensor *qv = ds4_gpu_tensor_view(qg, (uint64_t)r * H * QD * sizeof(float), H * QD * sizeof(float));
                    ds4_gpu_tensor *lv = ds4_gpu_tensor_view(lg, (uint64_t)r * H * D * sizeof(float), H * D * sizeof(float));
                    check(qv && lv, "split row views");
                    check(ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
                          o1, pl1, pm1, qv, lv, kg, rg, model, MODEL_BYTES, 4096, Q8_0,
                          ig, count, true, C, true, H, D, NOPE, R, V, 4096,
                          block_rows, cb, 10000, 1, 0, 1, 32, 1), "one-row split attention");
                    check(ds4_gpu_tensor_read(o1, 0, one_out, sizeof(float) * H * V), "one-row split read");
                    ds4_gpu_tensor_free(lv); ds4_gpu_tensor_free(qv);
                    for (uint32_t i = 0; i < H * V; i++) {
                        if (memcmp(&rows_out[r * H * V + i], &one_out[i], 4) != 0 || !isfinite(one_out[i])) {
                            fprintf(stderr, "split rows attention: rope %u, first %u, %u rows, row %u value %u: %.9g against %.9g\n",
                                    R, first, n, r, i, rows_out[r * H * V + i], one_out[i]);
                            exit(1);
                        }
                    }
                    checked++;
                }
            }
        }
        ds4_gpu_tensor_free(pm1); ds4_gpu_tensor_free(pl1); ds4_gpu_tensor_free(pm); ds4_gpu_tensor_free(pl);
        ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(og); ds4_gpu_tensor_free(ig);
        ds4_gpu_tensor_free(rg); ds4_gpu_tensor_free(kg); ds4_gpu_tensor_free(lg); ds4_gpu_tensor_free(qg);
        free(selected); free(one_out); free(rows_out); free(rope); free(kv); free(low); free(q);
    }
#undef RNDF
    ds4_gpu_cleanup();
    munmap(model, MODEL_BYTES);
    printf("verify rows through the split in one dispatch, %u rows against the one-row split: PASS\n", checked);
#endif
}

typedef struct {
    bool verify;
    uint32_t value_dim, n_selected, block_rows, rows;
} split_heads_case;

static int split_heads_call(const split_heads_case *k, uint32_t rope, ds4_gpu_tensor *og, ds4_gpu_tensor *pl,
                            ds4_gpu_tensor *pm, ds4_gpu_tensor *qg, ds4_gpu_tensor *lg, ds4_gpu_tensor *kg,
                            ds4_gpu_tensor *rg, ds4_gpu_tensor *ig, const void *model, uint64_t model_bytes,
                            uint32_t heads, uint32_t cache) {
    const uint32_t Q8_0 = 8u, last = k->n_selected + (k->verify ? 0u : k->rows - 1u);
    const uint32_t blocks = (last + k->block_rows - 1u) / k->block_rows;
    if (k->verify)
        return ds4_gpu_glm_attention_indexed_rows_split_tensor(
                og, pl, pm, qg, lg, kg, rg, model, model_bytes, 4096, Q8_0, ig, k->n_selected, false,
                cache, true, heads, 512, 32, rope, k->value_dim, 4096, k->block_rows, blocks,
                10000, 1, 0, 1, 32, 1, k->rows, k->n_selected);
    return ds4_gpu_glm_attention_indexed_decode_split_rows_typed_tensor(
            og, pl, pm, qg, lg, kg, rg, model, model_bytes, 4096, Q8_0, ig, k->n_selected, 1, k->rows, true,
            cache, true, heads, 512, 32, rope, k->value_dim, 4096, k->block_rows, blocks,
            10000, 1, 0, 1, 32, 1);
}

static void verify_split_rows_head_range_cases(void) {
#ifdef __APPLE__
    enum { D = 512, H = 32, NOPE = 32, C = 2064, MAXR = 8, MAXB = 32, MAXV = 256 };
    static const split_heads_case cases[] = {
        {true, 256, 2048, 128, 3}, {true, 256, 2048, 128, 8}, {true, 4, 1000, 32, 1}, {true, 4, 1000, 32, 3},
        {false, 4, 600, 32, 3}, {false, 4, 1500, 128, 8}, {false, 256, 2040, 128, 1},
    };
    static const uint32_t ranges[][2] = {{0, 8}, {8, 16}, {24, 8}, {8, 24}, {16, 16}, {0, 32}};
    const uint64_t model_bytes = 4096u + (uint64_t)H * MAXV * (D / 32) * 34u;
    unsigned char *model = mmap(NULL, model_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    check(model != MAP_FAILED, "head range model allocation");
    uint32_t seed = 4242u;
#define RNDF() (seed = seed * 1664525u + 1013904223u, ((float)(seed >> 9) / 8388608.0f) - 0.5f)
    for (uint64_t i = 0; i < (uint64_t)H * MAXV * (D / 32); i++) {
        unsigned char *block = model + 4096 + i * 34;
        _Float16 scale = (_Float16)(0.015625f * (1 + (i % 5)));
        memcpy(block, &scale, sizeof(scale));
        for (int j = 0; j < 32; j++) block[2 + j] = (unsigned char)(int8_t)((int)(RNDF() * 200));
    }
    check(ds4_gpu_set_model_map(model, model_bytes), "head range model registration");
    const uint64_t out_n = (uint64_t)MAXR * H * MAXV;
    float *want = malloc(out_n * sizeof(float)), *got = malloc(out_n * sizeof(float));
    uint32_t *poison = malloc(out_n * sizeof(uint32_t));
    uint32_t *selected = malloc(sizeof(uint32_t) * MAXR * C);
    float *q = malloc(sizeof(float) * MAXR * H * (NOPE + 64)), *low = malloc(sizeof(float) * MAXR * H * D);
    float *kv = malloc(sizeof(float) * C * D), *rope_rows = malloc(sizeof(float) * C * 64);
    check(want && got && poison && selected && q && low && kv && rope_rows, "head range host allocation");
    for (uint64_t i = 0; i < out_n; i++) poison[i] = 0x7fc0beefu;
    for (uint32_t i = 0; i < MAXR * H * (NOPE + 64); i++) q[i] = RNDF();
    for (uint32_t i = 0; i < MAXR * H * D; i++) low[i] = RNDF() * 0.25f;
    for (uint32_t i = 0; i < C * D; i++) kv[i] = RNDF();
    for (uint32_t i = 0; i < C * 64; i++) rope_rows[i] = RNDF();
    ds4_gpu_tensor *kg = upload_cache(kv, C * D, true);
    ds4_gpu_tensor *rg = upload_cache(rope_rows, C * 64, true);
    ds4_gpu_tensor *og = ds4_gpu_tensor_alloc(out_n * sizeof(float));
    ds4_gpu_tensor *pl = ds4_gpu_tensor_alloc(sizeof(float) * MAXR * MAXB * H * D);
    ds4_gpu_tensor *pm = ds4_gpu_tensor_alloc(sizeof(float) * MAXR * MAXB * H * 2);
    check(kg && rg && og && pl && pm, "head range tensors");
    uint32_t checked = 0;
    for (int ri = 0; ri < 2; ri++) {
        const uint32_t R = ri ? 0u : 64u, QD = NOPE + R;
        ds4_gpu_tensor *qg = upload(q, sizeof(float) * MAXR * H * QD);
        ds4_gpu_tensor *lg = upload(low, sizeof(float) * MAXR * H * D);
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
            const split_heads_case *k = &cases[ci];
            const uint32_t sel_n = k->verify ? k->rows * k->n_selected : C;
            for (uint32_t i = 0; i < sel_n; i++) {
                const uint32_t r = k->verify ? i / k->n_selected : 0u, j = k->verify ? i % k->n_selected : i;
                selected[i] = k->verify ? (j * 7u + r * 13u) % C : j;
            }
            ds4_gpu_tensor *ig = upload(selected, sizeof(uint32_t) * sel_n);
            const uint64_t n = (uint64_t)k->rows * H * k->value_dim;
            ds4_gpu_tp_set_attn_head_split(0, 0, 0);
            check(ds4_gpu_tensor_write(og, 0, poison, n * sizeof(float)) &&
                  ds4_gpu_tensor_fill_f32(pl, NAN, (uint64_t)MAXR * MAXB * H * D) &&
                  ds4_gpu_tensor_fill_f32(pm, NAN, (uint64_t)MAXR * MAXB * H * 2) &&
                  split_heads_call(k, R, og, pl, pm, qg, lg, kg, rg, ig, model, model_bytes, H, C) &&
                  ds4_gpu_tensor_read(og, 0, want, n * sizeof(float)), "all heads split attention");
            for (size_t hi = 0; hi < sizeof(ranges) / sizeof(ranges[0]); hi++) {
                const uint32_t base = ranges[hi][0], count = ranges[hi][1];
                ds4_gpu_tp_set_attn_head_split(1, base, count);
                const int ran = ds4_gpu_tensor_write(og, 0, poison, n * sizeof(float)) &&
                    ds4_gpu_tensor_fill_f32(pl, NAN, (uint64_t)MAXR * MAXB * H * D) &&
                    ds4_gpu_tensor_fill_f32(pm, NAN, (uint64_t)MAXR * MAXB * H * 2) &&
                    split_heads_call(k, R, og, pl, pm, qg, lg, kg, rg, ig, model, model_bytes, H, C) &&
                    ds4_gpu_tensor_read(og, 0, got, n * sizeof(float));
                ds4_gpu_tp_set_attn_head_split(0, 0, 0);
                check(ran, "head range split attention");
                for (uint32_t r = 0; r < k->rows; r++) {
                    for (uint32_t h = 0; h < H; h++) {
                        const bool own = h >= base && h < base + count;
                        for (uint32_t v = 0; v < k->value_dim; v++) {
                            const uint64_t at = ((uint64_t)r * H + h) * k->value_dim + v;
                            uint32_t gb, wb;
                            memcpy(&gb, &got[at], 4);
                            memcpy(&wb, &want[at], 4);
                            if (own ? (gb != wb || !isfinite(want[at])) : gb != poison[at]) {
                                fprintf(stderr, "FAIL: split attention heads %u..%u (%s, rope %u, %u selected, "
                                                "%u rows): row %u head %u value %u got 0x%08x, want 0x%08x\n",
                                        base, base + count - 1u, k->verify ? "verify" : "decode", R,
                                        k->n_selected, k->rows, r, h, v, gb, own ? wb : poison[at]);
                                exit(1);
                            }
                        }
                    }
                }
                checked++;
            }
            ds4_gpu_tensor_free(ig);
        }
        ds4_gpu_tensor_free(lg); ds4_gpu_tensor_free(qg);
    }
#undef RNDF
    ds4_gpu_tensor_free(pm); ds4_gpu_tensor_free(pl); ds4_gpu_tensor_free(og);
    ds4_gpu_tensor_free(rg); ds4_gpu_tensor_free(kg);
    free(rope_rows); free(kv); free(low); free(q); free(selected); free(poison); free(got); free(want);
    ds4_gpu_cleanup();
    munmap(model, model_bytes);
    printf("split attention under a tensor head range: %u ranges, each rank's heads the whole call's bits and "
           "no other head written: PASS\n", checked);
#endif
}

static void value_half_cases(void) {
    enum { H = 64, D = 512, V = 256, BLOCKS = D / 32, SENTINELS = 64 };
    const uint32_t Q8_0 = 8u;
    const uint64_t weight_bytes = (uint64_t)H * V * BLOCKS * 34u;
    const uint64_t model_bytes = 4096u + weight_bytes;
    unsigned char *model = mmap(NULL, model_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    check(model != MAP_FAILED, "value model allocation");
    uint32_t seed = 777u;
#define RNDF() (seed = seed * 1664525u + 1013904223u, ((float)(seed >> 9) / 8388608.0f) - 0.5f)
    for (uint64_t i = 0; i < (uint64_t)H * V * BLOCKS; i++) {
        unsigned char *block = model + 4096 + i * 34u;
        _Float16 scale = (_Float16)(0.0078125f * (1 + (i % 7)));
        memcpy(block, &scale, sizeof(scale));
        for (int k = 0; k < 32; k++) block[2 + k] = (unsigned char)(int8_t)((int)(RNDF() * 250));
    }
    check(ds4_gpu_set_model_map(model, model_bytes), "value model registration");
    static const uint32_t token_counts[] = {1, 15, 31, 32, 64, 77, 256, 1056, 2048};
    for (size_t ti = 0; ti < sizeof(token_counts) / sizeof(*token_counts); ti++) {
        const uint32_t T = token_counts[ti];
        const uint64_t lora_n = (uint64_t)T * H * D, heads_n = (uint64_t)T * H * V;
        float *lora = malloc(lora_n * sizeof(float));
        float *want = malloc(heads_n * sizeof(float)), *got = malloc(heads_n * sizeof(float));
        uint16_t *halves = malloc((heads_n + SENTINELS) * sizeof(uint16_t));
        check(lora && want && got && halves, "value host allocation");
        for (uint64_t i = 0; i < lora_n; i++) lora[i] = RNDF() * 4.0f;
        for (uint64_t i = 0; i < heads_n + SENTINELS; i++) halves[i] = 0x7e01u;
        ds4_gpu_tensor *lg = upload(lora, lora_n * sizeof(float));
        ds4_gpu_tensor *og = ds4_gpu_tensor_alloc(heads_n * sizeof(float));
        ds4_gpu_tensor *hg = upload(halves, (heads_n + SENTINELS) * sizeof(uint16_t));
        check(og && ds4_gpu_tensor_fill_f32(og, NAN, heads_n) &&
              ds4_gpu_glm_value_project_typed_batch_heads_tensor(og, NULL, lg, model, model_bytes, 4096, Q8_0,
                                                                  T, H, D, V) &&
              ds4_gpu_tensor_read(og, 0, want, heads_n * sizeof(float)) &&
              ds4_gpu_tensor_fill_f32(og, NAN, heads_n) &&
              ds4_gpu_glm_value_project_typed_batch_heads_tensor(og, hg, lg, model, model_bytes, 4096, Q8_0,
                                                                  T, H, D, V) &&
              ds4_gpu_tensor_read(og, 0, got, heads_n * sizeof(float)) &&
              ds4_gpu_tensor_read(hg, 0, halves, (heads_n + SENTINELS) * sizeof(uint16_t)),
              "value projection with and without half rows");
        double sub32_err2 = 0.0, sub32_ref2 = 0.0;
        for (uint64_t i = 0; i < heads_n + SENTINELS; i++) {
            uint32_t g = 0, w = 0;
            uint16_t hwant = 0x7e01u;
            if (i < heads_n) {
                memcpy(&g, &got[i], 4); memcpy(&w, &want[i], 4);
                const _Float16 h = (_Float16)want[i];
                memcpy(&hwant, &h, 2);
                if (T < 32u) {
                    if (halves[i] == 0x7e01u || !isfinite(want[i]) || !isfinite(got[i])) {
                        printf("FAIL: value sub-32 T=%u at %llu: got=%g want=%g half=0x%04x\n",
                               T, (unsigned long long)i, got[i], want[i], halves[i]);
                        exit(1);
                    }
                    const double d = (double)got[i] - (double)want[i];
                    sub32_err2 += d * d;
                    sub32_ref2 += (double)want[i] * (double)want[i];
                    const _Float16 hg_exp = (_Float16)got[i];
                    uint16_t hg_bits = 0;
                    memcpy(&hg_bits, &hg_exp, 2);
                    if (halves[i] != hg_bits) {
                        printf("FAIL: value sub-32 half T=%u at %llu: got 0x%04x want 0x%04x\n",
                               T, (unsigned long long)i, halves[i], hg_bits);
                        exit(1);
                    }
                    continue;
                }
            }
            if (g != w || halves[i] != hwant || (i < heads_n && isnan(want[i]))) {
                printf("FAIL: value half T=%u at %llu: float got 0x%08x want 0x%08x, half got 0x%04x want 0x%04x\n",
                       T, (unsigned long long)i, g, w, halves[i], hwant);
                exit(1);
            }
        }
        if (T < 32u) {
            const double rel = sqrt(sub32_err2 / (sub32_ref2 + 1e-30));
            if (!(rel < 1e-3)) {
                printf("FAIL: value sub-32 T=%u rel_rms=%g\n", T, rel);
                exit(1);
            }
        }
        if (T == 2048u) {
            setenv("DS4_METAL_DISABLE_GLM_VALUE_PROJECT_NAX", "1", 1);
            check(ds4_gpu_glm_value_project_typed_batch_heads_tensor(og, hg, lg, model, model_bytes, 4096, Q8_0,
                                                                      T, H, D, V) &&
                  ds4_gpu_tensor_read(og, 0, want, heads_n * sizeof(float)), "value project mma ref");
            double err2 = 0.0, ref2 = 0.0;
            for (uint64_t i = 0; i < heads_n; i++) {
                const double d = (double)got[i] - (double)want[i];
                err2 += d * d;
                ref2 += (double)want[i] * (double)want[i];
            }
            const double rel = sqrt(err2 / (ref2 + 1e-30));
            check(rel < 1e-3, "value project NAX vs MMA parity");

            double best_mma = 1e30, best_nax = 1e30;
            for (int w = 0; w < 24; w++) {
                check(ds4_gpu_glm_value_project_typed_batch_heads_tensor(og, hg, lg, model, model_bytes, 4096, Q8_0,
                                                                          T, H, D, V), "value warmup");
            }
            check(ds4_gpu_synchronize(), "value warmup sync");
            for (int rep = 0; rep < 5; rep++) {
                const double t0 = seconds();
                check(ds4_gpu_begin_commands() &&
                      ds4_gpu_glm_value_project_typed_batch_heads_tensor(og, hg, lg, model, model_bytes, 4096, Q8_0,
                                                                          T, H, D, V) &&
                      ds4_gpu_end_commands(), "value mma bench");
                const double ms = (seconds() - t0) * 1e3;
                if (ms < best_mma) best_mma = ms;
            }
            unsetenv("DS4_METAL_DISABLE_GLM_VALUE_PROJECT_NAX");
            for (int rep = 0; rep < 5; rep++) {
                const double t0 = seconds();
                check(ds4_gpu_begin_commands() &&
                      ds4_gpu_glm_value_project_typed_batch_heads_tensor(og, hg, lg, model, model_bytes, 4096, Q8_0,
                                                                          T, H, D, V) &&
                      ds4_gpu_end_commands(), "value nax bench");
                const double ms = (seconds() - t0) * 1e3;
                if (ms < best_nax) best_nax = ms;
            }
            const double tf_nax = (2.0 * (double)T * H * D * V) / (best_nax * 1e9);
            printf("value projection T=2048 H=64 512->256: mma=%.3f ms -> nax=%.3f ms (%.2fx, %.1f TF, rel_rms=%.3e)\n",
                   best_mma, best_nax, best_mma / best_nax, tf_nax, rel);
        }
        ds4_gpu_tensor_free(hg); ds4_gpu_tensor_free(og); ds4_gpu_tensor_free(lg);
        free(lora); free(want); free(got); free(halves);
    }
#undef RNDF
    printf("value projection: half rows are the floats' halves and the floats unchanged at 32-1056 tokens: PASS\n");
    munmap(model, model_bytes);
}

static void selected_range_cases(void) {
    static const uint32_t counts[] = {8192, 32768, 65536};
    static const uint32_t firsts[] = {0, 17, 4096};
    enum { SENTINELS = 16 };
    const uint32_t poison = 0xdeadbeefu;
    uint32_t *out = malloc(((size_t)65536 + SENTINELS) * sizeof(uint32_t));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(((uint64_t)65536 + SENTINELS) * sizeof(uint32_t));
    check(out && selected, "selected range allocation");
    for (size_t ci = 0; ci < sizeof(counts) / sizeof(*counts); ci++) {
        for (size_t fi = 0; fi < sizeof(firsts) / sizeof(*firsts); fi++) {
            const uint32_t n = counts[ci], first = firsts[fi];
            for (uint32_t i = 0; i < n + SENTINELS; i++) out[i] = poison;
            check(ds4_gpu_tensor_write(selected, 0, out, ((uint64_t)n + SENTINELS) * sizeof(uint32_t)) &&
                  ds4_gpu_glm_fill_selected_range_tensor(selected, first, n) &&
                  ds4_gpu_tensor_read(selected, 0, out, ((uint64_t)n + SENTINELS) * sizeof(uint32_t)),
                  "selected range fill");
            for (uint32_t i = 0; i < n + SENTINELS; i++) {
                const uint32_t want = i < n ? first + i : poison;
                if (out[i] != want) {
                    printf("FAIL: selected range first=%u n=%u at %u: got 0x%08x, want 0x%08x\n",
                           first, n, i, out[i], want);
                    exit(1);
                }
            }
        }
    }
    printf("selected range: slots first..first+n-1 at n 8,192, 32,768 and 65,536, first 0, 17 and 4,096: PASS\n");
    ds4_gpu_tensor_free(selected);
    free(out);
}

static void verify_split_reduce_wide_and_quant_cases(void) {
#ifdef __APPLE__
    enum { D = 512, H = 64, NOPE = 192, R = 64, QD = NOPE + R, V = 256, C = 2064, MAXR = 8, MAXB = 64 };
    const uint32_t Q8_0 = 8u, Q4_K = 12u;
    const uint64_t q8_bytes = (uint64_t)H * V * (D / 32u) * 34u;
    const uint64_t q4k_off = (4096u + q8_bytes + 4095u) & ~(uint64_t)4095u;
    const uint64_t q4k_bytes = (uint64_t)H * V * (D / 256u) * 144u;
    const uint64_t model_bytes = q4k_off + q4k_bytes;
    unsigned char *model = mmap(NULL, model_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    check(model != MAP_FAILED, "wide split model allocation");
    uint32_t seed = 91919u;
#define RNDF() (seed = seed * 1664525u + 1013904223u, ((float)(seed >> 9) / 8388608.0f) - 0.5f)
    for (uint64_t i = 0; i < (uint64_t)H * V * (D / 32u); i++) {
        unsigned char *block = model + 4096u + i * 34u;
        _Float16 scale = (_Float16)(0.015625f * (1 + (i % 5)));
        memcpy(block, &scale, sizeof(scale));
        for (int k = 0; k < 32; k++) block[2 + k] = (unsigned char)(int8_t)((int)(RNDF() * 200));
    }
    for (uint64_t i = 0; i < (uint64_t)H * V * (D / 256u); i++) {
        unsigned char *block = model + q4k_off + i * 144u;
        _Float16 d0 = (_Float16)(0.0078125f * (1 + (i % 5)));
        _Float16 d1 = (_Float16)(0.00390625f * (1 + (i % 3)));
        memcpy(block + 0, &d0, sizeof(d0));
        memcpy(block + 2, &d1, sizeof(d1));
        for (int k = 4; k < 144; k++) block[k] = (unsigned char)(seed = seed * 1664525u + 1013904223u, seed >> 24);
    }
    ds4_gpu_cleanup();
    check(ds4_gpu_init(), "wide split GPU init");
    check(ds4_gpu_set_model_map(model, model_bytes), "wide split model registration");

    float *q = malloc(sizeof(float) * MAXR * H * QD);
    float *low = malloc(sizeof(float) * MAXR * H * D);
    float *kv = malloc(sizeof(float) * C * D);
    float *rope = malloc(sizeof(float) * C * R);
    uint32_t *selected = malloc(sizeof(uint32_t) * MAXR * 2048u);
    float *rows_out = malloc(sizeof(float) * MAXR * H * V);
    float *one_out = malloc(sizeof(float) * H * V);
    check(q && low && kv && rope && selected && rows_out && one_out, "wide split host allocation");
    for (uint32_t i = 0; i < MAXR * H * QD; i++) q[i] = RNDF();
    for (uint32_t i = 0; i < MAXR * H * D; i++) low[i] = RNDF() * 0.25f;
    for (uint32_t i = 0; i < C * D; i++) kv[i] = RNDF();
    for (uint32_t i = 0; i < C * R; i++) rope[i] = RNDF();
    for (uint32_t r = 0; r < MAXR; r++) {
        for (uint32_t j = 0; j < 2048u; j++) {
            selected[(size_t)r * 2048u + j] = (j * 5u + r * 11u) % C;
        }
    }
    ds4_gpu_tensor *qg = upload(q, sizeof(float) * MAXR * H * QD);
    ds4_gpu_tensor *lg = upload(low, sizeof(float) * MAXR * H * D);
    ds4_gpu_tensor *kg = upload_cache(kv, C * D, true);
    ds4_gpu_tensor *rg = upload_cache(rope, C * R, true);
    ds4_gpu_tensor *ig = upload(selected, sizeof(uint32_t) * MAXR * 2048u);
    ds4_gpu_tensor *og = ds4_gpu_tensor_alloc(sizeof(float) * MAXR * H * V);
    ds4_gpu_tensor *o1 = ds4_gpu_tensor_alloc(sizeof(float) * H * V);
    ds4_gpu_tensor *pl = ds4_gpu_tensor_alloc(sizeof(float) * MAXR * MAXB * H * D);
    ds4_gpu_tensor *pm = ds4_gpu_tensor_alloc(sizeof(float) * MAXR * MAXB * H * 2u);
    ds4_gpu_tensor *pl1 = ds4_gpu_tensor_alloc(sizeof(float) * MAXB * H * D);
    ds4_gpu_tensor *pm1 = ds4_gpu_tensor_alloc(sizeof(float) * MAXB * H * 2u);
    check(qg && lg && kg && rg && ig && og && o1 && pl && pm && pl1 && pm1, "wide split tensors");

    static const uint32_t wide_blocks[] = {33u, 48u, 64u};
    for (size_t bi = 0; bi < sizeof(wide_blocks) / sizeof(wide_blocks[0]); bi++) {
        const uint32_t blocks = wide_blocks[bi];
        const uint32_t n_sel = blocks * 32u;
        for (uint32_t n = 4u; n <= 8u; n += 4u) {
            check(ds4_gpu_tensor_fill_f32(og, NAN, (uint64_t)n * 8u * V) &&
                  ds4_gpu_glm_attention_indexed_rows_split_tensor(
                      og, pl, pm, qg, lg, kg, rg, model, model_bytes, 4096u, Q8_0,
                      ig, n_sel, true, C, true, 8u, D, NOPE, R, V, 4096u,
                      32u, blocks, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, n, n_sel) &&
                  ds4_gpu_tensor_read(og, 0, rows_out, sizeof(float) * n * 8u * V), "wide blocks multi");
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *qv = ds4_gpu_tensor_view(qg, (uint64_t)r * 8u * QD * sizeof(float), 8u * QD * sizeof(float));
                ds4_gpu_tensor *lv = ds4_gpu_tensor_view(lg, (uint64_t)r * 8u * D * sizeof(float), 8u * D * sizeof(float));
                ds4_gpu_tensor *iv = ds4_gpu_tensor_view(ig, (uint64_t)r * n_sel * sizeof(uint32_t), n_sel * sizeof(uint32_t));
                check(qv && lv && iv, "wide blocks row views");
                check(ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
                          o1, pl1, pm1, qv, lv, kg, rg, model, model_bytes, 4096u, Q8_0,
                          iv, n_sel, true, C, true, 8u, D, NOPE, R, V, 4096u,
                          32u, blocks, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) &&
                      ds4_gpu_tensor_read(o1, 0, one_out, sizeof(float) * 8u * V), "wide blocks one");
                ds4_gpu_tensor_free(iv); ds4_gpu_tensor_free(lv); ds4_gpu_tensor_free(qv);
                for (uint32_t i = 0; i < 8u * V; i++) {
                    check(memcmp(&rows_out[r * 8u * V + i], &one_out[i], 4) == 0 && isfinite(one_out[i]),
                          "wide blocks bit-exact");
                }
            }
        }
    }

    static const uint32_t qtypes[2] = {Q8_0, Q4_K};
    const uint64_t qoffs[2] = {4096u, q4k_off};
    for (int qi = 0; qi < 2; qi++) {
        for (uint32_t n = 1u; n <= 8u; n = (n == 1u ? 4u : n + 4u)) {
            check(ds4_gpu_tensor_fill_f32(og, NAN, (uint64_t)n * H * V), "glm53 shape poison");
            check(ds4_gpu_glm_attention_indexed_rows_split_tensor(
                      og, pl, pm, qg, lg, kg, rg, model, model_bytes, qoffs[qi], qtypes[qi],
                      ig, 2048u, true, C, true, H, D, NOPE, R, V, 4096u,
                      128u, 16u, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, n, 2048u) &&
                  ds4_gpu_tensor_read(og, 0, rows_out, sizeof(float) * n * H * V), "glm53 shape run");
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *qv = ds4_gpu_tensor_view(qg, (uint64_t)r * H * QD * sizeof(float), H * QD * sizeof(float));
                ds4_gpu_tensor *lv = ds4_gpu_tensor_view(lg, (uint64_t)r * H * D * sizeof(float), H * D * sizeof(float));
                ds4_gpu_tensor *iv = ds4_gpu_tensor_view(ig, (uint64_t)r * 2048u * sizeof(uint32_t), 2048u * sizeof(uint32_t));
                check(qv && lv && iv, "glm53 shape views");
                check(ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
                          o1, pl1, pm1, qv, lv, kg, rg, model, model_bytes, qoffs[qi], qtypes[qi],
                          iv, 2048u, true, C, true, H, D, NOPE, R, V, 4096u,
                          128u, 16u, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) &&
                      ds4_gpu_tensor_read(o1, 0, one_out, sizeof(float) * H * V), "glm53 shape one");
                ds4_gpu_tensor_free(iv); ds4_gpu_tensor_free(lv); ds4_gpu_tensor_free(qv);
                for (uint32_t i = 0; i < H * V; i++) {
                    check(memcmp(&rows_out[(size_t)r * H * V + i], &one_out[i], 4) == 0 && isfinite(one_out[i]),
                          "glm53 shape bit-exact");
                }
            }
            if (qi == 0) {
                const int iters = 20;
                check(ds4_gpu_synchronize(), "glm53 shape pre-sync");
                const double t0 = seconds();
                check(ds4_gpu_begin_commands(), "glm53 shape begin");
                for (int it = 0; it < iters; it++) {
                    check(ds4_gpu_glm_attention_indexed_rows_split_tensor(
                              og, pl, pm, qg, lg, kg, rg, model, model_bytes, qoffs[qi], qtypes[qi],
                              ig, 2048u, true, C, true, H, D, NOPE, R, V, 4096u,
                              128u, 16u, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, n, 2048u), "glm53 shape bench");
                }
                check(ds4_gpu_end_commands(), "glm53 shape end");
                const double ms = (seconds() - t0) * 1000.0 / iters;
                printf("glm53 split reduce16 Q8_0 H=64 V=256 S=2048 n_tokens=%u: PASS, %.3f ms\n", n, ms);
            }
        }
    }
#undef RNDF
    ds4_gpu_tensor_free(pm1); ds4_gpu_tensor_free(pl1); ds4_gpu_tensor_free(pm); ds4_gpu_tensor_free(pl);
    ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(og); ds4_gpu_tensor_free(ig);
    ds4_gpu_tensor_free(rg); ds4_gpu_tensor_free(kg); ds4_gpu_tensor_free(lg); ds4_gpu_tensor_free(qg);
    free(one_out); free(rows_out); free(selected); free(rope); free(kv); free(low); free(q);
    ds4_gpu_cleanup();
    munmap(model, model_bytes);
    puts("split reduce wide blocks (33..64) and Q8_0/Q4_K multi-token exactness: PASS");
#endif
}

int main(int argc, char **argv) {
    (void)argv;
    check(argc == 1, "arguments");
    check(ds4_gpu_init(), "GPU initialization");
    attention_case(67, 17, 512, 0, 32, true, true, false);
    attention_case(67, 17, 512, 0, 32, true, true, true);
    attention_case(64, 17, 512, 0, 2052, true, true, true);
    attention_case(257, 17, 512, 127, 384, false, true, true);
    for (int f16 = 0; f16 < 2; f16++) {
        attention_case(32, 8, 512, 0, 32, false, false, f16);
        attention_case(31, 17, 512, 97, 128, false, false, f16);
    }
    reduction_cases();
    pooled_decode_cases();
    verify_rows_cases();
    verify_split_rows_cases();
    verify_split_rows_head_range_cases();
    value_half_cases();
    selected_range_cases();
    verify_split_reduce_wide_and_quant_cases();
    return 0;
}
