#include "ds4_gpu.h"
#include "ds4_gpu_tp.h"
#include "ds4_engram.h"

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 0; \
} } while (0)

static uint32_t seed = 7919;
static float random_value(void) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return ((int)(seed % 65537) - 32768) / 8192.0f;
}

static float random_input(void) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return (float)((double)seed / 4294967296.0 - 0.5) * 0.375f;
}

static float bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, 4);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= 0xffff0000u;
    memcpy(&value, &bits, 4);
    return value;
}

static float nearest(float value, int fp4) {
    const float fp4_values[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    float best_value = 0, best_error = INFINITY;
    int best = 0;
    for (int i = 0; i < (fp4 ? 8 : 127); i++) {
        const float v = fp4 ? fp4_values[i] : i < 8 ? ldexpf(i, -9) :
                        ldexpf(1.0f + (i & 7) / 8.0f, (i >> 3) - 7);
        const float error = fabsf(fabsf(value) - v);
        if (error < best_error || (error == best_error && !(i & 1) && (best & 1))) {
            best = i; best_value = v; best_error = error;
        }
    }
    return copysignf(best_value, value);
}

static ds4_gpu_tensor *upload(const void *data, size_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc_managed(bytes);
    if (t && data && !ds4_gpu_tensor_write(t, 0, data, bytes)) {
        ds4_gpu_tensor_free(t);
        return NULL;
    }
    return t;
}

static int check_router(void) {
    enum { ROWS = 129, MAX_EXPERTS = 384, USED = 6 };
    const size_t bias_bytes = (size_t)getpagesize();
    float *bias = NULL;
    CHECK(bias_bytes >= MAX_EXPERTS * sizeof(float));
    CHECK(posix_memalign((void **)&bias, bias_bytes, bias_bytes) == 0);
    memset(bias, 0, bias_bytes);
    float *logits = malloc(ROWS * MAX_EXPERTS * sizeof(float));
    int32_t tokens[ROWS] = {0};
    CHECK(bias && logits);
    for (unsigned e = 0; e < MAX_EXPERTS; e++) bias[e] = (e % 7) * 0.125f;
    CHECK(ds4_gpu_set_model_map(bias, bias_bytes));
    ds4_gpu_tensor *x = upload(NULL, ROWS * MAX_EXPERTS * sizeof(float));
    ds4_gpu_tensor *p = upload(NULL, ROWS * MAX_EXPERTS * sizeof(float));
    ds4_gpu_tensor *ids = upload(NULL, ROWS * USED * sizeof(int32_t));
    ds4_gpu_tensor *weights = upload(NULL, ROWS * USED * sizeof(float));
    ds4_gpu_tensor *tok = upload(tokens, sizeof(tokens));
    CHECK(x && p && ids && weights && tok);
    const unsigned counts[] = {1, 3, 17, ROWS};
    for (unsigned n = 256; n <= MAX_EXPERTS; n += 128) {
        for (unsigned mode = 0; mode < 3; mode++) {
            for (unsigned i = 0; i < ROWS * n; i++) logits[i] = mode == 1 ? 0 :
                mode == 2 ? (i % 2 ? -80 : 40) : random_value() * 8;
            CHECK(ds4_gpu_tensor_write(x, 0, logits, ROWS * n * sizeof(float)));
            for (unsigned ci = 0; ci < sizeof(counts) / sizeof(*counts); ci++) {
                const unsigned rows = counts[ci];
                CHECK(ds4_gpu_router_select_batch_tensor(ids, weights, p, bias,
                    bias_bytes, 0, 0, 0, 0, 0, true, false,
                    x, tok, n, USED, 1.5f, rows));
                CHECK(ds4_gpu_synchronize());
                const int32_t *selected = ds4_gpu_tensor_contents(ids);
                const float *actual = ds4_gpu_tensor_contents(weights);
                const float *probs = ds4_gpu_tensor_contents(p);
                CHECK(selected && actual && probs);
                for (unsigned t = 0; t < rows; t++) {
                    double ref[MAX_EXPERTS];
                    int best[USED];
                    for (unsigned k = 0; k < USED; k++) best[k] = -1;
                    for (unsigned e = 0; e < n; e++) {
                        const double v = logits[t * n + e];
                        ref[e] = sqrt(v > 20 ? v : v < -20 ? exp(v) : log1p(exp(v)));
                        if (!(fabs(probs[t * n + e] - ref[e]) <= 3e-6 * (1 + ref[e])))
                            fprintf(stderr, "router n=%u mode=%u rows=%u row=%u expert=%u logit=%.9g actual=%.9g ref=%.9g\n",
                                    n, mode, rows, t, e, v, probs[t * n + e], ref[e]);
                        CHECK(fabs(probs[t * n + e] - ref[e]) <= 3e-6 * (1 + ref[e]));
                        const double score = ref[e] + bias[e];
                        for (unsigned k = 0; k < USED; k++) {
                            if (best[k] < 0 || score > ref[best[k]] + bias[best[k]]) {
                                for (unsigned j = USED - 1; j > k; j--) best[j] = best[j - 1];
                                best[k] = (int)e;
                                break;
                            }
                        }
                    }
                    double sum = 0;
                    for (unsigned k = 0; k < USED; k++) {
                        const int id = selected[t * USED + k];
                        CHECK(id >= 0 && id < (int)n);
                        for (unsigned j = 0; j < k; j++) CHECK(id != selected[t * USED + j]);
#ifdef __APPLE__
                        CHECK(fabs((ref[id] + bias[id]) - (ref[best[k]] + bias[best[k]])) < 3e-6);
#else
                        CHECK(id == best[k]);
#endif
                        sum += ref[id];
                    }
                    for (unsigned k = 0; k < USED; k++) {
                        CHECK(fabs(actual[t * USED + k] - 1.5 * ref[selected[t * USED + k]] /
                              fmax(sum, 0x1p-14)) < 3e-6);
                    }
                }
                int32_t first_ids[USED]; float first_weights[USED];
                memcpy(first_ids, selected, sizeof(first_ids));
                memcpy(first_weights, actual, sizeof(first_weights));
                CHECK(ds4_gpu_router_select_tensor(ids, weights, p, bias,
                    bias_bytes, 0, 0, 0, 0, n, USED, 1.5f,
                    0, 0, true, false, x));
                CHECK(ds4_gpu_synchronize());
                const int32_t *scalar_ids = ds4_gpu_tensor_contents(ids);
                const float *scalar_weights = ds4_gpu_tensor_contents(weights);
#ifdef __APPLE__
                for (unsigned k = 0; k < USED; k++) {
                    CHECK(scalar_ids[k] >= 0 && scalar_ids[k] < (int32_t)n);
                    CHECK(probs[first_ids[k]] + bias[first_ids[k]] ==
                          probs[scalar_ids[k]] + bias[scalar_ids[k]]);
                    CHECK(fabsf(first_weights[k] - scalar_weights[k]) < 3e-6f);
                }
#else
                CHECK(!memcmp(first_ids, scalar_ids, sizeof(first_ids)));
                CHECK(!memcmp(first_weights, scalar_weights, sizeof(first_weights)));
#endif
            }
        }
    }
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(p); ds4_gpu_tensor_free(ids);
    ds4_gpu_tensor_free(weights); ds4_gpu_tensor_free(tok);
    ds4_gpu_cleanup();
    free(bias); free(logits);
    CHECK(ds4_gpu_init());
    fprintf(stderr, "256/384-expert routing, ties/extremes and scalar/batch oracle: PASS\n");
    return 1;
}

static int check_quantization(void) {
    enum { WIDTH = 512, ROWS = 33, N = WIDTH * ROWS };
    float *source = malloc(N * sizeof(float)), *actual = malloc(N * sizeof(float));
    CHECK(source && actual);
    ds4_gpu_tensor *t = upload(NULL, N * sizeof(float));
    CHECK(t);
    for (int mode = 0; mode < 4; mode++) {
        const int block = mode == DS4_GPU_ACT_FP4_E4M3 ? 16 : 32;
        for (int i = 0; i < N; i++) source[i] = random_value() * (1u << ((i / block) % 4));
        for (int i = 0; i < WIDTH; i++) source[i] = copysignf(0.0f, i & 1 ? -1.0f : 1.0f);
        CHECK(ds4_gpu_tensor_write(t, 0, source, N * sizeof(float)));
        CHECK(ds4_gpu_core_quantize(t, WIDTH, ROWS, (ds4_gpu_activation_format)mode));
        CHECK(ds4_gpu_tensor_read(t, 0, actual, N * sizeof(float)));
        for (int start = 0; start < N; start += block) {
            float amax = 0, scale = 1;
            for (int i = 0; i < block; i++) amax = fmaxf(amax, fabsf(bf16(source[start + i])));
            if (mode == DS4_GPU_ACT_FP8_E8M0)
                scale = exp2f(ceilf(log2f(fmaxf(amax, 1.0e-4f) * (1.0f / 448.0f))));
            if (mode == DS4_GPU_ACT_FP4_E8M0)
                scale = exp2f(ceilf(log2f(fmaxf(amax, 0x1.8p-124f) * (1.0f / 6.0f))));
            if (mode == DS4_GPU_ACT_FP4_E4M3) scale = nearest(fmaxf(amax, 6.0f / 512.0f) / 6.0f, 0);
            for (int i = 0; i < block; i++) {
                float expected = bf16(source[start + i]);
                if (mode) expected = bf16(nearest(expected / scale, mode != 1) * scale);
                if (memcmp(&expected, actual + start + i, 4)) {
                    fprintf(stderr, "quantization mode=%d index=%d: %.9g != %.9g\n",
                            mode, start + i, actual[start + i], expected);
                    return 0;
                }
            }
        }
    }
    CHECK(ds4_gpu_core_quantize(t, 24, 1, DS4_GPU_ACT_BF16));
    CHECK(!ds4_gpu_core_quantize(t, 24, 1, DS4_GPU_ACT_FP8_E8M0));
    CHECK(!ds4_gpu_core_quantize(t, UINT32_MAX, UINT32_MAX, DS4_GPU_ACT_BF16));
    CHECK(!ds4_gpu_core_quantize(t, 32, 1, (ds4_gpu_activation_format)4));
    ds4_gpu_tensor_free(t);
    free(source); free(actual);
    fprintf(stderr, "V4.1 BF16/FP8/FP4 round trips: exact\n");
    return 1;
}

static double monotonic_seconds(void);

static uint32_t bf16_bits(uint32_t bits) {
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return bits & 0xffff0000u;
}

static uint32_t bf16_input(size_t i) {
    const uint32_t low[] = {0, 0x7fffu, 0x8000u, 0x8001u, 0xffffu};
    if (i < 65536u * 5u) return ((uint32_t)(i / 5u) << 16u) | low[i % 5u];
    return (uint32_t)i * 2654435761u;
}

static int check_bf16_linear(void) {
    const struct { uint32_t width, rows, offset; } shapes[] = {
        {1, 1, 0}, {3, 1, 0}, {5, 1, 0}, {24, 1, 0}, {31, 3, 0},
        {32, 7, 1}, {129, 3, 4}, {1023, 1, 0}, {1024, 1, 0}, {1025, 1, 0},
        {65536u * 5u, 1, 0}, {5120, 1, 0}, {20480, 512, 0},
        {32768, 4096, 0}, {32768, 8192, 0}
    };
    const unsigned modes[] = {0, 1, 1, 0};
    for (size_t s = 0; s < sizeof(shapes) / sizeof(*shapes); s++) {
        const size_t count = (size_t)shapes[s].width * shapes[s].rows;
        const size_t offset = shapes[s].offset;
        ds4_gpu_tensor *storage = upload(NULL, (count + 8) * sizeof(uint32_t));
        CHECK(storage);
        ds4_gpu_tensor *view = ds4_gpu_tensor_view(storage,
            offset * sizeof(uint32_t), count * sizeof(uint32_t));
        CHECK(view);
        uint32_t *bits = ds4_gpu_tensor_contents(storage);
        CHECK(bits);
        for (unsigned pass = 0; pass < 4; pass++) {
            const unsigned mode = modes[pass];
            if (mode) unsetenv("DS4_METAL_DISABLE_V41_LINEAR_BF16");
            else setenv("DS4_METAL_DISABLE_V41_LINEAR_BF16", "1", 1);
            for (size_t i = 0; i < count + 8; i++) bits[i] = 0x12345678;
            for (size_t i = 0; i < count; i++) bits[offset + i] = bf16_input(i);
            double elapsed = 0;
            for (unsigned repeat = 0; repeat < 5; repeat++) {
                const double begin = monotonic_seconds();
                CHECK(ds4_gpu_core_quantize(view, shapes[s].width, shapes[s].rows, DS4_GPU_ACT_BF16));
                CHECK(ds4_gpu_synchronize());
                if (repeat) elapsed += (monotonic_seconds() - begin) * 250;
            }
            for (size_t i = 0; i < count; i++) CHECK(bits[offset + i] == bf16_bits(bf16_input(i)));
            for (size_t i = 0; i < offset; i++) CHECK(bits[i] == 0x12345678);
            for (size_t i = offset + count; i < count + 8; i++) CHECK(bits[i] == 0x12345678);
            fprintf(stderr, "BF16 width=%u rows=%u offset=%zu mode=%u pass=%u %.3f ms: exact\n",
                shapes[s].width, shapes[s].rows, offset, mode, pass, elapsed);
        }
        ds4_gpu_tensor_free(view);
        ds4_gpu_tensor_free(storage);
    }
    unsetenv("DS4_METAL_DISABLE_V41_LINEAR_BF16");
    return 1;
}

#ifdef __APPLE__
static int check_hc_scaled(void) {
    enum { WIDTH = 20480, OUT = 24, ROWS = 8192 };
    const size_t weight_bytes = WIDTH * OUT * sizeof(_Float16);
    const size_t page = (size_t)getpagesize();
    const size_t mapped_bytes = (weight_bytes + page - 1) / page * page;
    void *model = NULL;
    CHECK(!posix_memalign(&model, page, mapped_bytes));
    _Float16 *weights = model;
    for (size_t i = 0; i < WIDTH * OUT; i++) weights[i] = (_Float16)(random_value() / 64);
    CHECK(ds4_gpu_set_model_map(model, mapped_bytes));
    ds4_gpu_tensor *x = upload(NULL, (size_t)WIDTH * ROWS * 4);
    ds4_gpu_tensor *norm = upload(NULL, (size_t)WIDTH * ROWS * 4);
    ds4_gpu_tensor *scales = upload(NULL, (ROWS + 1) * 4);
    ds4_gpu_tensor *out = upload(NULL, (OUT * ROWS + 1) * 4);
    ds4_gpu_tensor *ref = upload(NULL, (OUT * ROWS + 1) * 4);
    CHECK(x && norm && scales && out && ref);
    float *input = ds4_gpu_tensor_contents(x), *y = ds4_gpu_tensor_contents(out);
    float *expected = ds4_gpu_tensor_contents(ref), *s = ds4_gpu_tensor_contents(scales);
    for (size_t i = 0; i < (size_t)WIDTH * ROWS; i++)
        input[i] = bf16(random_value() * ((i / WIDTH) % 7 ? 1 : 0x1p-16f));
    const unsigned rows[] = {9, 31, 32, 33, 127, 512, 2048, 4096, 8192};
    for (size_t shape = 0; shape < sizeof(rows) / sizeof(*rows); shape++) {
        const uint32_t n = rows[shape];
        double elapsed[2] = {0};
        for (unsigned repeat = 0; repeat < 7; repeat++) {
            y[n * OUT] = expected[n * OUT] = s[n] = 12345;
            for (unsigned j = 0; j < 2; j++) {
                const unsigned mode = j ^ (repeat & 1);
                const double begin = monotonic_seconds();
                CHECK(ds4_gpu_begin_commands());
                if (mode) {
                    CHECK(ds4_gpu_hc_rms_scale_project_f16_tensor(out, n >= 512u ? scales : norm,
                        model, mapped_bytes, 0, WIDTH, OUT, x, n, 1e-6f));
                } else {
                    CHECK(ds4_gpu_rms_norm_plain_rows_tensor(norm, x, WIDTH, n, 1e-6f));
                    CHECK(ds4_gpu_matmul_f16_tensor(ref, model, mapped_bytes, 0,
                        WIDTH, OUT, norm, n));
                }
                CHECK(ds4_gpu_end_commands());
                if (repeat) elapsed[mode] += (monotonic_seconds() - begin) * (1000.0 / 6);
            }
            CHECK(!memcmp(y, expected, n * OUT * 4));
            CHECK(y[n * OUT] == 12345 && expected[n * OUT] == 12345 && s[n] == 12345);
        }
        fprintf(stderr, "HC scaled rows=%u: exact %.3f -> %.3f ms\n", n, elapsed[0], elapsed[1]);
    }
    ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(scales);
    ds4_gpu_tensor_free(norm); ds4_gpu_tensor_free(x);
    ds4_gpu_cleanup(); free(model);
    return 1;
}

#endif

static int check_engram(void) {
    enum { D = 5120, ROWS = 5, N = ROWS * 4 * D };
    float *x = malloc(N * sizeof(float)), *actual = malloc(N * sizeof(float));
    float *kv = malloc(ROWS * 5 * D * sizeof(float));
    float *qw = malloc(4 * D * sizeof(float)), *kw = malloc(4 * D * sizeof(float));
    uint8_t mask[] = {1, 1, 0, 1, 0};
    CHECK(x && actual && kv && qw && kw);
    for (int i = 0; i < N; i++) x[i] = bf16(random_value());
    for (int i = 0; i < ROWS * 5 * D; i++) kv[i] = bf16(random_value());
    for (int i = 0; i < 4 * D; i++) { qw[i] = random_value(); kw[i] = random_value(); }
    memset(x, 0, D * sizeof(float));
    memset(kv + D, 0, D * sizeof(float));
    ds4_gpu_tensor *xt = upload(x, N * sizeof(float));
    ds4_gpu_tensor *kt = upload(kv, ROWS * 5 * D * sizeof(float));
    ds4_gpu_tensor *qwt = upload(qw, 4 * D * sizeof(float));
    ds4_gpu_tensor *kwt = upload(kw, 4 * D * sizeof(float));
    ds4_gpu_tensor *mt = upload(mask, sizeof(mask));
    CHECK(xt && kt && qwt && kwt && mt);
    size_t rounded_differently = 0;
    double error2 = 0, norm2 = 0;
    for (int masked = 0; masked < 2; masked++) {
        CHECK(ds4_gpu_tensor_write(xt, 0, x, N * sizeof(float)));
        CHECK(ds4_gpu_dsv41_engram_add(xt, kt, qwt, kwt, masked ? mt : NULL, NULL, 0, ROWS, D, ROWS, 1e-20f));
        CHECK(ds4_gpu_tensor_read(xt, 0, actual, N * sizeof(float)));
        for (int row = 0; row < ROWS; row++) for (int h = 0; h < 4; h++) {
            double dot = 0, h2 = 0, k2 = 0;
            for (int i = 0; i < D; i++) {
                const double a = x[(row * 4 + h) * D + i], b = kv[(row * 5 + h) * D + i];
                h2 += a * a; k2 += b * b;
                dot += a * (float)(qw[h * D + i] * kw[h * D + i]) * b;
            }
            dot /= sqrt(h2 / D + 1e-20) * sqrt(k2 / D + 1e-20) * sqrt(D);
            double gate = 1 / (1 + exp(-copysign(sqrt(fmax(fabs(dot), 1e-6)), dot)));
            if (masked && !mask[row]) gate = 0;
            for (int i = 0; i < D; i++) {
                const int off = (row * 4 + h) * D + i;
                const float expected = bf16(x[off] + (float)gate * kv[(row * 5 + 4) * D + i]);
                const double error = actual[off] - expected;
                CHECK(isfinite(actual[off]));
                CHECK(fabs(error) <= fmax(1e-6, fabs(expected) / 128));
                if (masked && !mask[row]) CHECK(actual[off] == x[off]);
                rounded_differently += actual[off] != expected;
                error2 += error * error; norm2 += (double)expected * expected;
            }
        }
    }
    CHECK(rounded_differently < N / 1000);
    CHECK(sqrt(error2 / norm2) < 1e-4);
    fprintf(stderr, "V4.1 Engram gate: %zu BF16 boundary differences, relative RMS %.8g\n",
            rounded_differently, sqrt(error2 / norm2));
    CHECK(!ds4_gpu_dsv41_engram_add(xt, kt, qwt, kwt, mt, NULL, 0, ROWS + 1, D, ROWS + 1, 1e-20f));
    float *spread_out = malloc(N * sizeof(float));
    CHECK(spread_out);
    size_t compared = 0;
    for (int round = 0; round < 300; round++) {
        const float sh = round % 3 == 0 ? 1.0f : round % 3 == 1 ? 40.0f : 1.0e-3f;
        for (int i = 0; i < N; i++) x[i] = bf16(random_value() * sh);
        for (int i = 0; i < ROWS * 5 * D; i++) kv[i] = random_value() * (round & 1 ? 3.0f : 0.2f);
        for (int i = 0; i < 4 * D; i++) { qw[i] = random_value(); kw[i] = random_value() * 2.0f; }
        CHECK(ds4_gpu_tensor_write(kt, 0, kv, ROWS * 5 * D * sizeof(float)));
        CHECK(ds4_gpu_tensor_write(qwt, 0, qw, 4 * D * sizeof(float)));
        CHECK(ds4_gpu_tensor_write(kwt, 0, kw, 4 * D * sizeof(float)));
        const ds4_gpu_tensor *m = round & 2 ? mt : NULL;
        setenv("DS4_METAL_DISABLE_V41_ENGRAM_SPREAD", "1", 1);
        CHECK(ds4_gpu_tensor_write(xt, 0, x, N * sizeof(float)));
        CHECK(ds4_gpu_dsv41_engram_add(xt, kt, qwt, kwt, m, NULL, 0, ROWS, D, ROWS, 1e-20f));
        CHECK(ds4_gpu_tensor_read(xt, 0, actual, N * sizeof(float)));
        unsetenv("DS4_METAL_DISABLE_V41_ENGRAM_SPREAD");
        CHECK(ds4_gpu_tensor_write(xt, 0, x, N * sizeof(float)));
        CHECK(ds4_gpu_dsv41_engram_add(xt, kt, qwt, kwt, m, NULL, 0, ROWS, D, ROWS, 1e-20f));
        CHECK(ds4_gpu_tensor_read(xt, 0, spread_out, N * sizeof(float)));
        for (int i = 0; i < N; i++) {
            if (memcmp(actual + i, spread_out + i, 4)) {
                fprintf(stderr, "Engram gate spread: round %d output %d: %.9g against one simdgroup's %.9g\n",
                        round, i, spread_out[i], actual[i]);
                return 0;
            }
        }
        compared += N;
    }
    free(spread_out);
    double t_e[2][9];
    for (int rep = -3; rep < 9; rep++) {
        for (int path = 0; path < 2; path++) {
            if (path) unsetenv("DS4_METAL_DISABLE_V41_ENGRAM_SPREAD");
            else setenv("DS4_METAL_DISABLE_V41_ENGRAM_SPREAD", "1", 1);
            const double begin = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int call = 0; call < 40; call++) CHECK(ds4_gpu_dsv41_engram_add(xt, kt, qwt, kwt, NULL, NULL, 0, 1, D, 1, 1e-20f));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            if (rep >= 0) t_e[path][rep] = (monotonic_seconds() - begin) * 1e6 / 40;
        }
    }
    unsetenv("DS4_METAL_DISABLE_V41_ENGRAM_SPREAD");
    for (int path = 0; path < 2; path++)
        for (int i = 1; i < 9; i++)
            for (int j = i; j > 0 && t_e[path][j] < t_e[path][j - 1]; j--) {
                const double t = t_e[path][j]; t_e[path][j] = t_e[path][j - 1]; t_e[path][j - 1] = t;
            }
    fprintf(stderr, "V4.1 Engram gate on eight simdgroups a stream: %zu outputs bit for bit with one; decode's one row "
                    "%.1f -> %.1f us a call PASS\n", compared, t_e[0][4], t_e[1][4]);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(qwt);
    ds4_gpu_tensor_free(kwt); ds4_gpu_tensor_free(mt);
    free(x); free(actual); free(kv); free(qw); free(kw);
    return 1;
}

#ifdef __APPLE__
static int check_engram_gather(void) {
    enum {
        COLS = DS4_ENGRAM_COLS,
        DIM = DS4_ENGRAM_DIM,
        ROW_BYTES = DS4_ENGRAM_ROW_BYTES,
        EXH_ROWS = 256,
        TBL0_ROWS = 128,
        TBL1_ROWS = 97,
        MAX_R = 32
    };
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t exh_off = 37u;
    const uint64_t tbl0_off = ((exh_off + (uint64_t)EXH_ROWS * ROW_BYTES + 63u) & ~UINT64_C(63)) + 32u;
    const uint64_t tbl1_off = ((tbl0_off + (uint64_t)TBL0_ROWS * ROW_BYTES + page - 1u) & ~(page - 1u)) + 160u;
    const uint64_t raw_end = tbl1_off + (uint64_t)TBL1_ROWS * ROW_BYTES;
    const uint64_t map_bytes = (raw_end + page - 1u) / page * page;

    uint8_t *buf = NULL;
    CHECK(posix_memalign((void **)&buf, (size_t)page, (size_t)map_bytes) == 0);
    memset(buf, 0xaa, (size_t)map_bytes);

    uint8_t bad_scales[4096], bad_codes[4096];
    size_t n_bad_pairs = 0;
    uint8_t *exh = buf + exh_off;
    for (unsigned s = 0; s < 256u; s++) {
        uint8_t *row = exh + (size_t)s * ROW_BYTES;
        const unsigned safe_scale = s < 255u ? s : 127u;
        for (unsigned b = 0; b < 8u; b++) row[DIM + b] = (uint8_t)safe_scale;
        for (unsigned c = 0; c < 256u; c++) {
            const uint8_t mag = (uint8_t)(c & 0x7fu);
            bool valid = (mag != 0x7fu) && (s < 255u);
            if (valid && mag != 0u) {
                const float fv = ldexpf(ds4_e4m3fn_value((uint8_t)c), (int)s - 127);
                uint32_t bits;
                memcpy(&bits, &fv, sizeof(bits));
                bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
                float rf;
                memcpy(&rf, &bits, sizeof(rf));
                valid = isfinite(rf) != 0;
            }
            if (valid) {
                row[c] = (uint8_t)c;
            } else {
                row[c] = 0u;
                if (n_bad_pairs < sizeof(bad_scales)) {
                    bad_scales[n_bad_pairs] = (uint8_t)s;
                    bad_codes[n_bad_pairs] = (uint8_t)c;
                    n_bad_pairs++;
                }
            }
        }
    }
    CHECK(n_bad_pairs > 500u);

    uint64_t rng = UINT64_C(0x6a09e667f3bcc909);
    const uint64_t tbl_offs[2] = {tbl0_off, tbl1_off};
    const uint32_t tbl_rows[2] = {TBL0_ROWS, TBL1_ROWS};
    for (unsigned t = 0; t < 2u; t++) {
        uint8_t *base = buf + tbl_offs[t];
        for (uint32_t r = 0; r < tbl_rows[t]; r++) {
            uint8_t *row = base + (size_t)r * ROW_BYTES;
            for (uint32_t b = 0; b < 8u; b++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                row[DIM + b] = (r == 0u && b == 0u) ? 0u
                             : (r == tbl_rows[t] - 1u && b == 7u) ? 246u
                             : (uint8_t)(rng % 241u);
            }
            for (uint32_t j = 0; j < DIM; j++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                uint8_t code = (uint8_t)(rng & 0xffu);
                if ((code & 0x7fu) == 0x7fu) code ^= 1u;
                if (r == 0u && j < 16u) code = (uint8_t)(j < 8u ? j : (0x80u | (j - 8u)));
                if (r == tbl_rows[t] - 1u && j == DIM - 1u) code = 0x7eu;
                row[j] = code;
            }
        }
    }

    char path[256];
    const char *tmp = getenv("TMPDIR");
    snprintf(path, sizeof(path), "%s/ds4-v41-engram-gather-XXXXXX", tmp && tmp[0] ? tmp : "/tmp");
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    {
        size_t written = 0;
        while (written < (size_t)raw_end) {
            const ssize_t n = write(fd, buf + written, (size_t)raw_end - written);
            CHECK(n > 0);
            written += (size_t)n;
        }
        close(fd);
    }

    ds4_engram_table exh_tbl = {.fd = -1}, tbl[2] = {{.fd = -1}, {.fd = -1}};
    CHECK(ds4_engram_table_open(&exh_tbl, path, exh_off, EXH_ROWS));
    CHECK(ds4_engram_table_open(&tbl[0], path, tbl0_off, TBL0_ROWS));
    CHECK(ds4_engram_table_open(&tbl[1], path, tbl1_off, TBL1_ROWS));
    CHECK(ds4_gpu_set_model_map(buf, map_bytes));

    const size_t max_out_floats = (size_t)MAX_R * COLS * DIM + 64u;
    const size_t max_out_bytes = max_out_floats * sizeof(float);
    float *host_want = malloc(max_out_bytes);
    float *gpu_got = malloc(max_out_bytes);
    uint32_t *poison = malloc(max_out_bytes);
    CHECK(host_want && gpu_got && poison);
    memset(poison, 0xff, max_out_bytes);

    ds4_gpu_tensor *t_ids = upload(NULL, (size_t)MAX_R * COLS * sizeof(uint32_t));
    ds4_gpu_tensor *t_out = upload(NULL, max_out_bytes);
    ds4_gpu_tensor *t_bad = upload(NULL, sizeof(uint32_t));
    CHECK(t_ids && t_out && t_bad);

    {
        uint32_t ids[EXH_ROWS];
        for (uint32_t i = 0; i < EXH_ROWS; i++) ids[i] = i;
        float exh_want[EXH_ROWS * DIM];
        CHECK(ds4_engram_read(&exh_tbl, ids, EXH_ROWS, exh_want));
        for (uint32_t base = 0; base < EXH_ROWS; base += 16u) {
            const uint32_t zero = 0u;
            uint32_t bad = 2u;
            CHECK(ds4_gpu_tensor_write(t_ids, 0, ids + base, 16u * sizeof(uint32_t)));
            CHECK(ds4_gpu_tensor_write(t_out, 0, poison, max_out_bytes));
            CHECK(ds4_gpu_tensor_write(t_bad, 0, &zero, sizeof(zero)));
            CHECK(ds4_gpu_dsv41_engram_gather(t_out, t_bad, t_ids, buf, map_bytes, exh_off, EXH_ROWS, 16u, 1u));
            CHECK(ds4_gpu_synchronize());
            CHECK(ds4_gpu_tensor_read(t_bad, 0, &bad, sizeof(bad)));
            CHECK(bad == 0u);
            CHECK(ds4_gpu_tensor_read(t_out, 0, gpu_got, max_out_bytes));
            CHECK(!memcmp(gpu_got, exh_want + (size_t)base * DIM, 16u * DIM * sizeof(float)));
            CHECK(!memcmp(gpu_got + 16u * DIM, poison, max_out_bytes - 16u * DIM * sizeof(float)));
        }
    }

    {
        uint8_t saved_row[ROW_BYTES];
        memcpy(saved_row, exh, ROW_BYTES);
        for (size_t k = 0; k < n_bad_pairs; k++) {
            uint8_t probe[ROW_BYTES];
            memset(probe, 0, sizeof(probe));
            for (unsigned b = 0; b < 8u; b++) probe[DIM + b] = 127u;
            const uint32_t pos = (uint32_t)(k % DIM);
            probe[DIM + pos / 32u] = bad_scales[k];
            probe[pos] = bad_codes[k];
            memcpy(exh, probe, ROW_BYTES);
            const uint32_t id = 0u, zero = 0u;
            uint32_t bad = 0u;
            CHECK(ds4_gpu_tensor_write(t_ids, 0, &id, sizeof(id)));
            CHECK(ds4_gpu_tensor_write(t_bad, 0, &zero, sizeof(zero)));
            CHECK(ds4_gpu_dsv41_engram_gather(t_out, t_bad, t_ids, buf, map_bytes, exh_off, EXH_ROWS, 1u, 1u));
            CHECK(ds4_gpu_synchronize());
            CHECK(ds4_gpu_tensor_read(t_bad, 0, &bad, sizeof(bad)));
            CHECK(bad == 1u);
        }
        memcpy(exh, saved_row, ROW_BYTES);
        const uint8_t cpu_bad[3][2] = {{255u, 0u}, {127u, 0x7fu}, {254u, 0x7eu}};
        for (size_t k = 0; k < 3u; k++) {
            uint8_t probe[ROW_BYTES];
            memcpy(probe, saved_row, ROW_BYTES);
            probe[DIM] = cpu_bad[k][0];
            probe[0] = cpu_bad[k][1];
            int wfd = open(path, O_WRONLY);
            CHECK(wfd >= 0);
            CHECK(pwrite(wfd, probe, ROW_BYTES, (off_t)exh_off) == ROW_BYTES);
            close(wfd);
            const uint32_t id = 0u;
            float tmp_out[DIM];
            CHECK(!ds4_engram_read(&exh_tbl, &id, 1u, tmp_out));
        }
    }

    const uint32_t batch_sizes[] = {1u, 2u, 3u, 4u, 8u, 15u, 16u, 17u, 32u};
    uint32_t batch_cases = 0;
    for (unsigned t = 0; t < 2u; t++) {
        for (size_t bi = 0; bi < sizeof(batch_sizes) / sizeof(*batch_sizes); bi++) {
            const uint32_t R = batch_sizes[bi];
            uint32_t ids[MAX_R * COLS];
            for (uint32_t i = 0; i < R * COLS; i++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                ids[i] = (uint32_t)(rng % tbl_rows[t]);
            }
            ids[0] = 0u;
            ids[R * COLS - 1u] = tbl_rows[t] - 1u;
            CHECK(ds4_engram_read_batch(&tbl[t], ids, R, COLS, host_want));
            const uint32_t zero = 0u;
            uint32_t bad = 2u;
            CHECK(ds4_gpu_tensor_write(t_ids, 0, ids, (uint64_t)R * COLS * sizeof(uint32_t)));
            CHECK(ds4_gpu_tensor_write(t_out, 0, poison, max_out_bytes));
            CHECK(ds4_gpu_tensor_write(t_bad, 0, &zero, sizeof(zero)));
            CHECK(ds4_gpu_dsv41_engram_gather(t_out, t_bad, t_ids, buf, map_bytes,
                                              tbl_offs[t], tbl_rows[t], COLS, R));
            CHECK(ds4_gpu_synchronize());
            CHECK(ds4_gpu_tensor_read(t_bad, 0, &bad, sizeof(bad)));
            CHECK(bad == 0u);
            CHECK(ds4_gpu_tensor_read(t_out, 0, gpu_got, max_out_bytes));
            const size_t n_floats = (size_t)R * COLS * DIM;
            CHECK(!memcmp(host_want, gpu_got, n_floats * sizeof(float)));
            CHECK(!memcmp(gpu_got + n_floats, poison, max_out_bytes - n_floats * sizeof(float)));
            batch_cases++;
        }
    }

    {
        const uint32_t oob[] = {TBL0_ROWS, TBL0_ROWS + 1u, UINT32_MAX};
        uint32_t ids[4u * COLS];
        memset(ids, 0, sizeof(ids));
        for (size_t k = 0; k < sizeof(oob) / sizeof(*oob); k++) {
            ids[2u * COLS + 17u] = oob[k];
            const uint32_t zero = 0u;
            uint32_t bad = 0u;
            CHECK(ds4_gpu_tensor_write(t_ids, 0, ids, sizeof(ids)));
            CHECK(ds4_gpu_tensor_write(t_out, 0, poison, max_out_bytes));
            CHECK(ds4_gpu_tensor_write(t_bad, 0, &zero, sizeof(zero)));
            CHECK(ds4_gpu_dsv41_engram_gather(t_out, t_bad, t_ids, buf, map_bytes, tbl0_off, TBL0_ROWS, COLS, 4u));
            CHECK(ds4_gpu_synchronize());
            CHECK(ds4_gpu_tensor_read(t_bad, 0, &bad, sizeof(bad)));
            CHECK(bad == 1u);
            CHECK(ds4_gpu_tensor_read(t_out, 0, gpu_got, max_out_bytes));
            CHECK(!memcmp(gpu_got + 4u * COLS * DIM, poison, max_out_bytes - 4u * COLS * DIM * sizeof(float)));
        }
        CHECK(!ds4_gpu_dsv41_engram_gather(t_out, t_bad, t_ids, buf, map_bytes, tbl0_off, TBL0_ROWS, COLS, 0u));
        CHECK(!ds4_gpu_dsv41_engram_gather(t_out, t_bad, t_ids, buf, map_bytes, tbl0_off, TBL0_ROWS, 0u, 1u));
        CHECK(!ds4_gpu_dsv41_engram_gather(t_out, t_bad, t_ids, buf, map_bytes, tbl0_off, TBL0_ROWS, 65u, 1u));
        CHECK(!ds4_gpu_dsv41_engram_gather(t_out, t_bad, t_ids, buf, map_bytes, tbl0_off, 0u, COLS, 1u));
        CHECK(!ds4_gpu_dsv41_engram_gather(t_out, t_bad, t_ids, buf, map_bytes, map_bytes - 100u, 1u, COLS, 1u));
        ds4_gpu_tensor *tiny = ds4_gpu_tensor_view(t_out, 0, 128u);
        CHECK(tiny);
        CHECK(!ds4_gpu_dsv41_engram_gather(tiny, t_bad, t_ids, buf, map_bytes, tbl0_off, TBL0_ROWS, COLS, 1u));
        ds4_gpu_tensor_free(tiny);
    }

    ds4_gpu_tensor_free(t_ids);
    ds4_gpu_tensor_free(t_out);
    ds4_gpu_tensor_free(t_bad);
    free(host_want);
    free(gpu_got);
    free(poison);
    ds4_engram_table_close(&exh_tbl);
    ds4_engram_table_close(&tbl[0]);
    ds4_engram_table_close(&tbl[1]);
    unlink(path);
    ds4_gpu_cleanup();
    free(buf);
    CHECK(ds4_gpu_init());
    fprintf(stderr, "V4.1 Engram GPU gather: 65536 (scale,code) pairs (%zu invalid flagged) + %u batch cases (1..32, "
                    "tables 0 & 1, non-zero offsets) bit-exact vs CPU PASS\n", n_bad_pairs, batch_cases);
    return 1;
}
#endif

static int check_engram_rows(void) {
    enum { D = 5120, SPARE = 16 };
    const uint32_t counts[] = {1, 5, 8, 9, 2048, 4096 + 777, 8192};
    const uint32_t poison_bits = 0x7fc0dead;
    float poison;
    memcpy(&poison, &poison_bits, sizeof(poison));
    float *qw = malloc(4 * D * sizeof(float)), *kw = malloc(4 * D * sizeof(float));
    CHECK(qw && kw);
    for (int i = 0; i < 4 * D; i++) { qw[i] = random_value(); kw[i] = random_value() * 2.0f; }
    ds4_gpu_tensor *qwt = upload(qw, 4 * D * sizeof(float)), *kwt = upload(kw, 4 * D * sizeof(float));
    CHECK(qwt && kwt);
    size_t compared = 0;
    for (size_t ci = 0; ci < sizeof(counts) / sizeof(*counts); ci++) {
        const uint32_t rows = counts[ci], unique = rows / 3u ? rows / 3u : 1u, base = 4099u * (uint32_t)ci;
        const size_t xn = (size_t)rows * 4u * D, en = (size_t)rows * 5u * D, cn = (size_t)(unique + SPARE) * 5u * D;
        float *x = malloc(xn * sizeof(float)), *xm = malloc(xn * sizeof(float));
        float *a = malloc(xn * sizeof(float)), *b = malloc(xn * sizeof(float));
        float *kv = malloc(cn * sizeof(float)), *wide = malloc(en * sizeof(float));
        uint32_t *inv = malloc((size_t)rows * sizeof(uint32_t));
        uint8_t *mask = malloc(rows);
        CHECK(x && xm && a && b && kv && wide && inv && mask);
        for (size_t i = 0; i < xn; i++) x[i] = bf16(random_value());
        for (size_t i = 0; i < cn; i++) kv[i] = i < (size_t)unique * 5u * D ? random_value() * 0.5f : poison;
        memcpy(xm, x, xn * sizeof(float));
        for (uint32_t t = 0; t < rows; t++) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            const uint32_t idx = t < unique ? t : seed % unique;
            inv[t] = base + idx;
            memcpy(wide + (size_t)t * 5u * D, kv + (size_t)idx * 5u * D, 5u * D * sizeof(float));
            mask[t] = t % 5u != 3u;
            if (!mask[t])
                for (uint32_t i = 0; i < 4u * D; i++) {
                    const uint32_t bits = 0x7fc00000u | ((t * 4u * D + i) & 0x3fffffu);
                    memcpy(&xm[(size_t)t * 4u * D + i], &bits, sizeof(bits));
                }
        }
        ds4_gpu_tensor *xt = upload(NULL, xn * sizeof(float)), *wt = upload(wide, en * sizeof(float));
        ds4_gpu_tensor *kt = upload(kv, cn * sizeof(float)), *it = upload(inv, (size_t)rows * sizeof(uint32_t));
        ds4_gpu_tensor *mt = upload(mask, rows);
        CHECK(xt && wt && kt && it && mt);
        for (int spread = 0; spread < 2; spread++) {
            if (spread) unsetenv("DS4_METAL_DISABLE_V41_ENGRAM_SPREAD");
            else setenv("DS4_METAL_DISABLE_V41_ENGRAM_SPREAD", "1", 1);
            for (int masked = 0; masked < 2; masked++) {
                const float *in = masked ? xm : x;
                const ds4_gpu_tensor *m = masked ? mt : NULL;
                CHECK(ds4_gpu_tensor_write(xt, 0, in, xn * sizeof(float)));
                CHECK(ds4_gpu_dsv41_engram_add(xt, wt, qwt, kwt, m, NULL, 0, rows, D, rows, 1e-6f));
                CHECK(ds4_gpu_tensor_read(xt, 0, a, xn * sizeof(float)));
                CHECK(ds4_gpu_tensor_write(xt, 0, in, xn * sizeof(float)));
                CHECK(ds4_gpu_dsv41_engram_add(xt, kt, qwt, kwt, m, it, base, unique, D, rows, 1e-6f));
                CHECK(ds4_gpu_tensor_read(xt, 0, b, xn * sizeof(float)));
                for (size_t i = 0; i < xn; i++) {
                    if (memcmp(a + i, b + i, sizeof(float))) {
                        fprintf(stderr, "Engram gate through the row index: rows %u spread %d masked %d output %zu: "
                                "%.9g against the expanded rows' %.9g\n", rows, spread, masked, i, b[i], a[i]);
                        return 0;
                    }
                }
                size_t moved = 0;
                for (uint32_t t = 0; t < rows; t++) {
                    const size_t o = (size_t)t * 4u * D;
                    const bool held = masked && !mask[t];
                    if (held) CHECK(!memcmp(b + o, in + o, 4u * D * sizeof(float)));
                    else moved += memcmp(b + o, in + o, 4u * D * sizeof(float)) != 0;
                    for (uint32_t i = 0; !held && i < 4u * D; i++) CHECK(isfinite(b[o + i]));
                }
                CHECK(moved > 0);
                compared += xn;
            }
        }
        unsetenv("DS4_METAL_DISABLE_V41_ENGRAM_SPREAD");
        CHECK(!ds4_gpu_dsv41_engram_add(xt, kt, qwt, kwt, NULL, it, base, unique + SPARE + 1u, D, rows, 1e-6f));
        CHECK(!ds4_gpu_dsv41_engram_add(xt, kt, qwt, kwt, NULL, NULL, 0, unique, D, unique + SPARE + 1u, 1e-6f));
        if (rows > 1u) {
            ds4_gpu_tensor *short_rows = ds4_gpu_tensor_view(it, 0, (uint64_t)(rows - 1u) * sizeof(uint32_t));
            CHECK(short_rows && !ds4_gpu_dsv41_engram_add(xt, kt, qwt, kwt, NULL, short_rows, base, unique, D, rows, 1e-6f));
            ds4_gpu_tensor_free(short_rows);
        }
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(kt);
        ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(mt);
        free(x); free(xm); free(a); free(b); free(kv); free(wide); free(inv); free(mask);
    }
    ds4_gpu_tensor_free(qwt); ds4_gpu_tensor_free(kwt);
    free(qw); free(kw);
    fprintf(stderr, "V4.1 Engram gate through a row index: %zu outputs bit for bit with the expanded rows at 1-8192 rows, "
                    "NaN past the unique rows unread, masked NaN rows kept PASS\n", compared);
    return 1;
}

static int check_rope_stride(void) {
    enum { WIDTH = 512, HEADS = 2, ROWS = 129, N = WIDTH * HEADS * ROWS };
    ds4_gpu_tensor *a = upload(NULL, (N + 1u) * sizeof(float));
    ds4_gpu_tensor *b = upload(NULL, (N + 1u) * sizeof(float));
    CHECK(a && b);
    float *x = ds4_gpu_tensor_contents(a), *y = ds4_gpu_tensor_contents(b);
    const uint32_t starts[] = {0, 126, 32766, 1048318};
    for (uint32_t kind = 0; kind < 2; kind++) for (uint32_t inverse = 0; inverse < 2; inverse++) {
        for (size_t i = 0; i < sizeof(starts) / sizeof(*starts); i++) {
            for (size_t j = 0; j < N; j++) x[j] = y[j] = bf16(random_value());
            x[N] = y[N] = 12345;
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_dsv41_rope_stride(a, WIDTH, HEADS, ROWS, starts[i], 2, kind, inverse));
            for (uint32_t row = 0; row < ROWS; row++) {
                ds4_gpu_tensor *v = ds4_gpu_tensor_view(b, (uint64_t)row * WIDTH * HEADS * 4u,
                                                       WIDTH * HEADS * 4u);
                CHECK(v && ds4_gpu_dsv41_rope(v, WIDTH, HEADS, 1, starts[i] + row * 2u, kind, inverse));
                ds4_gpu_tensor_free(v);
            }
            CHECK(ds4_gpu_end_commands());
            CHECK(!memcmp(x, y, (N + 1u) * sizeof(float)) && x[N] == 12345);
        }
    }
    CHECK(!ds4_gpu_dsv41_rope_stride(a, WIDTH, HEADS, ROWS, 0, 0, true, false));
    CHECK(!ds4_gpu_dsv41_rope_stride(a, WIDTH, HEADS, ROWS, 1048320, 2, true, false));
    CHECK(!ds4_gpu_dsv41_rope_stride(a, WIDTH, HEADS, ROWS + 1, 0, 2, true, false));
    CHECK(!ds4_gpu_dsv41_rope_stride(a, WIDTH, HEADS, ROWS, 0, UINT32_MAX, true, false));
    ds4_gpu_tensor_free(b); ds4_gpu_tensor_free(a);
    fprintf(stderr, "V4.1 strided RoPE: exact row parity through 1M positions, guards PASS\n");
    return 1;
}

static int check_pool(void) {
    enum { D = 512, ROWS = 257, PAIRS = ROWS / 2 };
    float *kv = malloc(ROWS * D * sizeof(float)), *scores = malloc(ROWS * D * sizeof(float));
    float *got = malloc(PAIRS * D * sizeof(float)), *reference = malloc(PAIRS * D * sizeof(float));
    CHECK(kv && scores && got && reference);
    for (int i = 0; i < ROWS * D; i++) { kv[i] = random_value(); scores[i] = random_value() * 25; }
    ds4_gpu_tensor *kt = upload(kv, ROWS * D * sizeof(float));
    ds4_gpu_tensor *st = upload(scores, ROWS * D * sizeof(float));
    ds4_gpu_tensor *pk = upload(NULL, D * sizeof(float)), *ps = upload(NULL, D * sizeof(float));
    ds4_gpu_tensor *out = upload(NULL, PAIRS * D * sizeof(float));
    CHECK(kt && st && pk && ps && out);
    const uint32_t chunks[] = {257, 1, 2, 3, 17, 127, 128, 129};
    for (size_t c = 0; c < sizeof(chunks) / sizeof(*chunks); c++) {
        CHECK(ds4_gpu_tensor_fill_f32(pk, NAN, D));
        CHECK(ds4_gpu_tensor_fill_f32(ps, NAN, D));
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t start = 0; start < ROWS;) {
            uint32_t n = chunks[c] < ROWS - start ? chunks[c] : ROWS - start;
            uint32_t pairs = (n + (start & 1u)) / 2;
            ds4_gpu_tensor *k = ds4_gpu_tensor_view(kt, (uint64_t)start * D * 4, (uint64_t)n * D * 4);
            ds4_gpu_tensor *s = ds4_gpu_tensor_view(st, (uint64_t)start * D * 4, (uint64_t)n * D * 4);
            ds4_gpu_tensor *o = pairs ? ds4_gpu_tensor_view(out, (uint64_t)(start / 2) * D * 4,
                                                         (uint64_t)pairs * D * 4) : NULL;
            CHECK(k && s && (!pairs || o));
            CHECK(ds4_gpu_dsv41_pool2(o, k, s, pk, ps, D, n, start));
            ds4_gpu_tensor_free(k); ds4_gpu_tensor_free(s); ds4_gpu_tensor_free(o);
            start += n;
        }
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(out, 0, got, PAIRS * D * sizeof(float)));
        if (!c) {
            memcpy(reference, got, PAIRS * D * sizeof(float));
            for (int p = 0; p < PAIRS; p++) for (int i = 0; i < D; i++) {
                const int a = 2 * p * D + i, b = a + D;
                const double gate = 1 / (1 + exp((double)scores[b] - scores[a]));
                const float expected = bf16((float)(kv[a] * gate + kv[b] * (1 - gate)));
                CHECK(isfinite(got[p * D + i]));
                CHECK(fabsf(got[p * D + i] - expected) <= fmaxf(1e-6f, fabsf(expected) / 128));
            }
        } else CHECK(!memcmp(reference, got, PAIRS * D * sizeof(float)));
        float tail[D];
        CHECK(ds4_gpu_tensor_read(pk, 0, tail, sizeof(tail)));
        CHECK(!memcmp(tail, kv + (ROWS - 1) * D, sizeof(tail)));
        CHECK(ds4_gpu_tensor_read(ps, 0, tail, sizeof(tail)));
        CHECK(!memcmp(tail, scores + (ROWS - 1) * D, sizeof(tail)));
    }
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_dsv41_pool2(out, kt, st, pk, ps, D, ROWS - 1, 0));
    CHECK(ds4_gpu_end_commands());
    CHECK(!memcmp(ds4_gpu_tensor_contents(pk), kv + (ROWS - 3) * D, D * sizeof(float)));
    CHECK(!memcmp(ds4_gpu_tensor_contents(ps), scores + (ROWS - 3) * D, D * sizeof(float)));
    CHECK(!memcmp(ds4_gpu_tensor_contents(out), reference, PAIRS * D * sizeof(float)));
    ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(pk);
    ds4_gpu_tensor_free(ps); ds4_gpu_tensor_free(out);
    free(kv); free(scores); free(got); free(reference);
    fprintf(stderr, "V4.1 pair pooling: exact across eight chunk sizes\n");
    return 1;
}

typedef struct { float score; uint32_t index; } candidate;
static int candidate_desc(const void *a, const void *b) {
    const candidate *x = a, *y = b;
    return x->score > y->score ? -1 : x->score < y->score ? 1 :
           x->index < y->index ? -1 : x->index > y->index;
}

static int check_candidates(void) {
    const uint32_t widths[] = {1, 7, 8, 9, 127, 16385, 17017};
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
        const uint32_t n = widths[wi], blocks = (n + 7) / 8, rows = 17;
        const uint32_t top = blocks < 2048 ? blocks : 2048;
        float *scores = malloc((size_t)n * rows * 4), *got = malloc((size_t)n * rows * 4);
        float *maxima = malloc((size_t)blocks * rows * 4);
        candidate *sorted = malloc(blocks * sizeof(candidate));
        uint8_t *kept = malloc(blocks);
        CHECK(scores && got && maxima && sorted && kept);
        for (uint32_t r = 0; r < rows; r++) for (uint32_t i = 0; i < n; i++)
            scores[(size_t)r * n + i] = (float)((i * 7919u + r * 1009u) % 104729u) - 50000;
        ds4_gpu_tensor *s = upload(NULL, (size_t)n * rows * 4);
        ds4_gpu_tensor *b = upload(NULL, (size_t)blocks * rows * 4);
        ds4_gpu_tensor *t = upload(NULL, (size_t)top * rows * 4);
        ds4_gpu_tensor *m = upload(NULL, (size_t)blocks * rows * 4);
        CHECK(s && b && t && m);
        for (uint32_t ratio = 1; ratio <= 2; ratio++) for (int late = 0; late < 2; late++) {
            const uint32_t start = late ? n * ratio - 1 : 0;
            CHECK(ds4_gpu_tensor_write(s, 0, scores, (size_t)n * rows * 4));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_dsv41_candidate_blocks(b, s, n, rows, start, ratio));
            CHECK(ds4_gpu_indexer_topk_tensor(t, b, blocks, rows, top));
            CHECK(ds4_gpu_core_topk_mask_tensor(m, t, blocks, rows, top));
            CHECK(ds4_gpu_dsv41_candidate_filter(s, m, n, rows, start, ratio));
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(b, 0, maxima, (size_t)blocks * rows * 4));
            CHECK(ds4_gpu_tensor_read(s, 0, got, (size_t)n * rows * 4));
            for (uint32_t r = 0; r < rows; r++) {
                uint32_t visible = (start + r + 1) / ratio;
                if (visible > n) visible = n;
                for (uint32_t j = 0; j < blocks; j++) {
                    float best = -INFINITY;
                    for (uint32_t i = j * 8; i < (j + 1) * 8 && i < visible; i++)
                        best = fmaxf(best, scores[(size_t)r * n + i]);
                    if (visible && j == (visible - 1) / 8) best = INFINITY;
                    CHECK(maxima[(size_t)r * blocks + j] == best);
                    sorted[j] = (candidate){best, j};
                }
                qsort(sorted, blocks, sizeof(*sorted), candidate_desc);
                memset(kept, 0, blocks);
                for (uint32_t j = 0; j < top; j++)
                    if (sorted[j].score > -INFINITY) kept[sorted[j].index] = 1;
                for (uint32_t i = 0; i < n; i++) {
                    float expected = i < visible && kept[i / 8] ? scores[(size_t)r * n + i] : -INFINITY;
                    CHECK(got[(size_t)r * n + i] == expected);
                }
            }
            const uint32_t stride = blocks + 5u;
            float *rowmask = malloc((size_t)blocks * rows * 4), *a1 = malloc((size_t)n * rows * 4);
            ds4_gpu_tensor *ms = upload(NULL, (size_t)stride * rows * 4), *s1 = upload(NULL, (size_t)n * rows * 4);
            CHECK(rowmask && a1 && ms && s1);
            CHECK(ds4_gpu_tensor_read(m, 0, rowmask, (size_t)blocks * rows * 4));
            float *msv = ds4_gpu_tensor_contents(ms);
            for (size_t i = 0; i < (size_t)stride * rows; i++) msv[i] = 12345.0f;
            for (uint32_t r = 0; r < rows; r++) memcpy(msv + (size_t)r * stride, rowmask + (size_t)r * blocks, blocks * 4);
            for (uint32_t r = 0; r < rows; r++) {
                uint32_t visible = (start + r + 1) / ratio;
                if (visible > n) visible = n;
                for (uint32_t i = 0; i < n; i++)
                    a1[(size_t)r * n + i] = i < visible ? scores[(size_t)r * n + i] : -INFINITY;
            }
            CHECK(ds4_gpu_tensor_write(s, 0, a1, (size_t)n * rows * 4) && ds4_gpu_tensor_write(s1, 0, a1, (size_t)n * rows * 4));
            CHECK(ds4_gpu_dsv41_candidate_filter_rows(s1, ms, n, rows, start, ratio, stride));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < rows; r++) {
                uint32_t visible = (start + r + 1) / ratio;
                if (visible > n) visible = n;
                if (!visible) continue;
                ds4_gpu_tensor *sr = ds4_gpu_tensor_view(s, (size_t)r * n * 4, visible * 4);
                ds4_gpu_tensor *mr = ds4_gpu_tensor_view(m, (size_t)r * blocks * 4, (visible + 7) / 8 * 4);
                CHECK(sr && mr && ds4_gpu_dsv41_candidate_filter(sr, mr, visible, 1, start + r, ratio));
                ds4_gpu_tensor_free(sr); ds4_gpu_tensor_free(mr);
            }
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(s, 0, got, (size_t)n * rows * 4));
            CHECK(!memcmp(got, ds4_gpu_tensor_contents(s1), (size_t)n * rows * 4));
            CHECK(!ds4_gpu_dsv41_candidate_filter_rows(s1, ms, n, rows, start, ratio, blocks - 1u));
            ds4_gpu_tensor_free(ms); ds4_gpu_tensor_free(s1); free(rowmask); free(a1);
        }
        CHECK(!ds4_gpu_dsv41_candidate_blocks(b, s, n, rows, UINT32_MAX, 1));
        CHECK(!ds4_gpu_dsv41_candidate_blocks(b, s, n, rows, 0, 0));
        CHECK(!ds4_gpu_dsv41_candidate_filter(s, m, n, rows + 1, 0, 1));
        ds4_gpu_tensor_free(s); ds4_gpu_tensor_free(b); ds4_gpu_tensor_free(t); ds4_gpu_tensor_free(m);
        free(scores); free(got); free(maxima); free(sorted); free(kept);
    }
    fprintf(stderr, "V4.1 causal candidate blocks and filtering, and the rows filter over strided masks: exact\n");
    return 1;
}

static int check_prefill_candidates(void) {
    enum { CTX = 24000, ROWS = 32 };
    const uint32_t stride = (CTX + 7) / 8;
    static const uint32_t starts[] = {16360, 20000, 1100};
    ds4_gpu_tensor *sa = upload(NULL, (size_t)CTX * ROWS * 4), *sb = upload(NULL, (size_t)CTX * ROWS * 4);
    ds4_gpu_tensor *ma = upload(NULL, (size_t)stride * ROWS * 4), *mb = upload(NULL, (size_t)stride * ROWS * 4);
    ds4_gpu_tensor *bs = upload(NULL, (size_t)stride * ROWS * 4), *sel = upload(NULL, 2048 * ROWS * 4);
    float *host = malloc((size_t)CTX * ROWS * 4);
    CHECK(sa && sb && ma && mb && bs && sel && host);
    uint32_t cases = 0;
    for (size_t si = 0; si < sizeof(starts) / sizeof(*starts); si++) for (int coarse = 0; coarse < 2; coarse++) {
        const uint32_t start = starts[si], rows = ROWS, width = start + rows + 77;
        for (uint32_t t = 0; t < rows; t++) {
            const uint32_t visible = start + t + 1;
            for (uint32_t x = 0; x < width; x++)
                host[(size_t)t * width + x] = x >= visible ? -INFINITY :
                    coarse ? (float)((x * 7u + t * 3u) % 23u) - 11.0f : random_value();
        }
        CHECK(ds4_gpu_tensor_write(sa, 0, host, (size_t)width * rows * 4) &&
              ds4_gpu_tensor_write(sb, 0, host, (size_t)width * rows * 4));
        float *pa = ds4_gpu_tensor_contents(ma), *pb = ds4_gpu_tensor_contents(mb);
        for (size_t i = 0; i < (size_t)stride * ROWS; i++) pa[i] = pb[i] = 12345.0f;
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t t = 0; t < rows; t++) {
            const uint32_t visible = start + t + 1, blocks = (visible + 7) / 8, top = blocks < 2048 ? blocks : 2048;
            ds4_gpu_tensor *sr = ds4_gpu_tensor_view(sa, (size_t)t * width * 4, (size_t)visible * 4);
            ds4_gpu_tensor *mr = ds4_gpu_tensor_view(ma, (size_t)t * stride * 4, (size_t)blocks * 4);
            CHECK(sr && mr && ds4_gpu_dsv41_candidate_blocks(bs, sr, visible, 1, start + t, 1) &&
                  ds4_gpu_indexer_topk_tensor(sel, bs, blocks, 1, top) &&
                  ds4_gpu_core_topk_mask_tensor(mr, sel, blocks, 1, top));
            ds4_gpu_tensor_free(sr); ds4_gpu_tensor_free(mr);
        }
        for (uint32_t t = 0; t < rows; t++) {
            const uint32_t visible = start + t + 1;
            ds4_gpu_tensor *sr = ds4_gpu_tensor_view(sa, (size_t)t * width * 4, (size_t)visible * 4);
            ds4_gpu_tensor *mr = ds4_gpu_tensor_view(ma, (size_t)t * stride * 4, (size_t)((visible + 7) / 8) * 4);
            CHECK(sr && mr && ds4_gpu_dsv41_candidate_filter(sr, mr, visible, 1, start + t, 1));
            ds4_gpu_tensor_free(sr); ds4_gpu_tensor_free(mr);
        }
        CHECK(ds4_gpu_end_commands());
        const uint32_t blocks = (width + 7) / 8, top = blocks < 2048 ? blocks : 2048;
        ds4_gpu_tensor *mv = ds4_gpu_tensor_view(mb, 0, ((size_t)(rows - 1) * stride + blocks) * 4);
        CHECK(mv && ds4_gpu_dsv41_candidate_blocks(bs, sb, width, rows, start, 1) &&
              ds4_gpu_indexer_topk_tensor(sel, bs, blocks, rows, top) &&
              ds4_gpu_core_topk_mask_rows_tensor(mv, sel, blocks, rows, top, stride) &&
              ds4_gpu_dsv41_candidate_filter_rows(sb, mv, width, rows, start, 1, stride));
        CHECK(ds4_gpu_synchronize());
        ds4_gpu_tensor_free(mv);
        const float *fa = ds4_gpu_tensor_contents(sa), *fb = ds4_gpu_tensor_contents(sb);
        for (uint32_t t = 0; t < rows; t++) {
            const uint32_t visible = start + t + 1;
            for (uint32_t j = 0; j < (visible + 7) / 8; j++) {
                const float a = pa[(size_t)t * stride + j], b = pb[(size_t)t * stride + j];
                if (memcmp(&a, &b, 4) || (a != 0.0f && a != -INFINITY)) {
                    fprintf(stderr, "prefill candidates start=%u coarse=%d row=%u block=%u: %g vs %g\n",
                            start, coarse, t, j, a, b);
                    CHECK(0);
                }
            }
            if (memcmp(fa + (size_t)t * width, fb + (size_t)t * width, (size_t)width * 4)) {
                fprintf(stderr, "prefill candidates start=%u coarse=%d row=%u: filtered scores differ\n", start, coarse, t);
                CHECK(0);
            }
        }
        cases++;
    }
    fprintf(stderr, "V4.1 prefill block choice and filter for a batch of rows: %u cases, the rows' masks and scores bit for bit PASS\n", cases);
    ds4_gpu_tensor_free(sa); ds4_gpu_tensor_free(sb); ds4_gpu_tensor_free(ma); ds4_gpu_tensor_free(mb);
    ds4_gpu_tensor_free(bs); ds4_gpu_tensor_free(sel); free(host);
    return 1;
}

static int check_index_verify_rows(void) {
    enum { HEADS = 32, DIM = 128, TOP = 512, MAX_TARGET = 40000, MAX_ROWS = 8 };
    static const uint32_t targets[] = {300, 1023, 1024, 1025, 16383, 16384, 40000};
    const uint32_t stride = (MAX_TARGET + 7u) / 8u;
    const uint64_t q_row = (uint64_t)HEADS * DIM * sizeof(float);
    const uint64_t w_row = (uint64_t)HEADS * sizeof(float);
    const uint64_t score_max = (uint64_t)MAX_TARGET * MAX_ROWS;
    const int32_t poison = 0x7fc0dead;
    ds4_gpu_tensor *k32 = upload(NULL, (size_t)MAX_TARGET * DIM * 4);
    ds4_gpu_tensor *k4 = upload(NULL, (size_t)MAX_TARGET * DS4_GPU_FP4_E8M0_ROW128_BYTES);
    ds4_gpu_tensor *qt = upload(NULL, (size_t)MAX_ROWS * q_row);
    ds4_gpu_tensor *wt = upload(NULL, (size_t)MAX_ROWS * w_row);
    ds4_gpu_tensor *mask = upload(NULL, (size_t)stride * MAX_ROWS * 4);
    ds4_gpu_tensor *mask2 = upload(NULL, (size_t)stride * MAX_ROWS * 4);
    ds4_gpu_tensor *mask3 = upload(NULL, (size_t)stride * MAX_ROWS * 4);
    ds4_gpu_tensor *ref = upload(NULL, (score_max + 1) * 4);
    ds4_gpu_tensor *got = upload(NULL, (score_max + 1) * 4);
    ds4_gpu_tensor *scores = upload(NULL, score_max * 4);
    ds4_gpu_tensor *sel_ref = upload(NULL, (size_t)MAX_ROWS * TOP * 4 + 4);
    ds4_gpu_tensor *sel_got = upload(NULL, (size_t)MAX_ROWS * TOP * 4 + 4);
    ds4_gpu_tensor *blocks_a = upload(NULL, (size_t)stride * MAX_ROWS * 4);
    ds4_gpu_tensor *blocks_r = upload(NULL, (size_t)stride * MAX_ROWS * 4);
    ds4_gpu_tensor *bids_a = upload(NULL, (size_t)2048 * MAX_ROWS * 4);
    ds4_gpu_tensor *bids_r = upload(NULL, (size_t)2048 * MAX_ROWS * 4);
    float *hscore = malloc((size_t)score_max * 4);
    int32_t *sref = malloc(((size_t)MAX_ROWS * TOP + 1) * 4);
    int32_t *sgot = malloc(((size_t)MAX_ROWS * TOP + 1) * 4);
    CHECK(k32 && k4 && qt && wt && mask && mask2 && mask3 && ref && got && scores && sel_ref &&
          sel_got && blocks_a && blocks_r && bids_a && bids_r && hscore && sref && sgot);
    float *kv = ds4_gpu_tensor_contents(k32), *qv = ds4_gpu_tensor_contents(qt);
    float *wv = ds4_gpu_tensor_contents(wt), *mav = ds4_gpu_tensor_contents(mask);
    float *rv = ds4_gpu_tensor_contents(ref), *gv = ds4_gpu_tensor_contents(got);
    for (size_t i = 0; i < (size_t)MAX_TARGET * DIM; i++)
        kv[i] = ldexpf(random_value(), (int)(i / 32 % 5) - 3);
    CHECK(ds4_gpu_core_quantize_pack(k32, DIM, MAX_TARGET, DS4_GPU_ACT_FP4_E8M0, k4, 0));
    CHECK(ds4_gpu_core_quantize(k32, DIM, MAX_TARGET, DS4_GPU_ACT_FP4_E8M0));
    for (size_t i = 0; i < (size_t)MAX_ROWS * HEADS * DIM; i++) qv[i] = random_value();
    CHECK(ds4_gpu_core_quantize(qt, DIM, MAX_ROWS * HEADS, DS4_GPU_ACT_FP4_E8M0));
    for (size_t i = 0; i < (size_t)MAX_ROWS * HEADS; i++) wv[i] = bf16(random_value() * 0.125f);
    for (uint32_t t = 0; t < MAX_ROWS; t++)
        for (uint32_t b = 0; b < stride; b++)
            mav[(size_t)t * stride + b] =
                random_value() > 2.8f || (b + t) % 97u == 0u ? 0.0f : -INFINITY;
    uint64_t compared = 0, dropped = 0, picks = 0, chains = 0;
    for (size_t ti = 0; ti < sizeof(targets) / sizeof(*targets); ti++)
    for (uint32_t ratio = 1; ratio <= 2; ratio++)
    for (uint32_t rows = 1; rows <= MAX_ROWS; rows++) {
        const uint32_t target = targets[ti];
        if ((uint64_t)target * ratio < rows) continue;
        const uint32_t pos0 = target * ratio - rows;
        const uint32_t n_comp = (pos0 + rows) / ratio;
        const uint32_t first_visible = (pos0 + 1u) / ratio;
        CHECK(n_comp == target);
        for (int format = 0; format < 2; format++) {
            ds4_gpu_tensor *cache = format ? k4 : k32;
            const uint32_t key_format = format ? DS4_GPU_INDEX_KEYS_FP4_E8M0 :
                                                 DS4_GPU_INDEX_KEYS_F32;
            const size_t written = (size_t)rows * n_comp;
            for (size_t i = 0; i < written; i++) rv[i] = gv[i] = NAN;
            rv[written] = gv[written] = 12345.0f;
            unsetenv("DS4_METAL_INDEXER_ROWS_MIN");
            unsetenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE");
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, cache, n_comp, rows, pos0,
                    ratio, key_format, 1.0f / 64.0f, NULL, 0));
            setenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE", "1", 1);
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                ds4_gpu_tensor *qrow = ds4_gpu_tensor_view(qt, (uint64_t)t * q_row, q_row);
                ds4_gpu_tensor *wrow = ds4_gpu_tensor_view(wt, (uint64_t)t * w_row, w_row);
                ds4_gpu_tensor *drow = ds4_gpu_tensor_view(ref, (uint64_t)t * n_comp * 4u,
                                                           (uint64_t)visible * 4u);
                CHECK(qrow && wrow && drow &&
                      ds4_gpu_core_indexer_score_one_tensor(drow, qrow, wrow, cache, visible, HEADS,
                                                            DIM, 1.0f / 64.0f, key_format));
                ds4_gpu_tensor_free(qrow); ds4_gpu_tensor_free(wrow); ds4_gpu_tensor_free(drow);
            }
            unsetenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE");
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            CHECK(rv[written] == 12345.0f && gv[written] == 12345.0f);
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                for (uint32_t j = 0; j < visible; j++)
                    if (memcmp(gv + (size_t)t * n_comp + j, rv + (size_t)t * n_comp + j, 4)) {
                        fprintf(stderr, "verify rows score ratio=%u rows=%u target=%u format=%d "
                                "row=%u j=%u: %.9g against the row's own %.9g\n", ratio, rows, target,
                                format, t, j, gv[(size_t)t * n_comp + j],
                                rv[(size_t)t * n_comp + j]);
                        CHECK(0);
                    }
                for (uint32_t j = visible; j < n_comp; j++)
                    CHECK(gv[(size_t)t * n_comp + j] == -INFINITY);
                compared += visible;
            }
            for (size_t i = 0; i < written; i++) rv[i] = gv[i] = NAN;
            rv[written] = gv[written] = 12345.0f;
            setenv("DS4_METAL_INDEXER_ROWS_MIN", "0", 1);
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, cache, n_comp, rows, pos0,
                    ratio, key_format, 1.0f / 64.0f, mask, stride));
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                ds4_gpu_tensor *qrow = ds4_gpu_tensor_view(qt, (uint64_t)t * q_row, q_row);
                ds4_gpu_tensor *wrow = ds4_gpu_tensor_view(wt, (uint64_t)t * w_row, w_row);
                ds4_gpu_tensor *mrow = ds4_gpu_tensor_view(mask, (uint64_t)t * stride * 4u,
                                                           (uint64_t)stride * 4u);
                ds4_gpu_tensor *drow = ds4_gpu_tensor_view(ref, (uint64_t)t * n_comp * 4u,
                                                           (uint64_t)visible * 4u);
                CHECK(qrow && wrow && mrow && drow &&
                      ds4_gpu_core_indexer_score_one_masked_tensor(drow, qrow, wrow, cache, visible,
                          HEADS, DIM, 1.0f / 64.0f, key_format, mrow, 8));
                ds4_gpu_tensor_free(qrow); ds4_gpu_tensor_free(wrow);
                ds4_gpu_tensor_free(mrow); ds4_gpu_tensor_free(drow);
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            CHECK(rv[written] == 12345.0f && gv[written] == 12345.0f);
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                for (uint32_t j = 0; j < visible; j++) {
                    if (memcmp(gv + (size_t)t * n_comp + j, rv + (size_t)t * n_comp + j, 4)) {
                        fprintf(stderr, "verify rows masked score ratio=%u rows=%u target=%u "
                                "format=%d row=%u j=%u: %.9g against the row's own %.9g\n", ratio,
                                rows, target, format, t, j, gv[(size_t)t * n_comp + j],
                                rv[(size_t)t * n_comp + j]);
                        CHECK(0);
                    }
                    CHECK((mav[(size_t)t * stride + j / 8u] == 0.0f) ==
                          isfinite(gv[(size_t)t * n_comp + j]));
                    dropped += !isfinite(gv[(size_t)t * n_comp + j]);
                }
                for (uint32_t j = visible; j < n_comp; j++)
                    CHECK(gv[(size_t)t * n_comp + j] == -INFINITY);
            }
            unsetenv("DS4_METAL_INDEXER_ROWS_MIN");
        }
        setenv("DS4_METAL_INDEXER_ROWS_MIN", "2048", 1);
        unsetenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE");
        CHECK(ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, k32, n_comp, rows, pos0, ratio,
                DS4_GPU_INDEX_KEYS_F32, 1.0f / 64.0f, NULL, 0));
        CHECK((first_visible >= 2048u) ==
              (ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, k32, n_comp, rows, pos0, ratio,
                  DS4_GPU_INDEX_KEYS_F32, 1.0f / 64.0f, mask, stride) != 0));
        setenv("DS4_METAL_INDEXER_ROWS_MIN", "6144", 1);
        CHECK((first_visible >= 6144u) ==
              (ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, k32, n_comp, rows, pos0, ratio,
                  DS4_GPU_INDEX_KEYS_F32, 1.0f / 64.0f, mask, stride) != 0));
        unsetenv("DS4_METAL_INDEXER_ROWS_MIN");
        for (uint32_t pattern = 0; pattern < 3; pattern++) {
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                for (uint32_t j = 0; j < n_comp; j++) {
                    const float v = pattern == 0 ? random_value() :
                        pattern == 1 ? (float)((j * 7u + t * 3u) % 7u) - 3.0f :
                        j % 5u == 0u ? -0.0f : j % 5u == 1u ? 0.0f :
                        j % 11u == 0u ? -INFINITY : (float)(j % 3u);
                    hscore[(size_t)t * n_comp + j] = j < visible ? v : 12345.0f;
                }
            }
            for (size_t i = 0; i < (size_t)rows * TOP + 1u; i++) sref[i] = sgot[i] = poison;
            CHECK(ds4_gpu_tensor_write(scores, 0, hscore, (size_t)rows * n_comp * 4) &&
                  ds4_gpu_tensor_write(sel_ref, 0, sref, ((size_t)rows * TOP + 1u) * 4) &&
                  ds4_gpu_tensor_write(sel_got, 0, sgot, ((size_t)rows * TOP + 1u) * 4));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                const uint32_t top = visible < TOP ? visible : TOP;
                ds4_gpu_tensor *srow = ds4_gpu_tensor_view(scores, (uint64_t)t * n_comp * 4u,
                                                           (uint64_t)visible * 4u);
                ds4_gpu_tensor *drow = ds4_gpu_tensor_view(sel_ref, (uint64_t)t * TOP * 4u,
                                                           (uint64_t)top * 4u);
                CHECK(srow && drow && ds4_gpu_indexer_topk_tensor(drow, srow, visible, 1, top));
                ds4_gpu_tensor_free(srow); ds4_gpu_tensor_free(drow);
            }
            CHECK(ds4_gpu_end_commands());
            const bool one = first_visible >= 1024u ?
                ds4_gpu_dsv41_indexer_topk_batch(sel_got, scores, n_comp, rows, pos0, ratio) != 0 :
                ds4_gpu_indexer_topk_rows_tensor(sel_got, scores, n_comp, rows, TOP, pos0, ratio) != 0;
            if (!one) {
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t t = 0; t < rows; t++) {
                    const uint32_t visible = (pos0 + t + 1u) / ratio;
                    const uint32_t top = visible < TOP ? visible : TOP;
                    ds4_gpu_tensor *srow = ds4_gpu_tensor_view(scores, (uint64_t)t * n_comp * 4u,
                                                               (uint64_t)visible * 4u);
                    ds4_gpu_tensor *drow = ds4_gpu_tensor_view(sel_got, (uint64_t)t * TOP * 4u,
                                                               (uint64_t)top * 4u);
                    CHECK(srow && drow && ds4_gpu_indexer_topk_tensor(drow, srow, visible, 1, top));
                    ds4_gpu_tensor_free(srow); ds4_gpu_tensor_free(drow);
                }
                CHECK(ds4_gpu_end_commands());
            }
            CHECK(ds4_gpu_synchronize());
            CHECK(ds4_gpu_tensor_read(sel_ref, 0, sref, ((size_t)rows * TOP + 1u) * 4) &&
                  ds4_gpu_tensor_read(sel_got, 0, sgot, ((size_t)rows * TOP + 1u) * 4));
            CHECK(sgot[(size_t)rows * TOP] == poison);
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                const uint32_t top = visible < TOP ? visible : TOP;
                for (uint32_t k = 0; k < top; k++) {
                    if (sgot[(size_t)t * TOP + k] != sref[(size_t)t * TOP + k]) {
                        fprintf(stderr, "verify rows top-k ratio=%u rows=%u target=%u pattern=%u "
                                "row=%u rank=%u: %d against a row at a time %d\n", ratio, rows,
                                target, pattern, t, k, sgot[(size_t)t * TOP + k],
                                sref[(size_t)t * TOP + k]);
                        CHECK(0);
                    }
                    CHECK(sgot[(size_t)t * TOP + k] >= 0 &&
                          (uint32_t)sgot[(size_t)t * TOP + k] < visible);
                }
                for (uint32_t k = top; k < TOP; k++) CHECK(sgot[(size_t)t * TOP + k] == poison);
            }
            picks += rows;
        }
        for (uint32_t pattern = 0; pattern < 2; pattern++) {
            const uint32_t blocks = (n_comp + 7u) / 8u;
            const uint32_t top = blocks < 2048u ? blocks : 2048u;
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                for (uint32_t j = 0; j < n_comp; j++)
                    hscore[(size_t)t * n_comp + j] = j < visible ?
                        (pattern ? (float)((j * 5u + t) % 9u) - 4.0f : random_value()) : -INFINITY;
            }
            float *ba = ds4_gpu_tensor_contents(blocks_a);
            float *br = ds4_gpu_tensor_contents(blocks_r);
            float *ma = ds4_gpu_tensor_contents(mask2);
            float *mr = ds4_gpu_tensor_contents(mask3);
            for (size_t i = 0; i < (size_t)stride * MAX_ROWS; i++) ma[i] = mr[i] = 12345.0f;
            CHECK(ds4_gpu_tensor_write(scores, 0, hscore, (size_t)rows * n_comp * 4));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                const uint32_t bt = (visible + 7u) / 8u;
                const uint32_t tt = bt < 2048u ? bt : 2048u;
                ds4_gpu_tensor *srow = ds4_gpu_tensor_view(scores, (uint64_t)t * n_comp * 4u,
                                                           (uint64_t)visible * 4u);
                ds4_gpu_tensor *brow = ds4_gpu_tensor_view(blocks_r, (uint64_t)t * bt * 4u,
                                                           (uint64_t)bt * 4u);
                ds4_gpu_tensor *trow = ds4_gpu_tensor_view(bids_r, (uint64_t)t * tt * 4u,
                                                           (uint64_t)tt * 4u);
                ds4_gpu_tensor *mrow = ds4_gpu_tensor_view(mask3, (uint64_t)t * stride * 4u,
                                                           (uint64_t)bt * 4u);
                CHECK(srow && brow && trow && mrow &&
                      ds4_gpu_dsv41_candidate_blocks(brow, srow, visible, 1, pos0 + t, ratio) &&
                      ds4_gpu_indexer_topk_tensor(trow, brow, bt, 1, tt) &&
                      ds4_gpu_core_topk_mask_tensor(mrow, trow, bt, 1, tt));
                ds4_gpu_tensor_free(srow); ds4_gpu_tensor_free(brow);
                ds4_gpu_tensor_free(trow); ds4_gpu_tensor_free(mrow);
            }
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_dsv41_candidate_blocks(blocks_a, scores, n_comp, rows, pos0, ratio) &&
                  ds4_gpu_indexer_topk_tensor(bids_a, blocks_a, blocks, rows, top) &&
                  ds4_gpu_core_topk_mask_rows_tensor(mask2, bids_a, blocks, rows, top, stride));
            CHECK(ds4_gpu_synchronize());
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                const uint32_t bt = (visible + 7u) / 8u;
                for (uint32_t b = 0; b < bt; b++) {
                    if (memcmp(ba + (size_t)t * blocks + b, br + (size_t)t * bt + b, 4)) {
                        fprintf(stderr, "verify rows block score ratio=%u rows=%u target=%u "
                                "pattern=%u row=%u block=%u: %g against a row at a time %g\n", ratio,
                                rows, target, pattern, t, b, ba[(size_t)t * blocks + b],
                                br[(size_t)t * bt + b]);
                        CHECK(0);
                    }
                    if (memcmp(ma + (size_t)t * stride + b, mr + (size_t)t * stride + b, 4)) {
                        fprintf(stderr, "verify rows block mask ratio=%u rows=%u target=%u "
                                "pattern=%u row=%u block=%u: %g against a row at a time %g\n", ratio,
                                rows, target, pattern, t, b, ma[(size_t)t * stride + b],
                                mr[(size_t)t * stride + b]);
                        CHECK(0);
                    }
                }
                for (uint32_t b = blocks; b < stride; b++) CHECK(ma[(size_t)t * stride + b] == 12345.0f);
                for (uint32_t b = bt; b < stride; b++) CHECK(mr[(size_t)t * stride + b] == 12345.0f);
            }
            CHECK(ds4_gpu_tensor_write(scores, 0, hscore, (size_t)rows * n_comp * 4) &&
                  ds4_gpu_tensor_write(got, 0, hscore, (size_t)rows * n_comp * 4));
            CHECK(ds4_gpu_dsv41_candidate_filter_rows(scores, mask2, n_comp, rows, pos0, ratio, stride));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos0 + t + 1u) / ratio;
                const uint32_t bt = (visible + 7u) / 8u;
                ds4_gpu_tensor *srow = ds4_gpu_tensor_view(got, (uint64_t)t * n_comp * 4u,
                                                           (uint64_t)visible * 4u);
                ds4_gpu_tensor *mrow = ds4_gpu_tensor_view(mask3, (uint64_t)t * stride * 4u,
                                                           (uint64_t)bt * 4u);
                CHECK(srow && mrow &&
                      ds4_gpu_dsv41_candidate_filter(srow, mrow, visible, 1, pos0 + t, ratio));
                ds4_gpu_tensor_free(srow); ds4_gpu_tensor_free(mrow);
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            for (uint32_t t = 0; t < rows; t++) {
                if (memcmp(ds4_gpu_tensor_contents(scores) + (size_t)t * n_comp,
                           ds4_gpu_tensor_contents(got) + (size_t)t * n_comp,
                           (size_t)n_comp * 4)) {
                    fprintf(stderr, "verify rows filter ratio=%u rows=%u target=%u pattern=%u row=%u\n",
                            ratio, rows, target, pattern, t);
                    CHECK(0);
                }
            }
            chains++;
        }
    }
    CHECK(!ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, k32, 1024, 0, 1023, 1,
            DS4_GPU_INDEX_KEYS_F32, 1.0f / 64.0f, NULL, 0));
    CHECK(!ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, k32, 1024, 9, 1023, 1,
            DS4_GPU_INDEX_KEYS_F32, 1.0f / 64.0f, NULL, 0));
    CHECK(!ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, k32, 1024, 1, 1023, 1,
            DS4_GPU_INDEX_KEYS_F32, NAN, NULL, 0));
    CHECK(!ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, k32, 1024, 1, 1023, 0,
            DS4_GPU_INDEX_KEYS_F32, 1.0f / 64.0f, NULL, 0));
    CHECK(!ds4_gpu_core_indexer_score_rows_q_tensor(blocks_a, qt, wt, k32, MAX_TARGET, MAX_ROWS,
            39999, 1, DS4_GPU_INDEX_KEYS_F32, 1.0f / 64.0f, NULL, 0));
    CHECK(!ds4_gpu_core_indexer_score_rows_q_tensor(got, qt, wt, k32, 1024, 1, 1023, 1,
            DS4_GPU_INDEX_KEYS_F32, 1.0f / 64.0f, mask, 8));
    fprintf(stderr, "V4.1 verify rows: %llu scores bit for bit against a row at a time (%llu dropped by "
            "the mask), %llu 512-picks, %llu layer-20 block choices and filters, F32 and FP4 keys, "
            "ratio 1 and 2, rows 1..8, 1,023 to 40,000 compressed rows PASS\n",
            (unsigned long long)compared, (unsigned long long)dropped, (unsigned long long)picks,
            (unsigned long long)chains);
    ds4_gpu_tensor_free(k32); ds4_gpu_tensor_free(k4); ds4_gpu_tensor_free(qt);
    ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(mask); ds4_gpu_tensor_free(mask2);
    ds4_gpu_tensor_free(mask3); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(got);
    ds4_gpu_tensor_free(scores); ds4_gpu_tensor_free(sel_ref); ds4_gpu_tensor_free(sel_got);
    ds4_gpu_tensor_free(blocks_a); ds4_gpu_tensor_free(blocks_r); ds4_gpu_tensor_free(bids_a);
    ds4_gpu_tensor_free(bids_r);
    free(hscore); free(sref); free(sgot);
    return 1;
}

static int check_sparse_gather(void) {
    const uint32_t sizes[] = {1, 3, 511, 512, 513, 8193, 17017};
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); i++) {
        const uint32_t rows = sizes[i], selected = rows < 512 ? rows : 512;
        ds4_gpu_tensor *source = upload(NULL, (uint64_t)rows * 512 * 4);
        ds4_gpu_tensor *ids = upload(NULL, selected * 4);
        ds4_gpu_tensor *out = upload(NULL, (uint64_t)selected * 512 * 4);
        CHECK(source && ids && out);
        float *input = ds4_gpu_tensor_contents(source);
        int32_t *indices = ds4_gpu_tensor_contents(ids);
        for (uint32_t r = 0; r < rows; r++) for (uint32_t c = 0; c < 512; c++)
            input[(size_t)r * 512 + c] = (float)r + (float)c / 512.0f;
        for (uint32_t r = 0; r < selected; r++) indices[r] = (int32_t)(rows - 1u - r);
        CHECK(ds4_gpu_dsv41_gather_kv(out, source, DS4_GPU_COMP_KV_F32, ids, rows, selected));
        const float *result = ds4_gpu_tensor_contents(out);
        for (uint32_t r = 0; r < selected; r++)
            CHECK(!memcmp(result + r * 512, input + (size_t)indices[r] * 512, 512 * 4));
        CHECK(!ds4_gpu_dsv41_gather_kv(out, source, DS4_GPU_COMP_KV_F32, ids, rows + 1, selected));
        CHECK(!ds4_gpu_dsv41_gather_kv(out, source, DS4_GPU_COMP_KV_F32, ids, rows, selected + 1));
        ds4_gpu_tensor_free(source); ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(out);
    }
    fprintf(stderr, "V4.1 bounded sparse KV gather: exact\n");
    return 1;
}

static uint64_t check_attn_low_fp64(const char *tag, const float *got, uint64_t got_stride,
                                    const float *one_row, const float *x, const void *a,
                                    uint32_t rows, uint32_t group0, uint32_t groups,
                                    uint32_t group_dim, uint32_t rank,
                                    uint32_t total_groups, bool narrow) {
    typedef struct { uint16_t d; int8_t qs[32]; } block;
    const block *weights = a;
    uint64_t off = 0, checked = 0;
    for (uint32_t r = 0; r < rows; r++) {
        if (narrow ? !(r < 1u || r + 1u >= rows || r == rows / 2u)
                   : !(r < 2u || r + 2u >= rows || r % 257u == 0u)) continue;
        for (uint32_t g = 0; g < groups; g++) {
            const block *group = weights + (uint64_t)(group0 + g) * rank * (group_dim / 32);
            for (uint32_t o = 0; o < rank; o++) {
                const block *blk = group + (uint64_t)o * (group_dim / 32);
                double ref = 0.0, mag = 0.0;
                for (uint32_t b = 0; b < group_dim / 32; b++) {
                    _Float16 dh;
                    memcpy(&dh, &blk[b].d, sizeof(dh));
                    for (int j = 0; j < 32; j++) {
                        const double p = (double)dh * blk[b].qs[j] *
                            (double)x[((uint64_t)r * total_groups + group0 + g) * group_dim +
                                      b * 32 + j];
                        ref += p;
                        mag += fabs(p);
                    }
                }
                const float value = got[(uint64_t)r * got_stride + (uint64_t)g * rank + o];
                const float single =
                    one_row[((uint64_t)r * total_groups + group0 + g) * rank + o];
                checked++;
                if (!isfinite(value) || fabs((double)value - ref) > 1.0e-3 * mag + 1.0e-6) {
                    if (off++ < 3)
                        fprintf(stderr,
                                "ds4-test: %s row=%u group=%u rank=%u got %.9g "
                                "fp64 %.9g mag %.3g\n",
                                tag, r, group0 + g, o, value, ref, mag);
                }
                if (!isfinite(single) ||
                    fabs((double)single - ref) > 1.0e-3 * mag + 1.0e-6) {
                    if (off++ < 3)
                        fprintf(stderr,
                                "ds4-test: %s row=%u group=%u rank=%u one-row %.9g "
                                "fp64 %.9g mag %.3g\n",
                                tag, r, group0 + g, o, single, ref, mag);
                }
            }
        }
    }
    fprintf(stderr, "ds4-test: %s: %llu of %llu sampled values off fp64\n",
            tag, (unsigned long long)off, (unsigned long long)checked);
    return off;
}

static int check_attention_output(bool large) {
    enum { GROUP = 4096, RANK = 1024, GROUPS = 8, OUT = 5120 };
    const uint32_t ROWS = large ? 8192u : 513u;
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint64_t a_bytes = (uint64_t)GROUPS * RANK * GROUP / 32 * sizeof(q8_block);
    const uint64_t b_bytes = (uint64_t)OUT * GROUPS * RANK / 32 * sizeof(q8_block);
    const uint64_t xb = (uint64_t)ROWS * GROUPS * GROUP * 4;
    const uint64_t lb = (uint64_t)ROWS * GROUPS * RANK * 4, ob = (uint64_t)ROWS * OUT * 4;
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), a_bytes + b_bytes) == 0);
    q8_block *w = model;
    for (uint64_t i = 0; i < (a_bytes + b_bytes) / sizeof(*w); i++) {
        w[i].d = (uint16_t)(0x2000 | ((uint32_t)(random_value() * 1024.0) & 0x3ffu));
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int)(random_value() * 8192) % 8;
    }
    float *x = malloc(xb), *reference = malloc(ob), *reference_low = malloc(lb);
    CHECK(x && reference && reference_low);
    for (uint64_t i = 0; i < xb / 4; i++) x[i] = random_input();
    ds4_gpu_tensor *xt = upload(x, xb), *low = upload(NULL, lb), *out = upload(NULL, ob);
    CHECK(xt && low && out && ds4_gpu_set_model_map(model, a_bytes + b_bytes));
    CHECK(ds4_gpu_begin_commands());
    for (uint32_t r = 0; r < ROWS; r++) {
        ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, (uint64_t)r * GROUPS * GROUP * 4,
                                                GROUPS * GROUP * 4);
        ds4_gpu_tensor *lr = ds4_gpu_tensor_view(low, (uint64_t)r * GROUPS * RANK * 4,
                                                GROUPS * RANK * 4);
        ds4_gpu_tensor *yr = ds4_gpu_tensor_view(out, (uint64_t)r * OUT * 4, OUT * 4);
        CHECK(xr && lr && yr);
        CHECK(ds4_gpu_attention_output_low_q8_tensor(lr, model, a_bytes + b_bytes,
            0, GROUP, RANK, GROUPS, xr));
        CHECK(ds4_gpu_core_quantize(lr, GROUPS * RANK, 1, DS4_GPU_ACT_BF16));
        CHECK(ds4_gpu_matmul_q8_0_tensor(yr, model, a_bytes + b_bytes,
            a_bytes, GROUPS * RANK, OUT, lr, 1));
        ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(lr); ds4_gpu_tensor_free(yr);
    }
    CHECK(ds4_gpu_end_commands());
    CHECK(ds4_gpu_tensor_read(out, 0, reference, ob));
    CHECK(ds4_gpu_tensor_read(low, 0, reference_low, lb));
    const uint32_t K = GROUPS * RANK;
    float *anorm = malloc((size_t)ROWS * sizeof(float)), *bnorm = malloc((size_t)OUT * sizeof(float));
    CHECK(anorm && bnorm);
    for (uint32_t r = 0; r < ROWS; r++) {
        double ss = 0;
        for (uint32_t j = 0; j < K; j++) { const double v = reference_low[(uint64_t)r * K + j]; ss += v * v; }
        anorm[r] = (float)sqrt(ss);
    }
    const q8_block *bw = (const q8_block *)((const char *)model + a_bytes);
    for (uint32_t o = 0; o < OUT; o++) {
        double ss = 0;
        for (uint32_t b = 0; b < K / 32; b++) {
            const q8_block *blk = &bw[(uint64_t)o * (K / 32) + b];
            _Float16 dh; memcpy(&dh, &blk->d, sizeof(dh));
            for (int j = 0; j < 32; j++) { const double v = (double)dh * blk->qs[j]; ss += v * v; }
        }
        bnorm[o] = (float)sqrt(ss);
    }
    const uint32_t sizes[] = {31, 32, 63, 64, 65, 257, 512, 513, 8191, 8192};
    for (unsigned n = 0; n < sizeof(sizes) / sizeof(*sizes); n++) {
        const uint32_t rows = sizes[n];
        if (rows > ROWS) break;
        CHECK(ds4_gpu_tensor_fill_f32(out, NAN, ob / 4));
        CHECK(ds4_gpu_tensor_fill_f32(low, NAN, lb / 4));
        CHECK(ds4_gpu_dsv41_attention_output_batch(out, low, model, a_bytes + b_bytes,
            0, a_bytes, xt, rows));
        const float *got = ds4_gpu_tensor_contents(out);
        const float *got_low = ds4_gpu_tensor_contents(low);
        {
            char tag[96];
            uint64_t off = 0;
            snprintf(tag, sizeof(tag), "V4.1 low product rows=%u", rows);
            CHECK(check_attn_low_fp64(tag, got_low, GROUPS * RANK, reference_low, x,
                                      model, rows, 0, GROUPS, GROUP, RANK, GROUPS,
                                      false) == 0);
            for (uint64_t i = 0; i < (uint64_t)rows * GROUPS * RANK; i++)
                if (!isfinite(got_low[i])) off++;
            CHECK(off == 0);
        }
        for (uint64_t i = 0; i < (uint64_t)rows * OUT; i++) {
            const float tol = 2.0f * (float)K * 0x1p-24f * anorm[i / OUT] * bnorm[i % OUT] + 1e-6f;
            if (!isfinite(got[i]) || fabsf(got[i] - reference[i]) > tol)
                fprintf(stderr, "attention output rows=%u index=%llu actual=%.9g reference=%.9g bound=%.3g\n",
                    rows, (unsigned long long)i, got[i], reference[i], tol);
            CHECK(isfinite(got[i]) && fabsf(got[i] - reference[i]) <= tol);
        }
        if (rows < ROWS) CHECK(isnan(got[(uint64_t)rows * OUT]));
        fprintf(stderr, "V4.1 batched Q8 output, BF16 boundary, rows=%u: PASS\n", rows);
    }
    CHECK(!ds4_gpu_dsv41_attention_output_batch(out, low, model, a_bytes + b_bytes - 1,
        0, a_bytes, xt, ROWS));
    CHECK(!ds4_gpu_dsv41_attention_output_batch(out, low, model, a_bytes + b_bytes,
        0, a_bytes, xt, ROWS + 1));
    ds4_gpu_tensor *packed = upload(NULL, xb);
    ds4_gpu_tensor *partial[2] = {upload(NULL, ob), upload(NULL, ob)};
    CHECK(packed && partial[0] && partial[1]);
    const uint32_t tp_sizes[] = {1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 512, 513};
    const uint32_t firsts[] = {4, 5, 3, 6, 2, 7, 1};
    float *tp_w_norm[2] = {malloc((size_t)OUT * sizeof(float)),
                           malloc((size_t)OUT * sizeof(float))};
    CHECK(tp_w_norm[0] && tp_w_norm[1]);
    for (size_t f = 0; f < sizeof(firsts) / sizeof(*firsts); f++) {
        const uint32_t g0[2] = {0, firsts[f]}, gn[2] = {firsts[f], GROUPS - firsts[f]};
        const uint32_t low_n[2] = {gn[0] * RANK, gn[1] * RANK};
        for (uint32_t rank = 0; rank < 2; rank++) {
            const q8_block *bw = (const q8_block *)((const char *)model + a_bytes) +
                (size_t)g0[rank] * RANK / 32;
            for (uint32_t o = 0; o < OUT; o++) {
                const q8_block *blk = bw + (size_t)o * (K / 32);
                double ss = 0;
                for (uint32_t b = 0; b < low_n[rank] / 32; b++) {
                    _Float16 dh;
                    memcpy(&dh, &blk[b].d, sizeof(dh));
                    for (int j = 0; j < 32; j++) {
                        const double v = (double)dh * blk[b].qs[j];
                        ss += v * v;
                    }
                }
                tp_w_norm[rank][o] = (float)sqrt(ss);
            }
        }
        for (size_t n = 0; n < sizeof(tp_sizes) / sizeof(*tp_sizes); n++) {
            const uint32_t rows = tp_sizes[n];
            double *tp_delta[2] = {malloc((size_t)rows * sizeof(double)),
                                   malloc((size_t)rows * sizeof(double))};
            CHECK(tp_delta[0] && tp_delta[1]);
            for (uint32_t rank = 0; rank < 2; rank++) {
                const uint32_t q_n = gn[rank] * GROUP, q_off = g0[rank] * GROUP;
                const uint32_t low_off = g0[rank] * RANK;
                float *px = ds4_gpu_tensor_contents(packed);
                for (uint32_t t = 0; t < rows; t++)
                    memcpy(px + (size_t)t * q_n, x + (size_t)t * GROUPS * GROUP + q_off,
                           q_n * sizeof(float));
                CHECK(ds4_gpu_tensor_fill_f32(partial[rank], NAN, ob / 4));
                CHECK(ds4_gpu_tensor_fill_f32(low, NAN, lb / 4));
                CHECK(ds4_gpu_dsv41_attention_output_tp_batch(partial[rank], low,
                    model, a_bytes + b_bytes, 0, a_bytes, packed, rows, g0[rank], gn[rank]));
                const float *got_low = ds4_gpu_tensor_contents(low);
                const float *got = ds4_gpu_tensor_contents(partial[rank]);
                {
                    char tag[128];
                    uint64_t off = 0;
                    snprintf(tag, sizeof(tag), "V4.1 TP low rows=%u groups %u+%u rank=%u",
                             rows, gn[0], gn[1], rank);
                    CHECK(check_attn_low_fp64(tag, got_low, low_n[rank], reference_low, x,
                                              model, rows, g0[rank], gn[rank], GROUP, RANK,
                                              GROUPS, true) == 0);
                    for (uint64_t i = 0; i < (uint64_t)rows * low_n[rank]; i++)
                        if (!isfinite(got_low[i])) off++;
                    CHECK(off == 0);
                }
                for (uint32_t t = 0; t < rows; t++) {
                    double ss = 0.0, parted = 0.0;
                    for (uint32_t k = 0; k < low_n[rank]; k++) {
                        const double v = got_low[(size_t)t * low_n[rank] + k];
                        const double d = v -
                            reference_low[(size_t)t * GROUPS * RANK + low_off + k];
                        ss += v * v;
                        parted += d * d;
                    }
                    const double low_norm = sqrt(ss);
                    tp_delta[rank][t] = sqrt(parted);
                    const uint32_t columns[] = {0, 1, 31, 64, 997, 4095, OUT - 1};
                    for (size_t c = 0; c < sizeof(columns) / sizeof(*columns); c++) {
                        const uint32_t col = columns[c];
                        const q8_block *bw = (const q8_block *)((const char *)model + a_bytes) +
                            (size_t)col * GROUPS * RANK / 32 + low_off / 32;
                        double sum = 0;
                        for (uint32_t k = 0; k < low_n[rank]; k++) {
                            _Float16 dh;
                            memcpy(&dh, &bw[k / 32].d, sizeof(dh));
                            sum += (double)dh * bw[k / 32].qs[k % 32] *
                                got_low[(size_t)t * low_n[rank] + k];
                        }
                        const double tol = 2.0 * low_n[rank] * 0x1p-24 * low_norm *
                            tp_w_norm[rank][col] + 1e-6;
                        if (!isfinite(got[(size_t)t * OUT + col]) ||
                            fabs((double)got[(size_t)t * OUT + col] - sum) > tol)
                            fprintf(stderr,
                                    "TP output groups %u+%u rank=%u rows=%u row=%u col=%u "
                                    "actual=%.9g oracle=%.9g bound=%.3g\n",
                                    gn[0], gn[1], rank, rows, t, col,
                                    got[(size_t)t * OUT + col], sum, tol);
                        CHECK(isfinite(got[(size_t)t * OUT + col]) &&
                            fabs((double)got[(size_t)t * OUT + col] - sum) <= tol);
                    }
                }
                const uint32_t guard = rows >= 256u ? (rows + 63u) / 64u * 64u : rows;
                if (guard < ROWS) {
                    CHECK(isnan(got_low[(size_t)guard * low_n[rank]]));
                    CHECK(isnan(got[(size_t)guard * OUT]));
                }
            }
            const float *a = ds4_gpu_tensor_contents(partial[0]);
            const float *b = ds4_gpu_tensor_contents(partial[1]);
            for (size_t i = 0; i < (size_t)rows * OUT; i++) {
                const double tol = 2.0 * K * 0x1p-24 * anorm[i / OUT] * bnorm[i % OUT] +
                    (tp_delta[0][i / OUT] + tp_delta[1][i / OUT]) * bnorm[i % OUT] + 1e-6;
                if (!isfinite(a[i]) || !isfinite(b[i]) ||
                    fabs((double)a[i] + b[i] - reference[i]) > tol)
                    fprintf(stderr,
                            "TP sum rows=%u index=%llu a=%.9g b=%.9g reference=%.9g "
                            "bound=%.3g\n",
                            rows, (unsigned long long)i, a[i], b[i], reference[i], tol);
                CHECK(isfinite(a[i]) && isfinite(b[i]) &&
                    fabs((double)a[i] + b[i] - reference[i]) <= tol);
            }
            free(tp_delta[0]);
            free(tp_delta[1]);
        }
        fprintf(stderr, "V4.1 TP Q8 output, groups %u+%u, both ranks, BF16 and double oracle: PASS\n",
                gn[0], gn[1]);
    }
    CHECK(!ds4_gpu_dsv41_attention_output_tp_batch(out, low, model, a_bytes + b_bytes,
        0, a_bytes, packed, 1, 6, 3));
    CHECK(!ds4_gpu_dsv41_attention_output_tp_batch(out, low, model, a_bytes + b_bytes,
        0, a_bytes, packed, 1, 0, 0));
    CHECK(!ds4_gpu_dsv41_attention_output_tp_batch(out, low, model, a_bytes + b_bytes - 1,
        0, a_bytes, packed, 1, 4, 4));
    CHECK(!ds4_gpu_dsv41_attention_output_tp_batch(out, low, model, a_bytes + b_bytes,
        0, a_bytes, packed, ROWS + 1, 0, 4));
    ds4_gpu_tensor_free(partial[0]); ds4_gpu_tensor_free(partial[1]); ds4_gpu_tensor_free(packed);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(low); ds4_gpu_tensor_free(out);
    ds4_gpu_cleanup();
    free(x); free(reference); free(reference_low); free(anorm); free(bnorm); free(model);
    return 1;
}

static int check_indexer_batch(void) {
    enum { KEYS = 1025, ROWS = 33, HEADS = 32, DIM = 128 };
    ds4_gpu_tensor *qt = upload(NULL, (size_t)ROWS * HEADS * DIM * sizeof(float));
    ds4_gpu_tensor *kt = upload(NULL, (size_t)KEYS * DIM * sizeof(float));
    ds4_gpu_tensor *kp = upload(NULL, (size_t)KEYS * DS4_GPU_FP4_E8M0_ROW128_BYTES);
    ds4_gpu_tensor *wt = upload(NULL, (size_t)ROWS * HEADS * sizeof(float));
    ds4_gpu_tensor *st = upload(NULL, (size_t)(ROWS * KEYS + 1) * sizeof(float));
    const uint64_t packed_bytes = ds4_gpu_dsv41_indexer_packed_bytes(KEYS, ROWS);
    ds4_gpu_tensor *pt = upload(NULL, (size_t)packed_bytes + 4);
    ds4_gpu_tensor *pt32 = upload(NULL, (size_t)packed_bytes);
    float *packed_scores = malloc((size_t)ROWS * KEYS * sizeof(float));
    CHECK(qt && kt && kp && wt && st && pt && pt32 && packed_scores);
#ifndef __APPLE__
    ds4_gpu_tensor *reference = upload(NULL, (size_t)KEYS * sizeof(float));
    CHECK(reference);
#endif
    float *q = ds4_gpu_tensor_contents(qt), *k = ds4_gpu_tensor_contents(kt);
    float *w = ds4_gpu_tensor_contents(wt), *s = ds4_gpu_tensor_contents(st);
    CHECK(q && k && w && s);
    const bool packed_available = ds4_gpu_dsv41_tensor_ops_available();
    for (uint32_t range = 0; range < 3; range++) {
        for (size_t i = 0; i < (size_t)ROWS * HEADS * DIM; i++)
            q[i] = ldexpf(random_value(), range ? (int)((i / 32) % 41) - 20 : 0);
        for (size_t i = 0; i < (size_t)KEYS * DIM; i++)
            k[i] = ldexpf(random_value(), range ? (int)((i / 32) % 41) - 20 : 0);
        for (size_t i = 0; i < (size_t)ROWS * HEADS; i++) w[i] = bf16(random_value());
        CHECK(ds4_gpu_core_quantize(qt, DIM, ROWS * HEADS, DS4_GPU_ACT_FP4_E8M0));
        CHECK(ds4_gpu_core_quantize_pack(kt, DIM, KEYS, DS4_GPU_ACT_FP4_E8M0, kp, 0));
        CHECK(ds4_gpu_core_quantize(kt, DIM, KEYS, DS4_GPU_ACT_FP4_E8M0));
        CHECK(ds4_gpu_synchronize());
        if (range == 2) q[0] = 1.0001f;
        uint32_t *packed_guard = (uint32_t *)((char *)ds4_gpu_tensor_contents(pt) + packed_bytes);
        *packed_guard = 0xabcdef01;
        if (packed_available) {
            CHECK(ds4_gpu_dsv41_indexer_pack(pt, qt, kp, DS4_GPU_INDEX_KEYS_FP4_E8M0, KEYS, ROWS));
            CHECK(ds4_gpu_dsv41_indexer_pack(pt32, qt, kt, DS4_GPU_INDEX_KEYS_F32, KEYS, ROWS));
            CHECK(ds4_gpu_synchronize());
            CHECK(!memcmp(ds4_gpu_tensor_contents(pt), ds4_gpu_tensor_contents(pt32), packed_bytes));
            const uint32_t tiles = (KEYS + 63u) / 64u;
            const size_t flags_bytes = (((size_t)ROWS + tiles) * 4u + 255u) & ~(size_t)255u;
            const uint32_t *flags = (const uint32_t *)ds4_gpu_tensor_contents(pt);
            const uint16_t *keys16 = (const uint16_t *)((const char *)ds4_gpu_tensor_contents(pt) + flags_bytes +
                                                        (size_t)ROWS * HEADS * DIM * 2u);
            for (uint32_t t = 0; t < tiles; t++) CHECK(flags[ROWS + t] == 1u);
            for (size_t i = 0; i < (size_t)tiles * 64u * DIM; i++) {
                uint32_t bits = 0;
                if (i < (size_t)KEYS * DIM) memcpy(&bits, &k[i], 4);
                CHECK(keys16[i] == (uint16_t)(bits >> 16));
                CHECK(i >= (size_t)KEYS * DIM || (bits & 0xffffu) == 0u);
            }
        }
        CHECK(*packed_guard == 0xabcdef01);
        const uint32_t counts[] = {1, 7, 8, 9, 31, 32, 33};
        for (uint32_t ratio = 1; ratio <= 2; ratio++) {
            for (uint32_t early = 0; early <= 1; early++) {
                for (size_t ci = 0; ci < sizeof(counts) / sizeof(*counts); ci++) {
                    const uint32_t rows = counts[ci];
                    const uint32_t start = early ? 0 : KEYS * ratio - rows;
                    for (uint32_t mode = 0; mode < (packed_available ? 3u : 1u); mode++) {
                        const uint32_t offset = mode == 2 && rows < ROWS ? 1u : 0u;
                        ds4_gpu_tensor *qv = ds4_gpu_tensor_view(qt, (uint64_t)offset * HEADS * DIM * 4u,
                            (uint64_t)rows * HEADS * DIM * 4u);
                        ds4_gpu_tensor *wv = ds4_gpu_tensor_view(wt, (uint64_t)offset * HEADS * 4u,
                            (uint64_t)rows * HEADS * 4u);
                        CHECK(qv && wv);
                        for (uint32_t form = 0; form < 2; form++) {
                            const uint32_t kf = form ? DS4_GPU_INDEX_KEYS_F32 : DS4_GPU_INDEX_KEYS_FP4_E8M0;
                            s[(size_t)rows * KEYS] = 12345;
                            CHECK(mode ? ds4_gpu_dsv41_indexer_scores_packed(st, qv, wv, form ? kt : kp, kf,
                                form ? pt32 : pt, KEYS, rows, start, ratio, ROWS, offset) :
                                ds4_gpu_dsv41_indexer_scores_batch(st, qv, wv, form ? kt : kp, kf,
                                    KEYS, rows, start, ratio));
                            CHECK(ds4_gpu_synchronize());
                            if (!form) memcpy(packed_scores, s, (size_t)rows * KEYS * sizeof(float));
                            else CHECK(!memcmp(packed_scores, s, (size_t)rows * KEYS * sizeof(float)));
                        }
                        ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(wv);
                        CHECK(s[(size_t)rows * KEYS] == 12345);
                        CHECK(*packed_guard == 0xabcdef01);
#ifndef __APPLE__
                        ds4_gpu_set_quality(true);
                        for (uint32_t t = 0; t < rows; t++) {
                            const uint32_t visible = (start + t + 1u) / ratio;
                            if (!visible) continue;
                            ds4_gpu_tensor *qr = ds4_gpu_tensor_view(qt,
                                (uint64_t)t * HEADS * DIM * 4u, HEADS * DIM * 4u);
                            ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wt,
                                (uint64_t)t * HEADS * 4u, HEADS * 4u);
                            CHECK(qr && wr && ds4_gpu_core_indexer_score_one_tensor(
                                reference, qr, wr, kt, visible, HEADS, DIM, 1.0f / 64.0f, false));
                            CHECK(ds4_gpu_synchronize());
                            CHECK(!memcmp(s + (size_t)t * KEYS,
                                ds4_gpu_tensor_contents(reference), visible * sizeof(float)));
                            ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(wr);
                        }
                        ds4_gpu_set_quality(false);
#endif
                        double worst = 0;
                        for (uint32_t t = 0; t < rows; t++) {
                            const uint32_t visible = (start + t + 1u) / ratio;
                            for (uint32_t j = 0; j < KEYS; j++) {
                                const float actual = s[(size_t)t * KEYS + j];
                                if (j >= visible) { CHECK(actual == -INFINITY); continue; }
                                double expected = 0, magnitude = 0;
                                for (uint32_t h = 0; h < HEADS; h++) {
                                    double dot = 0;
                                    for (uint32_t d = 0; d < DIM; d++)
                                        dot += (double)q[((size_t)(t + offset) * HEADS + h) * DIM + d] *
                                               k[(size_t)j * DIM + d];
                                    const double term = fmax(dot / 64.0, 0) * w[(t + offset) * HEADS + h];
                                    expected += term;
                                    magnitude += fabs(term);
                                }
                                CHECK(isfinite(actual));
                                const double error = fabs(actual - expected) / fmax(magnitude, 1);
                                worst = fmax(worst, error);
                                CHECK(error < 0.00001);
                            }
                        }
                        fprintf(stderr, "V4.1 index scores mode=%u range=%u ratio=%u start=%u rows=%u error=%.9g\n",
                                mode, range, ratio, start, rows, worst);
                    }
                }
            }
        }
    }
    const uint32_t KF = DS4_GPU_INDEX_KEYS_FP4_E8M0;
    CHECK(!ds4_gpu_dsv41_indexer_scores_batch(st, qt, wt, kp, KF, KEYS, ROWS, 0, 0));
    CHECK(!ds4_gpu_dsv41_indexer_scores_batch(st, qt, wt, kp, KF, KEYS, ROWS, 0, 4));
    CHECK(!ds4_gpu_dsv41_indexer_scores_batch(st, qt, wt, kp, KF, KEYS, ROWS, UINT32_MAX, 1));
    CHECK(!ds4_gpu_dsv41_indexer_scores_batch(st, qt, wt, kp, KF, KEYS, ROWS + 1, 0, 1));
    CHECK(!ds4_gpu_dsv41_indexer_scores_batch(st, qt, wt, kp, KF, KEYS, ROWS, KEYS, 1));
    CHECK(!ds4_gpu_dsv41_indexer_pack(st, qt, kp, KF, KEYS, ROWS));
    CHECK(!ds4_gpu_dsv41_indexer_pack(pt, qt, kp, KF, KEYS, ROWS + 1));
    CHECK(!ds4_gpu_dsv41_indexer_pack(pt, qt, kp, 7, KEYS, ROWS));
    CHECK(!ds4_gpu_dsv41_indexer_pack(pt, qt, kp, DS4_GPU_INDEX_KEYS_F32, KEYS, ROWS));
    CHECK(!ds4_gpu_dsv41_indexer_scores_packed(st, qt, wt, kp, KF, pt,
        KEYS, ROWS, 0, 0, ROWS, 0));
    CHECK(!ds4_gpu_dsv41_indexer_scores_packed(st, qt, wt, kp, KF, pt,
        KEYS, ROWS, 0, 1, ROWS, 1));
    CHECK(!ds4_gpu_dsv41_indexer_scores_packed(st, qt, wt, kp, KF, pt,
        KEYS, ROWS, 0, 1, UINT32_MAX, 0));
    CHECK(!ds4_gpu_dsv41_indexer_scores_packed(st, qt, wt, kp, KF, st,
        KEYS, ROWS, 0, 1, ROWS, 0));
    ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(pt32); free(packed_scores);
#ifndef __APPLE__
    ds4_gpu_tensor_free(reference);
#endif
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(kp); ds4_gpu_tensor_free(qt);
    fprintf(stderr, "V4.1 causal batched index scores: double-precision oracle, and the packed keys' scores "
            "the f32 keys' (main's kernels) bit for bit, every mode: PASS\n");
    return 1;
}

static double monotonic_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static int check_embedding(void) {
    enum { VOCAB = 19, WIDTH = 5120, HC = 4, ROWS = 257 };
    const size_t row_bytes = WIDTH * HC * sizeof(float);
    const size_t weight_bytes = VOCAB * WIDTH * sizeof(uint16_t);
    uint16_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), weight_bytes) == 0);
    for (unsigned i = 0; i < VOCAB * WIDTH; i++)
        model[i] = (uint16_t)(0x2000u | (i % 1024u) | ((i & 1u) ? 0x8000u : 0));
    int32_t ids[ROWS];
    for (unsigned i = 0; i < ROWS; i++) ids[i] = (int32_t)((i * 7u) % VOCAB);
    CHECK(ds4_gpu_set_model_map(model, weight_bytes));
    ds4_gpu_tensor *tokens = upload(ids, sizeof(ids));
    ds4_gpu_tensor *out = upload(NULL, ROWS * row_bytes + sizeof(float));
    ds4_gpu_tensor *ref = upload(NULL, VOCAB * row_bytes);
    CHECK(tokens && out && ref);
    for (unsigned token = 0; token < VOCAB; token++) {
        ds4_gpu_tensor *row = ds4_gpu_tensor_view(ref, token * row_bytes, row_bytes);
        CHECK(row && ds4_gpu_embed_token_hc_tensor(row, model, weight_bytes, 0,
                                                   VOCAB, token, WIDTH, HC));
        ds4_gpu_tensor_free(row);
    }
    const unsigned counts[] = {1, 7, 127, 128, ROWS};
    const float marker = 12345;
    float *actual = malloc(ROWS * row_bytes + sizeof(float));
    float *expected = malloc(VOCAB * row_bytes);
    CHECK(actual && expected && ds4_gpu_tensor_read(ref, 0, expected, VOCAB * row_bytes));
    for (unsigned i = 0; i < sizeof(counts) / sizeof(*counts); i++) {
        const unsigned rows = counts[i];
        CHECK(ds4_gpu_tensor_write(out, rows * row_bytes, &marker, sizeof(marker)));
        CHECK(ds4_gpu_embed_tokens_hc_tensor(out, tokens, model, weight_bytes, 0,
                                             VOCAB, rows, WIDTH, HC));
        CHECK(ds4_gpu_tensor_read(out, 0, actual, rows * row_bytes + sizeof(float)));
        CHECK(actual[rows * WIDTH * HC] == marker);
        for (unsigned row = 0; row < rows; row++) {
            CHECK(!memcmp(actual + row * WIDTH * HC, expected + ids[row] * WIDTH * HC, row_bytes));
            for (unsigned hc = 0; hc < HC; hc++) for (unsigned d = 0; d < WIDTH; d++) {
                const unsigned w = (unsigned)ids[row] * WIDTH + d;
                const float value = (1.0f + (w % 1024u) / 1024.0f) / 128.0f * ((w & 1u) ? -1 : 1);
                CHECK(actual[(row * HC + hc) * WIDTH + d] == value);
            }
        }
        fprintf(stderr, "V4.1 batched embedding rows=%u: exact scalar and independent oracle PASS\n", rows);
    }
    free(expected); free(actual);
    ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(tokens);
    ds4_gpu_cleanup(); free(model);
    CHECK(ds4_gpu_init());
    return 1;
}

static float half_bits_value(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 31u, man = h & 1023u;
    if (exp == 31u) {
        const uint32_t bits = sign | 0x7f800000u | (man << 13);
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
    const float magnitude = exp ? ldexpf(1.0f + man / 1024.0f, (int)exp - 15) : ldexpf(man / 1024.0f, -14);
    return sign ? -magnitude : magnitude;
}

static int check_embedding_rows(void) {
    enum { VOCAB = 129280, WIDTH = 5120, HC = 4, MAX_ROWS = 8192 };
    const uint32_t counts[] = {1, 2, 3, 4, 5, 7, 8, 127, 128, 1644, 1669, 2047, 2048, 4095, 4096, 8191, MAX_ROWS};
    const uint32_t poison = 0x7fc0deadu;
    const uint64_t hc_row = (uint64_t)WIDTH * HC * sizeof(float), embd_row = (uint64_t)WIDTH * sizeof(float);
    const uint64_t weight_bytes = (uint64_t)VOCAB * WIDTH * sizeof(uint16_t);
    uint16_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), weight_bytes) == 0);
    uint32_t h = 2166136261u;
    for (uint64_t i = 0; i < (uint64_t)VOCAB * WIDTH; i++) {
        h ^= (uint32_t)i; h *= 16777619u; h ^= h >> 15;
        model[i] = (uint16_t)h;
    }
    int32_t *ids = malloc(MAX_ROWS * sizeof(int32_t));
    CHECK(ids);
    for (uint32_t i = 0; i < MAX_ROWS; i++) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        ids[i] = i % 97u == 0 ? VOCAB - 1 : i % 89u == 0 ? 0 : i % 13u == 5u ? ids[i - 1] : (int32_t)(seed % VOCAB);
    }
    CHECK(ds4_gpu_set_model_map(model, weight_bytes));
    ds4_gpu_tensor *tokens = upload(ids, MAX_ROWS * sizeof(int32_t));
    ds4_gpu_tensor *ref = upload(NULL, MAX_ROWS * hc_row + sizeof(float));
    ds4_gpu_tensor *out = upload(NULL, MAX_ROWS * hc_row + sizeof(float));
    ds4_gpu_tensor *scratch = upload(NULL, (MAX_ROWS + 1u) * embd_row + sizeof(float));
    float *poison_hc = malloc(MAX_ROWS * hc_row + sizeof(float));
    float *poison_rows = malloc((MAX_ROWS + 1u) * embd_row + sizeof(float));
    CHECK(tokens && ref && out && scratch && poison_hc && poison_rows);
    for (uint64_t i = 0; i < MAX_ROWS * (hc_row / 4u) + 1u; i++) memcpy(&poison_hc[i], &poison, 4);
    for (uint64_t i = 0; i < (MAX_ROWS + 1u) * (embd_row / 4u) + 1u; i++) memcpy(&poison_rows[i], &poison, 4);
    for (uint32_t c = 0; c < sizeof(counts) / sizeof(*counts); c++) {
        const uint32_t n = counts[c];
        const uint64_t out_bytes = n * hc_row, rows_bytes = n * embd_row;
        CHECK(ds4_gpu_tensor_write(ref, 0, poison_hc, out_bytes + sizeof(float)));
        CHECK(ds4_gpu_tensor_write(out, 0, poison_hc, out_bytes + sizeof(float)));
        CHECK(ds4_gpu_tensor_write(scratch, 0, poison_rows, embd_row + rows_bytes + sizeof(float)));
        ds4_gpu_tensor *view = ds4_gpu_tensor_view(scratch, embd_row, rows_bytes);
        ds4_gpu_tensor *short_view = ds4_gpu_tensor_view(scratch, embd_row, rows_bytes - sizeof(float));
        CHECK(view && short_view);
        CHECK(!ds4_gpu_embed_tokens_hc_rows_tensor(out, short_view, tokens, model, weight_bytes, 0,
                                                   VOCAB, n, WIDTH, HC));
        double t0 = monotonic_seconds();
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t t = 0; t < n; t++) {
            ds4_gpu_tensor *row = ds4_gpu_tensor_view(ref, t * hc_row, hc_row);
            CHECK(row && ds4_gpu_embed_token_hc_tensor(row, model, weight_bytes, 0, VOCAB,
                                                       (uint32_t)ids[t], WIDTH, HC));
            ds4_gpu_tensor_free(row);
        }
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        const double per_row = monotonic_seconds() - t0;
        t0 = monotonic_seconds();
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_embed_tokens_hc_rows_tensor(out, view, tokens, model, weight_bytes, 0,
                                                  VOCAB, n, WIDTH, HC));
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        const double batched = monotonic_seconds() - t0;
        float *want = malloc(out_bytes + sizeof(float)), *got = malloc(out_bytes + sizeof(float));
        float *gathered = malloc(embd_row + rows_bytes + sizeof(float));
        CHECK(want && got && gathered);
        CHECK(ds4_gpu_tensor_read(ref, 0, want, out_bytes + sizeof(float)));
        CHECK(ds4_gpu_tensor_read(out, 0, got, out_bytes + sizeof(float)));
        CHECK(ds4_gpu_tensor_read(scratch, 0, gathered, embd_row + rows_bytes + sizeof(float)));
        for (uint64_t i = 0; i < out_bytes / 4u; i++) {
            uint32_t a, b;
            memcpy(&a, &want[i], 4); memcpy(&b, &got[i], 4);
            if (a != b) {
                fprintf(stderr, "FAIL V4.1 embed rows=%u: float %llu (row %llu) 0x%08x, a row at a time 0x%08x\n",
                        n, (unsigned long long)i, (unsigned long long)(i / (hc_row / 4u)), b, a);
                return 0;
            }
            const uint16_t w = model[(uint64_t)ids[i / (hc_row / 4u)] * WIDTH + i % WIDTH];
            const float v = half_bits_value(w);
            CHECK(isnan(v) ? isnan(got[i]) : !memcmp(&got[i], &v, 4));
        }
        CHECK(!memcmp(&got[out_bytes / 4u], &poison, 4) && !memcmp(&want[out_bytes / 4u], &poison, 4));
        for (uint64_t i = 0; i < embd_row / 4u; i++) CHECK(!memcmp(&gathered[i], &poison, 4));
        CHECK(!memcmp(&gathered[(embd_row + rows_bytes) / 4u], &poison, 4));
        free(want); free(got); free(gathered);
        ds4_gpu_tensor_free(view); ds4_gpu_tensor_free(short_view);
        fprintf(stderr, "V4.1 embed rows=%u: one gather equals a row at a time bit for bit, guards and "
                "refusal held (a row at a time %.2f ms, one gather %.2f ms)\n", n, per_row * 1e3, batched * 1e3);
    }
    free(poison_rows); free(poison_hc); free(ids);
    ds4_gpu_tensor_free(scratch); ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(tokens);
    ds4_gpu_cleanup(); free(model);
    CHECK(ds4_gpu_init());
    return 1;
}

static float topk_rows_score(uint32_t row, uint32_t i) {
    switch (row % 8u) {
    case 0: return random_value();
    case 1: return (float)(i % 7u);
    case 2: return 1.0f;
    case 3: return (i & 1u) ? -0.0f : 0.0f;
    case 4: return i % 50u == 3u ? random_value() : -INFINITY;
    case 5: return i % 11u == 0u ? NAN : random_value();
    case 6: return ldexpf((float)(i % 13u), -140);
    default: return i % 5u == 0u ? INFINITY : i % 5u == 1u ? -INFINITY : (float)(i % 3u);
    }
}

static int check_topk_rows(void) {
    enum { TOP = 512, BATCH = 32 };
    const struct { uint32_t start, count, ratio; } sweeps[] = {
        {0, 2048, 2}, {0, 1669, 2}, {127, 2048, 2}, {0, 4096, 4}, {2048, 2048, 4}, {0, 1024, 1}, {300, 1000, 1}, {2040, 64, 2},
    };
    const int32_t poison = 0x7fc0dead;
    double per_row = 0, one = 0;
    uint32_t batches = 0;
    for (uint32_t s = 0; s < sizeof(sweeps) / sizeof(*sweeps); s++) {
        const uint32_t start = sweeps[s].start, count = sweeps[s].count, ratio = sweeps[s].ratio;
        const uint32_t n_comp = (start + count) / ratio;
        float *scores = malloc((size_t)BATCH * n_comp * sizeof(float));
        int32_t *want = malloc((BATCH * TOP + 1) * sizeof(int32_t)), *got = malloc((BATCH * TOP + 1) * sizeof(int32_t));
        CHECK(scores && want && got);
        ds4_gpu_tensor *st = upload(NULL, (size_t)BATCH * n_comp * sizeof(float));
        ds4_gpu_tensor *ref = upload(NULL, (BATCH * TOP + 1) * sizeof(int32_t));
        ds4_gpu_tensor *out = upload(NULL, (BATCH * TOP + 1) * sizeof(int32_t));
        CHECK(st && ref && out);
        for (uint32_t off = 0; off < count && (start + off + 1u) / ratio < 1024u; off += BATCH) {
            const uint32_t rows = count - off < BATCH ? count - off : BATCH, pos = start + off;
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos + t + 1u) / ratio;
                for (uint32_t i = 0; i < n_comp; i++)
                    scores[(size_t)t * n_comp + i] = i < visible ? topk_rows_score(pos + t + s, i) : 1.0e30f;
            }
            for (uint32_t i = 0; i < BATCH * TOP + 1; i++) want[i] = got[i] = poison;
            CHECK(ds4_gpu_tensor_write(st, 0, scores, (size_t)rows * n_comp * sizeof(float)));
            CHECK(ds4_gpu_tensor_write(ref, 0, want, (rows * TOP + 1) * sizeof(int32_t)));
            CHECK(ds4_gpu_tensor_write(out, 0, got, (rows * TOP + 1) * sizeof(int32_t)));
            const uint32_t widest = (pos + rows) / ratio < n_comp ? (pos + rows) / ratio : n_comp;
            double t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos + t + 1u) / ratio;
                if (!visible) continue;
                ds4_gpu_tensor *srow = ds4_gpu_tensor_view(st, (uint64_t)t * n_comp * sizeof(float),
                                                           (uint64_t)n_comp * sizeof(float));
                ds4_gpu_tensor *drow = ds4_gpu_tensor_view(ref, (uint64_t)t * TOP * sizeof(int32_t),
                                                           TOP * sizeof(int32_t));
                CHECK(srow && drow && ds4_gpu_indexer_topk_tensor(drow, srow, visible, 1,
                                                                  visible < TOP ? visible : TOP));
                ds4_gpu_tensor_free(srow); ds4_gpu_tensor_free(drow);
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            per_row += monotonic_seconds() - t0;
            t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            const int took = ds4_gpu_indexer_topk_rows_tensor(out, st, n_comp, rows, TOP, pos, ratio);
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            one += monotonic_seconds() - t0;
            CHECK(ds4_gpu_tensor_read(ref, 0, want, (rows * TOP + 1) * sizeof(int32_t)));
            CHECK(ds4_gpu_tensor_read(out, 0, got, (rows * TOP + 1) * sizeof(int32_t)));
            if (widest > 1024u) {
                CHECK(!took);
                for (uint32_t i = 0; i < rows * TOP + 1; i++) CHECK(got[i] == poison);
                continue;
            }
            CHECK(took);
            for (uint32_t i = 0; i < rows * TOP + 1; i++) {
                if (want[i] != got[i]) {
                    fprintf(stderr, "FAIL V4.1 top-k rows: start %u ratio %u row %u place %u: %d, a row at a "
                            "time %d\n", pos, ratio, i / TOP, i % TOP, got[i], want[i]);
                    return 0;
                }
            }
            for (uint32_t t = 0; t < rows; t++) {
                const uint32_t visible = (pos + t + 1u) / ratio, top = visible < TOP ? visible : TOP;
                for (uint32_t i = 0; i < TOP; i++)
                    CHECK(i < top ? got[t * TOP + i] >= 0 && (uint32_t)got[t * TOP + i] < visible :
                                    got[t * TOP + i] == poison);
            }
            batches++;
        }
        ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(st);
        free(got); free(want); free(scores);
    }
    CHECK(!ds4_gpu_indexer_topk_rows_tensor(NULL, NULL, 1, 1, TOP, 0, 1));
    fprintf(stderr, "V4.1 top-k rows: %u batches of up to 32 rows equal to a row at a time bit for bit, every "
            "place, ties, NaN, signed zeros, infinities, subnormals; refusal past 1,024 compressed rows held "
            "(a row at a time %.2f ms, one dispatch %.2f ms)\n", batches, per_row * 1e3, one * 1e3);
    return 1;
}

static int check_index_projection(void) {
    enum { MAX_ROWS = 4096 };
    const uint32_t widths[] = {1280, 5120, 5120, 512}, outputs[] = {4096, 32, 512, 128};
    const uint32_t counts[] = {1, 31, 64, 65, 513, 2048, MAX_ROWS};
    for (uint32_t shape = 0; shape < 4; shape++) {
        const uint32_t width = widths[shape], output = outputs[shape];
        const size_t weight_bytes = (size_t)width * output * sizeof(uint16_t);
        void *model = NULL;
        CHECK(posix_memalign(&model, getpagesize(), weight_bytes) == 0);
        uint16_t *weights = model;
        for (size_t i = 0; i < weight_bytes / sizeof(*weights); i++) {
            const int value = (int)(random_value() * 8192);
            weights[i] = (uint16_t)(0x2000u | ((unsigned)abs(value) % 1024u) |
                                    (value < 0 ? 0x8000u : 0));
        }
        CHECK(ds4_gpu_set_model_map(model, weight_bytes));
        ds4_gpu_tensor *in = upload(NULL, (size_t)MAX_ROWS * width * sizeof(float));
        ds4_gpu_tensor *out = upload(NULL, ((size_t)MAX_ROWS * output + 1) * sizeof(float));
        ds4_gpu_tensor *ref = upload(NULL, (size_t)MAX_ROWS * output * sizeof(float));
        CHECK(in && out && ref);
        float *x = ds4_gpu_tensor_contents(in), *y = ds4_gpu_tensor_contents(out);
        const float *expected = ds4_gpu_tensor_contents(ref);
        for (size_t i = 0; i < (size_t)MAX_ROWS * width; i++) x[i] = bf16(random_value());
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(*counts); ci++) {
            const uint32_t rows = counts[ci];
            y[(size_t)rows * output] = 12345;
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t t = 0; t < rows; t++) {
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(in, (size_t)t * width * 4, width * 4);
                ds4_gpu_tensor *yr = ds4_gpu_tensor_view(ref, (size_t)t * output * 4, output * 4);
                CHECK(xr && yr && ds4_gpu_matmul_f16_tensor(yr, model, weight_bytes, 0, width, output, xr, 1));
                ds4_gpu_tensor_free(yr); ds4_gpu_tensor_free(xr);
            }
            CHECK(ds4_gpu_end_commands());
            const double start = monotonic_seconds();
            CHECK(ds4_gpu_dsv41_projection_rows(out, model, weight_bytes, 0, width, output, rows, in));
            CHECK(ds4_gpu_synchronize());
            const double seconds = monotonic_seconds() - start;
            CHECK(y[(size_t)rows * output] == 12345);
            double error = 0, norm = 0;
            for (size_t i = 0; i < (size_t)rows * output; i++) {
                CHECK(isfinite(y[i]) && isfinite(expected[i]));
                const double d = (double)y[i] - expected[i];
                error += d * d; norm += (double)expected[i] * expected[i];
            }
            const double relative = sqrt(error / fmax(norm, 1e-30));
            fprintf(stderr, "V4.1 exact F16 projection width=%u output=%u rows=%u RMS=%.9g %.3f ms\n",
                width, output, rows, relative, seconds * 1000);
            CHECK(memcmp(y, expected, (size_t)rows * output * sizeof(float)) == 0);
            for (uint32_t j = 0; j < 8; j++) {
                const uint32_t o = j * (output / 8), t = rows - 1;
                double sum = 0, magnitude = 0;
                for (uint32_t k = 0; k < width; k++) {
                    const uint16_t w = weights[(size_t)o * width + k];
                    const float value = (1.0f + (w & 1023) / 1024.0f) / 128.0f *
                                        (w & 0x8000 ? -1 : 1);
                    const double term = (double)value * x[(size_t)t * width + k];
                    sum += term; magnitude += fabs(term);
                }
                CHECK(fabs(y[(size_t)t * output + o] - sum) < 0.000001 * fmax(magnitude, 1));
            }
        }
        CHECK(!ds4_gpu_dsv41_projection_rows(out, model, weight_bytes - 1, 0, width, output, 1, in));
        CHECK(!ds4_gpu_dsv41_projection_rows(out, model, weight_bytes, 0, width, output, MAX_ROWS + 1, in));
        ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(in);
        ds4_gpu_cleanup(); free(model);
        CHECK(ds4_gpu_init());
    }
    return 1;
}

typedef struct { float value; uint32_t id; } topk_entry;

static int compare_topk_entry(const void *a, const void *b) {
    const topk_entry *x = a, *y = b;
    if (x->value > y->value) return -1;
    if (x->value < y->value) return 1;
    return (x->id > y->id) - (x->id < y->id);
}

static int check_general_topk(void) {
    const uint32_t widths[] = {1, 2, 31, 127, 255, 256, 257, 511, 512, 513,
        1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192};
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
        const uint32_t width = widths[wi], rows = 3;
        ds4_gpu_tensor *scores = upload(NULL, (size_t)width * rows * 4);
        ds4_gpu_tensor *selected = upload(NULL, ((size_t)width * rows + 1) * 4);
        topk_entry *reference = malloc((size_t)width * rows * sizeof(*reference));
        bool *seen = calloc(width, sizeof(*seen));
        CHECK(scores && selected && reference && seen);
        float *s = ds4_gpu_tensor_contents(scores);
        uint32_t *ids = ds4_gpu_tensor_contents(selected);
        const uint32_t counts[] = {1, 2, 31, 128, 511, 512, 513, 2048, width};
        for (uint32_t pattern = 0; pattern < 4; pattern++) {
            for (uint32_t t = 0; t < rows; t++) {
                for (uint32_t i = 0; i < width; i++) {
                    const float value = pattern == 0 ? random_value() :
                        pattern == 1 ? (float)(i % 7) :
                        pattern == 2 ? -INFINITY : (i & 1 ? -0.0f : 0.0f);
                    const float v = pattern == 1 && i % 17 == 0 ? INFINITY : value;
                    s[t * width + i] = v;
                    reference[t * width + i] = (topk_entry){v, i};
                }
                qsort(reference + t * width, width, sizeof(*reference), compare_topk_entry);
            }
            for (size_t ki = 0; ki < sizeof(counts) / sizeof(*counts); ki++) {
                const uint32_t k = counts[ki];
                if (k > width) continue;
                ids[rows * k] = 0xabcdef01;
                CHECK(ds4_gpu_indexer_topk_tensor(selected, scores, width, rows, k));
                CHECK(ds4_gpu_synchronize());
                CHECK(ids[rows * k] == 0xabcdef01);
                for (uint32_t t = 0; t < rows; t++) {
                    memset(seen, 0, width * sizeof(*seen));
                    for (uint32_t i = 0; i < k; i++) {
                        const uint32_t id = ids[t * k + i];
                        CHECK(id < width && !seen[id]);
                        seen[id] = true;
#ifdef __APPLE__
                        CHECK(s[t * width + id] == reference[t * width + i].value);
#else
                        if (ids[t * k + i] != reference[t * width + i].id) {
                            fprintf(stderr, "top-k width=%u k=%u pattern=%u row=%u rank=%u: %u vs %u\n",
                                width, k, pattern, t, i, ids[t * k + i], reference[t * width + i].id);
                            CHECK(0);
                        }
#endif
                    }
                }
            }
        }
        fprintf(stderr, "V4.1 variable-k sort width=%u: independent sorted-value/unique-ID oracle PASS\n", width);
        ds4_gpu_tensor_free(selected); ds4_gpu_tensor_free(scores); free(reference); free(seen);
    }
    return 1;
}

static int check_causal_topk(void) {
    const uint32_t frontiers[] = {1024, 1025, 1535, 2047, 2048, 4095, 16383, 32767, 65535};
    const uint32_t counts[] = {1, 2, 31, 32, 33, 127, 128, 129};
    for (uint32_t ratio = 1; ratio <= 2; ratio++) {
    for (size_t fi = 0; fi < sizeof(frontiers) / sizeof(*frontiers); fi++) {
        const uint32_t start = frontiers[fi] * ratio - 1u;
        const uint32_t width = (start + 129u) / ratio + 1024u;
        ds4_gpu_tensor *scores = upload(NULL, (size_t)width * 129u * sizeof(float));
        ds4_gpu_tensor *selected = upload(NULL, (129u * 512u + 1u) * sizeof(int32_t));
        ds4_gpu_tensor *reference = upload(NULL, 129u * 512u * sizeof(int32_t));
        CHECK(scores && selected && reference);
        float *s = ds4_gpu_tensor_contents(scores);
        int32_t *ids = ds4_gpu_tensor_contents(selected);
        const int32_t *ref = ds4_gpu_tensor_contents(reference);
        for (uint32_t pattern = 0; pattern < 3; pattern++) {
            for (uint32_t t = 0; t < 129u; t++) {
                const uint32_t visible = (start + t + 1u) / ratio;
                for (uint32_t j = 0; j < width; j++) {
                    float v = pattern == 0 ? random_value() : pattern == 1 ? (float)(j % 7u) : -INFINITY;
                    s[(size_t)t * width + j] = j < visible ? v : 12345.0f;
                }
            }
            for (size_t ci = 0; ci < sizeof(counts) / sizeof(*counts); ci++) {
                const uint32_t rows = counts[ci];
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t t = 0; t < rows; t++) {
                    const uint32_t visible = (start + t + 1u) / ratio;
                    ds4_gpu_tensor *sr = ds4_gpu_tensor_view(scores, (size_t)t * width * 4u, visible * 4u);
                    ds4_gpu_tensor *out = ds4_gpu_tensor_view(reference, (size_t)t * 512u * 4u, 512u * 4u);
                    CHECK(sr && out && ds4_gpu_indexer_topk_tensor(out, sr, visible, 1, 512));
                    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(sr);
                }
                CHECK(ds4_gpu_end_commands());
                ids[rows * 512u] = 123456;
                CHECK(ds4_gpu_dsv41_indexer_topk_batch(selected, scores, width, rows, start, ratio));
                CHECK(ds4_gpu_synchronize());
                CHECK(ids[rows * 512u] == 123456);
                for (uint32_t t = 0; t < rows; t++) {
                    for (uint32_t k = 0; k < 512u; k++) {
                        if (ids[t * 512u + k] != ref[t * 512u + k]) {
                            fprintf(stderr, "top-k mismatch ratio=%u visible=%u rows=%u pattern=%u row=%u rank=%u: %d vs %d\n",
                                ratio, frontiers[fi], rows, pattern, t, k, ids[t * 512u + k], ref[t * 512u + k]);
                            CHECK(0);
                        }
                        CHECK(ids[t * 512u + k] >= 0 && (uint32_t)ids[t * 512u + k] < (start + t + 1u) / ratio);
                    }
                }
            }
        }
        CHECK(!ds4_gpu_dsv41_indexer_topk_batch(selected, scores, width, 130, start, ratio));
        CHECK(!ds4_gpu_dsv41_indexer_topk_batch(selected, scores, width, 1, UINT32_MAX, ratio));
        CHECK(!ds4_gpu_dsv41_indexer_topk_batch(selected, scores, width, 1, 0, ratio));
        CHECK(!ds4_gpu_dsv41_indexer_topk_batch(selected, scores, width, 1, start, 0));
        fprintf(stderr, "V4.1 causal top-k ratio=%u visible=%u: exact IDs including ties PASS\n", ratio, frontiers[fi]);
        ds4_gpu_tensor_free(reference); ds4_gpu_tensor_free(selected); ds4_gpu_tensor_free(scores);
    }
    }
    return 1;
}


static int check_compact_carry(void) {
    const uint32_t widths[] = {1, 31, 32, 33, 127, 128, 129, 20480};
    const uint32_t rows = 129, offset = 2;
    for (uint32_t format = 0; format <= DS4_V41_CARRY_MASK; format++) {
        for (size_t wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
            const uint32_t width = widths[wi];
            const uint32_t words = format == DS4_V41_CARRY_BF16 ? (width + 1) / 2 : (width + 31) / 32;
            const size_t count = (size_t)width * rows;
            const size_t packed_bytes = (size_t)(rows + 4) * words * sizeof(uint32_t);
            ds4_gpu_tensor *plain = upload(NULL, (count + 1) * sizeof(float));
            ds4_gpu_tensor *packed = upload(NULL, packed_bytes);
            uint32_t *expected = malloc(count * sizeof(uint32_t));
            CHECK(plain && packed && expected);
            uint32_t *bits = ds4_gpu_tensor_contents(plain);
            unsigned char *storage = ds4_gpu_tensor_contents(packed);
            for (size_t i = 0; i < count; i++) {
                const uint32_t b = (uint32_t)(i * 40503u + 32768u) & 0xffffu;
                expected[i] = format == DS4_V41_CARRY_BF16 ? b << 16 : (b & 1u ? 0xff800000u : 0u);
            }
            memcpy(bits, expected, count * sizeof(uint32_t));
            bits[count] = 0x12345678u;
            memset(storage, 0xa5, packed_bytes);
            CHECK(ds4_gpu_dsv41_carry_copy(packed, offset, plain, width, width, rows, format, true));
            CHECK(ds4_gpu_synchronize());
            CHECK(!memcmp(bits, expected, count * sizeof(uint32_t)));
            memset(bits, 0, count * sizeof(uint32_t));
            CHECK(ds4_gpu_dsv41_carry_copy(packed, offset, plain, width, width, rows, format, false));
            CHECK(ds4_gpu_synchronize());
            CHECK(!memcmp(bits, expected, count * sizeof(uint32_t)) && bits[count] == 0x12345678u);
            for (size_t i = 0; i < (size_t)offset * words * 4u; i++) CHECK(storage[i] == 0xa5);
            for (size_t i = (size_t)(offset + rows) * words * 4u; i < packed_bytes; i++)
                CHECK(storage[i] == 0xa5);
            CHECK(!ds4_gpu_dsv41_carry_copy(packed, UINT32_MAX, plain, width, width, rows, format, true));
            CHECK(!ds4_gpu_dsv41_carry_copy(packed, offset + 3, plain, width, width, rows, format, true));
            CHECK(!ds4_gpu_dsv41_carry_copy(packed, offset, plain, 0, 0, rows, format, true));
            CHECK(!ds4_gpu_dsv41_carry_copy(packed, offset, plain, width, width, 0, format, true));
            CHECK(!ds4_gpu_dsv41_carry_copy(packed, offset, plain, width, width, rows, DS4_V41_CARRY_F32, true));
            CHECK(!ds4_gpu_dsv41_carry_copy(packed, offset, plain, width, width + 1, rows, format, true));
            CHECK(!ds4_gpu_dsv41_carry_copy(packed, offset, plain, width, 0, rows, format, true));
            if (width > 32)
                CHECK(!ds4_gpu_dsv41_carry_copy(packed, offset, plain, width,
                                                format == DS4_V41_CARRY_MASK ? 31 : 32, rows, format, true));
            fprintf(stderr, "V4.1 compact carry format=%u width=%u: exact round-trip and bounds PASS\n", format, width);
            free(expected);
            ds4_gpu_tensor_free(plain);
            ds4_gpu_tensor_free(packed);
        }
    }
    return 1;
}

static long nax_rows_within(const float *got, const float *ref, uint32_t rows, uint32_t width, double tol) {
    long differs = 0;
    for (uint32_t r = 0; r < rows; r++) {
        const float *g = got + (size_t)r * width, *e = ref + (size_t)r * width;
        double row_max = 0;
        for (uint32_t c = 0; c < width; c++) row_max = fmax(row_max, fabs((double)e[c]));
        for (uint32_t c = 0; c < width; c++) {
            if (!isfinite(g[c]) || fabs((double)g[c] - e[c]) > tol * row_max) {
                fprintf(stderr, "tensor-unit attention row=%u col=%u: %.9g against heads8 %.9g (row max %.9g)\n",
                        r, c, g[c], e[c], row_max);
                return -1;
            }
            differs += memcmp(&g[c], &e[c], 4) != 0;
        }
    }
    return differs;
}

static float as_half(float v) {
    return (float)(_Float16)v;
}

static int check_nax_attention(void) {
    enum { D = 512, H = 64, K = 512, ROW = DS4_GPU_FP4_E4M3_ROW512_BYTES };
    ds4_gpu_set_quality(false);
    setenv("DS4_METAL_V4_ATTN_NAX", "1", 1);
    if (!ds4_gpu_dsv41_tensor_ops_available()) {
        fprintf(stderr, "V4.1 tensor-unit indexed attention: no tensor API on this machine, heads8 and the dual "
                "kernel cover the op: SKIP\n");
        return 1;
    }
    static const struct { uint32_t n, start, ratio, comp, format, wrap; } cases[] = {
        {16, 3073, 1, 2048, DS4_GPU_COMP_KV_F32, 0},
        {31, 0, 2, 2048, DS4_GPU_COMP_KV_F16, 1},
        {32, 3073, 4, 2048, DS4_GPU_COMP_KV_FP4_E4M3, 1},
        {33, 40000, 2, 16411, DS4_GPU_COMP_KV_FP4_E4M3_SPLIT, 0},
        {129, 0, 1, 2048, DS4_GPU_COMP_KV_F32, 1},
        {257, 3073, 4, 16411, DS4_GPU_COMP_KV_F16, 1},
        {2048, 3073, 2, 2048, DS4_GPU_COMP_KV_FP4_E4M3, 1},
        {2048, 40000, 1, 16411, DS4_GPU_COMP_KV_F32, 0},
    };
    static const uint32_t splits[][2] = {{0, 8}, {8, 56}, {0, 24}, {24, 40}, {0, 32}, {32, 32},
                                         {0, 40}, {40, 24}, {0, 56}, {56, 8}};
    float *sinks = NULL;
    CHECK(posix_memalign((void **)&sinks, getpagesize(), getpagesize()) == 0);
    for (int h = 0; h < H; h++) sinks[h] = random_value();
    CHECK(ds4_gpu_set_model_map(sinks, getpagesize()));
    for (unsigned ci = 0; ci < sizeof(cases) / sizeof(*cases); ci++) {
        const uint32_t n = cases[ci].n, start = cases[ci].start, ratio = cases[ci].ratio;
        const uint32_t C = cases[ci].comp, format = cases[ci].format;
        const uint32_t nr = start + n < n + 127 ? start + n : n + 127;
        const uint32_t cap = cases[ci].wrap ? nr + 9 : nr, raw_start = cases[ci].wrap ? nr - 5 : 0;
        const size_t nq = (size_t)n * H * D;
        float *q = malloc(nq * 4), *raw = malloc((size_t)nr * D * 4), *comp = malloc((size_t)C * D * 4);
        float *ref = malloc(nq * 4), *got = malloc(nq * 4), *compact = malloc(nq * 4), *part = malloc(nq * 4);
        int32_t *ids = malloc((size_t)n * K * 4);
        CHECK(q && raw && comp && ref && got && compact && part && ids);
        for (size_t i = 0; i < nq; i++) q[i] = bf16(random_value() / 4);
        for (size_t i = 0; i < (size_t)nr * D; i++) raw[i] = bf16(random_value() / 4);
        for (size_t i = 0; i < (size_t)C * D; i++) comp[i] = bf16(random_value() / 4);
        for (uint32_t t = 0; t < n; t++)
            for (uint32_t j = 0; j < K; j++)
                ids[(size_t)t * K + j] = j % 29 ? (int32_t)((j * 127u + t * 17u + ci) % C) : -1;
        ds4_gpu_tensor *qt = upload(q, nq * 4), *rt = upload(NULL, (size_t)cap * D * 4);
        ds4_gpu_tensor *ct = upload(comp, (size_t)C * D * 4), *it = upload(ids, (size_t)n * K * 4);
        ds4_gpu_tensor *kv = NULL, *out = upload(NULL, nq * 4), *qp = upload(NULL, nq * 4), *op = upload(NULL, nq * 4);
        CHECK(qt && rt && ct && it && out && qp && op);
        float *rv = ds4_gpu_tensor_contents(rt);
        for (size_t i = 0; i < (size_t)cap * D; i++) rv[i] = NAN;
        for (uint32_t l = 0; l < nr; l++)
            memcpy(rv + (size_t)((raw_start + l) % cap) * D, raw + (size_t)l * D, D * 4);
        if (format == DS4_GPU_COMP_KV_F16) {
            kv = upload(NULL, (size_t)C * D * 2);
            CHECK(kv);
            _Float16 *hv = ds4_gpu_tensor_contents(kv);
            for (size_t i = 0; i < (size_t)C * D; i++) { hv[i] = (_Float16)comp[i]; comp[i] = (float)hv[i]; }
        } else if (format != DS4_GPU_COMP_KV_F32) {
            ds4_gpu_tensor *packed = upload(NULL, (size_t)C * ROW);
            CHECK(packed);
            CHECK(ds4_gpu_core_quantize_pack(ct, D, C, DS4_GPU_ACT_FP4_E4M3, packed, 0) &&
                  ds4_gpu_core_quantize(ct, D, C, DS4_GPU_ACT_FP4_E4M3) && ds4_gpu_synchronize());
            CHECK(ds4_gpu_tensor_read(ct, 0, comp, (size_t)C * D * 4));
            if (format == DS4_GPU_COMP_KV_FP4_E4M3) {
                kv = packed;
            } else {
                kv = upload(NULL, (size_t)C * ROW);
                CHECK(kv);
                const uint8_t *pk = ds4_gpu_tensor_contents(packed);
                uint8_t *sp = ds4_gpu_tensor_contents(kv);
                for (uint32_t r = 0; r < C; r++)
                    for (uint32_t b = 0; b < D / 16u; b++) {
                        sp[(size_t)r * ROW + 256u + b] = pk[(size_t)r * ROW + b * 9u];
                        memcpy(sp + (size_t)r * ROW + b * 8u, pk + (size_t)r * ROW + b * 9u + 1u, 8);
                    }
                ds4_gpu_tensor_free(packed);
            }
        } else {
            kv = ct;
        }

        ds4_gpu_set_quality(true);
        CHECK(ds4_gpu_tensor_fill_f32(out, NAN, (uint32_t)nq));
        CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(out, sinks, getpagesize(), 0, qt, rt, kv,
            format, it, n, start, nr, cap, raw_start, C, K, 128, ratio, H, D));
        CHECK(ds4_gpu_tensor_read(out, 0, ref, nq * 4));
        ds4_gpu_set_quality(false);
        for (int run = 0; run < 2; run++) {
            CHECK(ds4_gpu_tensor_fill_f32(out, NAN, (uint32_t)nq));
            CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(out, sinks, getpagesize(), 0, qt, rt, kv,
                format, it, n, start, nr, cap, raw_start, C, K, 128, ratio, H, D));
            if (run) CHECK(!memcmp(got, ds4_gpu_tensor_contents(out), nq * 4));
            else CHECK(ds4_gpu_tensor_read(out, 0, got, nq * 4));
        }
        const long differs = nax_rows_within(got, ref, n * H, D, 2e-3);
        CHECK(differs > 0);

        for (unsigned si = 0; si < sizeof(splits) / sizeof(*splits); si++) {
            const uint32_t h0 = splits[si][0], hn = splits[si][1];
            const size_t np = (size_t)n * hn * D;
            for (uint32_t t = 0; t < n; t++)
                memcpy(compact + (size_t)t * hn * D, q + ((size_t)t * H + h0) * D, (size_t)hn * D * 4);
            CHECK(ds4_gpu_tensor_write(qp, 0, compact, np * 4));
            CHECK(ds4_gpu_tensor_fill_f32(op, NAN, (uint32_t)nq));
            CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(op, sinks, getpagesize(), h0 * 4, qp, rt, kv,
                format, it, n, start, nr, cap, raw_start, C, K, 128, ratio, hn, D));
            CHECK(ds4_gpu_tensor_read(op, 0, part, nq * 4));
            for (size_t i = np; i < nq; i++) CHECK(isnan(part[i]));
            for (uint32_t t = 0; t < n; t++)
                memcpy(compact + (size_t)t * hn * D, ref + ((size_t)t * H + h0) * D, (size_t)hn * D * 4);
            CHECK(nax_rows_within(part, compact, n * hn, D, 2e-3) >= 0);
        }

        const uint32_t last_pos = start + n - 1u, first_raw = last_pos + 1u - nr;
        const uint32_t tokens[] = {0, 1, n / 2, n - 1};
        double se_nax = 0, se_heads8 = 0;
        uint64_t samples = 0;
        double *logits = malloc((128 + K + 1) * sizeof(double)), *acc = malloc(D * sizeof(double));
        const float **rows = malloc((128 + K + 1) * sizeof(*rows));
        CHECK(logits && acc && rows);
        for (unsigned ti = 0; ti < 4; ti++) {
            const uint32_t t = tokens[ti], qpos = start + t;
            const uint32_t window_first = qpos + 1u > 128u ? qpos - 127u : 0u;
            const uint32_t first = first_raw > window_first ? first_raw : window_first;
            const uint32_t visible = (qpos + 1u) / ratio < C ? (qpos + 1u) / ratio : C;
            for (uint32_t h = 0; h < H; h += 7) {
                const float *query = q + ((size_t)t * H + h) * D;
                unsigned count = 0;
                double max = sinks[h];
                for (uint32_t pos = first; pos <= qpos; pos++) rows[count++] = raw + (size_t)(pos - first_raw) * D;
                for (uint32_t j = 0; j < K; j++) {
                    const int32_t id = ids[(size_t)t * K + j];
                    if (id >= 0 && (uint32_t)id < visible) rows[count++] = comp + (size_t)id * D;
                }
                for (unsigned r = 0; r < count; r++) {
                    double dot = 0;
                    for (uint32_t d = 0; d < D; d++) dot += (double)as_half(query[d]) * as_half(rows[r][d]);
                    logits[r] = dot / sqrt(512.0);
                    max = fmax(max, logits[r]);
                }
                double den = exp(sinks[h] - max);
                for (uint32_t d = 0; d < D; d++) acc[d] = 0;
                for (unsigned r = 0; r < count; r++) {
                    const double p = exp(logits[r] - max);
                    den += p;
                    for (uint32_t d = 0; d < D; d++) acc[d] += p * as_half(rows[r][d]);
                }
                const size_t at = ((size_t)t * H + h) * D;
                for (uint32_t d = 0; d < D; d++) {
                    const double want = acc[d] / den;
                    se_nax += (got[at + d] - want) * (got[at + d] - want);
                    se_heads8 += (ref[at + d] - want) * (ref[at + d] - want);
                    samples++;
                }
            }
        }
        const double rms_nax = sqrt(se_nax / samples), rms_heads8 = sqrt(se_heads8 / samples);
        CHECK(rms_nax <= 1.25 * rms_heads8);

        double us[3] = {0, 0, 0};
        if (n == 2048) {
            for (int path = 0; path < 3; path++) {
                ds4_gpu_set_quality(path == 0);
                if (path == 1) setenv("DS4_METAL_V4_ATTN_NAX", "0", 1);
                double best = 1e30;
                for (int rep = 0; rep < 5; rep++) {
                    CHECK(ds4_gpu_synchronize() && ds4_gpu_begin_commands());
                    const double begin = monotonic_seconds();
                    for (int call = 0; call < 4; call++)
                        CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(out, sinks, getpagesize(), 0, qt, rt,
                            kv, format, it, n, start, nr, cap, raw_start, C, K, 128, ratio, H, D));
                    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                    const double t = (monotonic_seconds() - begin) * 1e6 / 4;
                    if (t < best) best = t;
                }
                us[path] = best;
                setenv("DS4_METAL_V4_ATTN_NAX", "1", 1);
            }
            ds4_gpu_set_quality(false);
        }
        fprintf(stderr, "V4.1 tensor-unit indexed attention rows=%u start=%u ratio=%u comp=%u format=%u ring=%s: "
                "within 2e-3 of heads8's row max (%ld of %llu values differ), heads 8+56 24+40 32+32 40+24 56+8 too, "
                "deterministic, fp64 RMS %.3g against heads8's %.3g%s",
                n, start, ratio, C, format, cases[ci].wrap ? "wrapped" : "flat", differs,
                (unsigned long long)nq, rms_nax, rms_heads8, n == 2048 ? "" : ": PASS\n");
        if (n == 2048)
            fprintf(stderr, "; heads8 %.1f us, dual %.1f us, tensor %.1f us a call: PASS\n", us[0], us[1], us[2]);
        free(logits); free(acc); free(rows);
        if (kv != ct) ds4_gpu_tensor_free(kv);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ct); ds4_gpu_tensor_free(it);
        ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(qp); ds4_gpu_tensor_free(op);
        free(q); free(raw); free(comp); free(ref); free(got); free(compact); free(part); free(ids);
    }
    ds4_gpu_cleanup();
    free(sinks);
    unsetenv("DS4_METAL_V4_ATTN_NAX");
    return 1;
}

static int norm_half_matmul_same(ds4_gpu_tensor *ref, ds4_gpu_tensor *got, const void *model, uint64_t bytes,
                                 uint64_t off, uint32_t in, uint32_t out, ds4_gpu_tensor *x, ds4_gpu_tensor *x_h,
                                 ds4_gpu_tensor *zero_h, uint32_t rows, const char *name) {
    const uint64_t n = (uint64_t)rows * out;
    ds4_gpu_core_mm_same_input(0);
    CHECK(ds4_gpu_tensor_fill_f32(ref, NAN, n + 1) && ds4_gpu_tensor_fill_f32(got, NAN, n + 1));
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_matmul_q8_0_tensor(ref, model, bytes, off, in, out, x, rows));
    CHECK(ds4_gpu_core_mm_rows_have_half(x, x_h, (uint64_t)rows * in));
    CHECK(ds4_gpu_matmul_q8_0_tensor(got, model, bytes, off, in, out, x, rows));
    ds4_gpu_core_mm_same_input(0);
    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
    const uint32_t *a = ds4_gpu_tensor_contents(ref), *b = ds4_gpu_tensor_contents(got);
    for (uint64_t i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            fprintf(stderr, "FAIL V4.1 norm half: %s rows=%u output %llu: 0x%08x from the half copy, 0x%08x "
                    "converted in the matmul\n", name, rows, (unsigned long long)i, b[i], a[i]);
            return 0;
        }
    }
    CHECK(isnan(((const float *)b)[n]));
    if (rows < 32 || (rows % 32u && rows < 192u)) return 1;
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_core_mm_rows_have_half(x, zero_h, (uint64_t)rows * in));
    CHECK(ds4_gpu_matmul_q8_0_tensor(got, model, bytes, off, in, out, x, rows));
    ds4_gpu_core_mm_same_input(0);
    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
    uint64_t differ = 0;
    for (uint64_t i = 0; i < n; i++) differ += a[i] != b[i];
    CHECK(differ);
    return 1;
}

static int check_norm_half(void) {
    enum { EMBD = 5120, LORA = 1280, KV = 512, QB = 4096, MAX_ROWS = 8192 };
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint32_t counts[] = {1, 2, 8, 33, 127, 1669, 2048, 4096, MAX_ROWS};
    const uint64_t off_qa = (EMBD + LORA) * sizeof(float);
    const uint64_t off_kv = off_qa + (uint64_t)LORA * (EMBD / 32) * sizeof(q8_block);
    const uint64_t off_qb = off_kv + (uint64_t)KV * (EMBD / 32) * sizeof(q8_block);
    const uint64_t weights_end = off_qb + (uint64_t)QB * (LORA / 32) * sizeof(q8_block);
    const uint64_t bytes = (weights_end + 16383) / 16384 * 16384;
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    float *nw = model;
    for (uint32_t j = 0; j < EMBD + LORA; j++)
        nw[j] = j % 257u == 0 ? 1.0e6f : j % 263u == 0 ? 1.0e-6f : 0.5f + random_input();
    q8_block *w = (q8_block *)((char *)model + off_qa);
    for (uint64_t i = 0; i < (weights_end - off_qa) / sizeof(q8_block); i++) {
        w[i].d = (uint16_t)(0x2000 | ((uint32_t)(random_value() * 1024.0) & 0x3ffu));
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    const uint64_t xb = (uint64_t)MAX_ROWS * EMBD * sizeof(float);
    ds4_gpu_tensor *x = upload(NULL, xb), *ref = upload(NULL, xb + 4), *out = upload(NULL, xb + 4);
    ds4_gpu_tensor *out_h = upload(NULL, xb / 2 + 4), *zero_h = upload(NULL, xb / 2);
    ds4_gpu_tensor *qr_ref = upload(NULL, (uint64_t)MAX_ROWS * LORA * 4), *qr = upload(NULL, (uint64_t)MAX_ROWS * LORA * 4);
    ds4_gpu_tensor *qr_h = upload(NULL, (uint64_t)MAX_ROWS * LORA * 2 + 4);
    ds4_gpu_tensor *mm_ref = upload(NULL, (uint64_t)MAX_ROWS * QB * 4 + 4), *mm = upload(NULL, (uint64_t)MAX_ROWS * QB * 4 + 4);
    CHECK(x && ref && out && out_h && zero_h && qr_ref && qr && qr_h && mm_ref && mm);
    memset(ds4_gpu_tensor_contents(zero_h), 0, xb / 2);
    float *xs = ds4_gpu_tensor_contents(x);
    for (uint64_t i = 0; i < (uint64_t)MAX_ROWS * EMBD; i++)
        xs[i] = i % 997u == 0 ? 4000.0f * random_input() : random_input();
    for (uint32_t c = 0; c < sizeof(counts) / sizeof(*counts); c++) {
        const uint32_t rows = counts[c];
        const uint64_t n = (uint64_t)rows * EMBD, nq = (uint64_t)rows * LORA;
        CHECK(ds4_gpu_tensor_fill_f32(out, NAN, n + 1));
        uint16_t *hs = ds4_gpu_tensor_contents(out_h);
        for (uint64_t i = 0; i < n + 2; i++) hs[i] = 0x7e01u;
        CHECK(ds4_gpu_begin_commands());
        ds4_gpu_core_store_bf16_begin();
        CHECK(ds4_gpu_rms_norm_weight_rows_tensor(ref, x, model, bytes, 0, EMBD, rows, 1e-6f));
        CHECK(ds4_gpu_core_store_bf16_end());
        ds4_gpu_core_store_bf16_begin();
        CHECK(ds4_gpu_rms_norm_weight_rows_half_tensor(out, out_h, x, model, bytes, 0, EMBD, rows, 1e-6f));
        CHECK(ds4_gpu_core_store_bf16_end());
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        const uint32_t *rf = ds4_gpu_tensor_contents(ref), *of = ds4_gpu_tensor_contents(out);
        uint64_t overflow = 0, subnormal = 0;
        for (uint64_t i = 0; i < n; i++) {
            CHECK(rf[i] == of[i]);
            const _Float16 want = (_Float16)((const float *)of)[i];
            uint16_t wb;
            memcpy(&wb, &want, 2);
            if (hs[i] != wb) {
                fprintf(stderr, "FAIL V4.1 norm half rows=%u element %llu: half 0x%04x, (half) of the float 0x%04x\n",
                        rows, (unsigned long long)i, hs[i], wb);
                return 0;
            }
            overflow += (wb & 0x7fffu) == 0x7c00u;
            subnormal += (wb & 0x7c00u) == 0 && (wb & 0x3ffu);
        }
        CHECK(isnan(((const float *)of)[n]) && hs[n] == 0x7e01u && hs[n + 1] == 0x7e01u);
        CHECK(rows < 8 || (overflow && subnormal));
        uint16_t *qh = ds4_gpu_tensor_contents(qr_h);
        for (uint64_t i = 0; i < nq + 2; i++) qh[i] = 0x7e01u;
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_tensor_copy(qr_ref, 0, ref, 0, nq * 4) && ds4_gpu_tensor_copy(qr, 0, ref, 0, nq * 4));
        ds4_gpu_core_store_bf16_begin();
        CHECK(ds4_gpu_rms_norm_weight_rows_tensor(qr_ref, qr_ref, model, bytes, EMBD * 4, LORA, rows, 1e-6f));
        CHECK(ds4_gpu_core_store_bf16_end());
        ds4_gpu_core_store_bf16_begin();
        CHECK(ds4_gpu_rms_norm_weight_rows_half_tensor(qr, qr_h, qr, model, bytes, EMBD * 4, LORA, rows, 1e-6f));
        CHECK(ds4_gpu_core_store_bf16_end());
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        const uint32_t *qa = ds4_gpu_tensor_contents(qr_ref), *qb = ds4_gpu_tensor_contents(qr);
        for (uint64_t i = 0; i < nq; i++) {
            CHECK(qa[i] == qb[i]);
            const _Float16 want = (_Float16)((const float *)qb)[i];
            uint16_t wb;
            memcpy(&wb, &want, 2);
            CHECK(qh[i] == wb);
        }
        CHECK(qh[nq] == 0x7e01u);
        CHECK(norm_half_matmul_same(mm_ref, mm, model, bytes, off_qa, EMBD, LORA, out, out_h, zero_h, rows, "q_a"));
        CHECK(norm_half_matmul_same(mm_ref, mm, model, bytes, off_kv, EMBD, KV, out, out_h, zero_h, rows, "kv"));
        CHECK(norm_half_matmul_same(mm_ref, mm, model, bytes, off_qb, LORA, QB, qr, qr_h, zero_h, rows, "q_b"));
        fprintf(stderr, "V4.1 norm half rows=%u: the rounded floats the plain norm's, the halves (half) of them "
                "(%llu overflow to infinity, %llu subnormal), q_a, kv and q_b equal from the half copy PASS\n",
                rows, (unsigned long long)overflow, (unsigned long long)subnormal);
    }
    ds4_gpu_tensor_free(mm); ds4_gpu_tensor_free(mm_ref); ds4_gpu_tensor_free(qr_h); ds4_gpu_tensor_free(qr);
    ds4_gpu_tensor_free(qr_ref); ds4_gpu_tensor_free(zero_h); ds4_gpu_tensor_free(out_h);
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(x);
    ds4_gpu_cleanup(); free(model);
    CHECK(ds4_gpu_init());
    return 1;
}

static int check_carry_mask_bound(void) {
    enum { STRIDE = 16384, ROWS = 2048, OFFSET = 2, PROMPT = 7813 };
    const uint32_t words = STRIDE / 32, poison = 0x7fc0deadu;
    const uint32_t bounds[] = {32, (PROMPT + 7) / 8 / 32 * 32 + 32, 1024, 4096, STRIDE - 32};
    const size_t count = (size_t)STRIDE * ROWS, packed_words = (size_t)(ROWS + OFFSET + 1) * words;
    ds4_gpu_tensor *plain = upload(NULL, count * sizeof(float));
    ds4_gpu_tensor *packed = upload(NULL, packed_words * sizeof(uint32_t));
    uint32_t *mask = malloc(count * sizeof(uint32_t)), *earlier = malloc(packed_words * sizeof(uint32_t));
    CHECK(plain && packed && mask && earlier);
    for (size_t i = 0; i < count; i++) mask[i] = (i * 2654435761u >> 7) & 1u ? 0xff800000u : 0u;
    for (size_t i = 0; i < packed_words; i++) earlier[i] = (uint32_t)(i * 40503u) ^ 0x5a5a5a5au;
    for (uint32_t b = 0; b < sizeof(bounds) / sizeof(*bounds); b++) {
        const uint32_t cols = bounds[b];
        uint32_t *bits = ds4_gpu_tensor_contents(plain), *store = ds4_gpu_tensor_contents(packed);
        memcpy(bits, mask, count * sizeof(uint32_t));
        memcpy(store, earlier, packed_words * sizeof(uint32_t));
        CHECK(ds4_gpu_dsv41_carry_copy(packed, OFFSET, plain, STRIDE, cols, ROWS, DS4_V41_CARRY_MASK, true));
        CHECK(ds4_gpu_synchronize());
        for (size_t w = 0; w < packed_words; w++) {
            const size_t row = w / words, word = w % words;
            uint32_t want = earlier[w];
            if (row >= OFFSET && row < OFFSET + ROWS && word < cols / 32u) {
                want = 0;
                for (uint32_t j = 0; j < 32; j++)
                    want |= (mask[(row - OFFSET) * STRIDE + word * 32u + j] == 0u ? 1u : 0u) << j;
            }
            CHECK(store[w] == want);
        }
        for (size_t i = 0; i < count; i++) bits[i] = poison;
        CHECK(ds4_gpu_dsv41_carry_copy(packed, OFFSET, plain, STRIDE, cols, ROWS, DS4_V41_CARRY_MASK, false));
        CHECK(ds4_gpu_synchronize());
        for (size_t i = 0; i < count; i++)
            CHECK(bits[i] == (i % STRIDE < cols ? mask[i] : poison));
        fprintf(stderr, "V4.1 carry of %u of %u block-mask columns, %u rows: the carried columns exact, the "
                "rest of both sides untouched PASS\n", cols, STRIDE, ROWS);
    }
    free(earlier); free(mask);
    ds4_gpu_tensor_free(packed); ds4_gpu_tensor_free(plain);

    const uint32_t cols = ((PROMPT + 7u) / 8u + 31u) / 32u * 32u;
    for (uint32_t ratio = 1; ratio <= 4; ratio *= 2) {
        const uint32_t start = PROMPT - 32u, rows = 32u, width = PROMPT / ratio;
        float *scores = malloc((size_t)rows * width * sizeof(float));
        float *clean = malloc((size_t)rows * STRIDE * sizeof(float)), *dirty = malloc((size_t)rows * STRIDE * sizeof(float));
        float *a = malloc((size_t)rows * width * sizeof(float)), *b = malloc((size_t)rows * width * sizeof(float));
        CHECK(scores && clean && dirty && a && b);
        for (size_t i = 0; i < (size_t)rows * width; i++) scores[i] = random_value();
        for (size_t i = 0; i < (size_t)rows * STRIDE; i++) {
            const uint32_t block = (uint32_t)(i % STRIDE);
            clean[i] = block < cols ? ((i * 2654435761u >> 9) & 1u ? -INFINITY : 0.0f) : 0.0f;
            if (block < cols) dirty[i] = clean[i];
            else memcpy(&dirty[i], &poison, sizeof(float));
        }
        ds4_gpu_tensor *sa = upload(scores, (size_t)rows * width * sizeof(float));
        ds4_gpu_tensor *sb = upload(scores, (size_t)rows * width * sizeof(float));
        ds4_gpu_tensor *ma = upload(clean, (size_t)rows * STRIDE * sizeof(float));
        ds4_gpu_tensor *mb = upload(dirty, (size_t)rows * STRIDE * sizeof(float));
        CHECK(sa && sb && ma && mb);
        CHECK(ds4_gpu_dsv41_candidate_filter_rows(sa, ma, width, rows, start, ratio, STRIDE));
        CHECK(ds4_gpu_dsv41_candidate_filter_rows(sb, mb, width, rows, start, ratio, STRIDE));
        CHECK(ds4_gpu_synchronize());
        CHECK(ds4_gpu_tensor_read(sa, 0, a, (size_t)rows * width * sizeof(float)));
        CHECK(ds4_gpu_tensor_read(sb, 0, b, (size_t)rows * width * sizeof(float)));
        CHECK(!memcmp(a, b, (size_t)rows * width * sizeof(float)));
        for (uint32_t t = 0; t < rows; t++) {
            ds4_gpu_tensor *srow_a = ds4_gpu_tensor_view(sa, (uint64_t)t * width * 4u, (uint64_t)width * 4u);
            ds4_gpu_tensor *srow_b = ds4_gpu_tensor_view(sb, (uint64_t)t * width * 4u, (uint64_t)width * 4u);
            ds4_gpu_tensor *mrow_a = ds4_gpu_tensor_view(ma, (uint64_t)t * STRIDE * 4u, (uint64_t)STRIDE * 4u);
            ds4_gpu_tensor *mrow_b = ds4_gpu_tensor_view(mb, (uint64_t)t * STRIDE * 4u, (uint64_t)STRIDE * 4u);
            CHECK(srow_a && srow_b && mrow_a && mrow_b);
            CHECK(ds4_gpu_tensor_write(srow_a, 0, scores + (size_t)t * width, (uint64_t)width * 4u) &&
                  ds4_gpu_tensor_write(srow_b, 0, scores + (size_t)t * width, (uint64_t)width * 4u));
            CHECK(ds4_gpu_dsv41_candidate_filter(srow_a, mrow_a, width, 1, start + t, ratio));
            CHECK(ds4_gpu_dsv41_candidate_filter(srow_b, mrow_b, width, 1, start + t, ratio));
            ds4_gpu_tensor_free(srow_a); ds4_gpu_tensor_free(srow_b);
            ds4_gpu_tensor_free(mrow_a); ds4_gpu_tensor_free(mrow_b);
        }
        CHECK(ds4_gpu_synchronize());
        CHECK(ds4_gpu_tensor_read(sa, 0, a, (size_t)rows * width * sizeof(float)));
        CHECK(ds4_gpu_tensor_read(sb, 0, b, (size_t)rows * width * sizeof(float)));
        CHECK(!memcmp(a, b, (size_t)rows * width * sizeof(float)));
        fprintf(stderr, "V4.1 candidate filter ratio=%u, a 7,813-row prompt's last 32 rows: the mask past column "
                "%u unread, rows and one-row forms PASS\n", ratio, cols);
        ds4_gpu_tensor_free(mb); ds4_gpu_tensor_free(ma); ds4_gpu_tensor_free(sb); ds4_gpu_tensor_free(sa);
        free(b); free(a); free(dirty); free(clean); free(scores);
    }
    return 1;
}

static int check_tp_attention(void) {
    enum { D = 512, H = 64, K = 512, C = 2048 };
    const uint32_t sizes[] = {1, 2, 3, 5, 8, 15, 16, 31, 32, 33, 129, 257, 2048};
    float *sinks = NULL;
    setenv("DS4_METAL_V4_ATTN_NAX", "1", 1);
    CHECK(posix_memalign((void **)&sinks, getpagesize(), getpagesize()) == 0);
    for (int h = 0; h < H; h++) sinks[h] = random_value();
    CHECK(ds4_gpu_set_model_map(sinks, getpagesize()));
    ds4_gpu_set_quality(false);
    for (unsigned s = 0; s < sizeof(sizes) / sizeof(*sizes); s++) {
        const uint32_t n = sizes[s], nr = n + 127, start = 3073;
        const uint32_t ratio = 1u + s % 2u;
        const size_t nq = (size_t)n * H * D;
        float *q = malloc(nq * 4), *actual = malloc(nq * 4);
        float *compact = malloc(nq * 4), *part = malloc(nq * 4);
        float *raw = malloc((size_t)nr * D * 4), *comp = malloc(C * D * 4);
        int32_t *ids = malloc((size_t)n * K * 4);
        CHECK(q && actual && compact && part && raw && comp && ids);
        for (size_t i = 0; i < nq; i++) q[i] = bf16(random_value() / 4);
        for (uint32_t i = 0; i < nr * D; i++) raw[i] = bf16(random_value() / 4);
        for (uint32_t i = 0; i < C * D; i++) comp[i] = bf16(random_value() / 4);
        for (uint32_t t = 0; t < n; t++)
            for (uint32_t j = 0; j < K; j++)
                ids[t * K + j] = j % 29 ? (int32_t)((j * 127u + t * 17u) % C) : -1;
        ds4_gpu_tensor *qt = upload(q, nq * 4), *rt = upload(raw, (size_t)nr * D * 4);
        ds4_gpu_tensor *ct = upload(comp, C * D * 4), *it = upload(ids, (size_t)n * K * 4);
        ds4_gpu_tensor *out = upload(NULL, nq * 4), *qp = upload(NULL, nq * 4);
        ds4_gpu_tensor *op = upload(NULL, nq * 4);
        CHECK(qt && rt && ct && it && out && qp && op);
        CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(out, sinks, getpagesize(),
            0, qt, rt, ct, 0, it, n, start, nr, nr, 0, C, K, 128, ratio, H, D));
        CHECK(ds4_gpu_tensor_read(out, 0, actual, nq * 4));
        double max_split = 0, max_oracle = 0;
        const uint32_t firsts[] = {32, 40, 24, 56, 8};
        for (size_t f = 0; f < sizeof(firsts) / sizeof(*firsts); f++)
        for (uint32_t rank = 0; rank < 2; rank++) {
            const uint32_t h0 = rank ? firsts[f] : 0, hn = rank ? H - firsts[f] : firsts[f];
            const size_t np = (size_t)n * hn * D;
            for (uint32_t t = 0; t < n; t++)
                memcpy(compact + (size_t)t * hn * D,
                    q + ((size_t)t * H + h0) * D, hn * D * 4);
            CHECK(ds4_gpu_tensor_write(qp, 0, compact, np * 4));
            CHECK(ds4_gpu_tensor_fill_f32(op, NAN, (uint32_t)np));
            CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(op, sinks, getpagesize(),
                h0 * 4, qp, rt, ct, 0, it, n, start, nr, nr, 0, C, K, 128, ratio, hn, D));
            CHECK(ds4_gpu_tensor_read(op, 0, part, np * 4));
#ifdef __APPLE__
            if (n > 1) {
                const bool nax = n >= 16 && ds4_gpu_dsv41_tensor_ops_available();
                float *heads8 = malloc(np * 4);
                CHECK(heads8);
                ds4_gpu_set_quality(true);
                CHECK(ds4_gpu_tensor_fill_f32(op, NAN, (uint32_t)np));
                CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(op, sinks, getpagesize(),
                    h0 * 4, qp, rt, ct, 0, it, n, start, nr, nr, 0, C, K, 128, ratio, hn, D));
                CHECK(ds4_gpu_tensor_read(op, 0, heads8, np * 4));
                ds4_gpu_set_quality(false);
                setenv("DS4_METAL_V4_ATTN_NAX", "0", 1);
                CHECK(ds4_gpu_tensor_fill_f32(op, NAN, (uint32_t)np));
                CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(op, sinks, getpagesize(),
                    h0 * 4, qp, rt, ct, 0, it, n, start, nr, nr, 0, C, K, 128, ratio, hn, D));
                setenv("DS4_METAL_V4_ATTN_NAX", "1", 1);
                CHECK(!memcmp(heads8, ds4_gpu_tensor_contents(op), np * 4));
                if (nax) {
                    CHECK(nax_rows_within(part, heads8, (uint32_t)(np / D), D, 2e-3) > 0);
                    CHECK(ds4_gpu_tensor_fill_f32(op, NAN, (uint32_t)np));
                    CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(op, sinks, getpagesize(),
                        h0 * 4, qp, rt, ct, 0, it, n, start, nr, nr, 0, C, K, 128, ratio, hn, D));
                    CHECK(!memcmp(part, ds4_gpu_tensor_contents(op), np * 4));
                } else {
                    CHECK(!memcmp(part, heads8, np * 4));
                }
                free(heads8);
            }
#endif
            if (n == 2048 && rank == 0 && firsts[f] == 32) {
                const bool controls[] = {true, false, false, true};
                for (unsigned pass = 0; pass < 4; pass++) {
                    ds4_gpu_set_quality(controls[pass]);
                    const double begin = monotonic_seconds();
                    for (int repeat = 0; repeat < 4; repeat++)
                        CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(op,
                            sinks, getpagesize(), 0, qp, rt, ct, 0, it, n, start,
                            nr, nr, 0, C, K, 128, ratio, hn, D));
                    CHECK(ds4_gpu_synchronize());
                    fprintf(stderr, "TP indexed attention control=%u %.3f ms\n",
                        controls[pass], (monotonic_seconds() - begin) * 250);
                }
                ds4_gpu_set_quality(false);
            }
            for (uint32_t t = 0; t < n; t++) {
                for (uint32_t h = 0; h < hn; h++) {
                    const float *got = part + ((size_t)t * hn + h) * D;
                    const float *ref = actual + ((size_t)t * H + h0 + h) * D;
                    for (int d = 0; d < D; d++) {
                        const double err = fabs((double)got[d] - ref[d]);
                        max_split = fmax(max_split, err);
                        CHECK(isfinite(got[d]) && err < 3e-5 * (1 + fabs(ref[d])));
                    }
                    if ((t != 0 && t != n/2 && t + 1 != n) || h % 15) continue;
                    const float *query = compact + ((size_t)t * hn + h) * D;
                    double logits[128 + K + 1], values[128 + K + 1];
                    const uint32_t col = (t * 71u + h * 19u) % D;
                    unsigned count = 0;
                    for (uint32_t j = 0; j < 128 + K; j++) {
                        const int32_t id = j < 128 ? (int32_t)(t + j) : ids[t * K + j - 128];
                        if (j >= 128 && (uint32_t)id >= (start + t + 1) / ratio) continue;
                        const float *key = (j < 128 ? raw : comp) + (size_t)id * D;
                        double dot = 0;
                        for (int d = 0; d < D; d++) dot += (double)query[d] * key[d];
                        logits[count] = dot / sqrt(512.0);
                        values[count++] = key[col];
                    }
                    logits[count] = sinks[h0 + h]; values[count++] = 0;
                    double max = -INFINITY, den = 0, num = 0;
                    for (unsigned j = 0; j < count; j++) max = fmax(max, logits[j]);
                    for (unsigned j = 0; j < count; j++) {
                        const double p = exp(logits[j] - max);
                        den += p; num += p * values[j];
                    }
                    const double err = fabs(got[col] - num / den);
                    max_oracle = fmax(max_oracle, err);
                    CHECK(err < 3e-5 * (1 + fabs(num / den)));
                }
            }
        }
        fprintf(stderr, "V4.1 TP attention rows=%u ratio=%u, heads 32+32, 40+24, 24+40, 56+8, 8+56, "
            "max split=%g oracle=%g: PASS\n", n, ratio, max_split, max_oracle);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ct);
        ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(qp);
        ds4_gpu_tensor_free(op);
        free(q); free(actual); free(compact); free(part); free(raw); free(comp); free(ids);
    }
    ds4_gpu_cleanup();
    free(sinks);
    unsetenv("DS4_METAL_V4_ATTN_NAX");
    return 1;
}

enum { SB_EMBD = 5120, SB_HC = 4, SB_FF = 2304, SB_LOW = 8192, SB_SPLIT = 2 * SB_HC + SB_HC * SB_HC };

typedef struct {
    void *model;
    uint64_t model_bytes;
    uint64_t q8[5], norm_w;
    uint32_t q8_in[5], q8_out[5];
    ds4_gpu_tensor *in, *in2, *res, *split, *pre, *out, *cur;
    ds4_gpu_tensor *in_bf16;
} store_bf16_state;

static int store_bf16_call(store_bf16_state *s, int op, int variant) {
    switch (op) {
    case 0: return ds4_gpu_matmul_q8_0_tensor(s->cur, s->model, s->model_bytes, s->q8[variant],
                                              s->q8_in[variant], s->q8_out[variant], s->in, 1);
    case 1: {
        static const uint32_t widths[] = {SB_EMBD, 1024, 512};
        return ds4_gpu_rms_norm_weight_tensor(s->cur, variant == 3 ? s->cur : s->in, s->model,
            s->model_bytes, s->norm_w, widths[variant == 3 ? 0 : variant], 1e-6f);
    }
    case 2: return ds4_gpu_hc_weighted_sum_tensor(s->cur, s->res, s->pre, SB_EMBD, SB_HC);
    case 3: return ds4_gpu_hc_weighted_sum_split_tensor(s->cur, s->res, s->split, SB_EMBD, SB_HC);
    case 4: return ds4_gpu_hc_expand_split_tensor(s->cur, s->in_bf16, s->res, s->split, SB_EMBD, SB_HC);
    case 5: return ds4_gpu_swiglu_tensor(s->cur, s->in, s->in2, SB_FF, 10.0f, 1.0f);
    default: return ds4_gpu_add_tensor(s->cur, s->in, s->in2, SB_EMBD);
    }
}

static uint32_t store_bf16_width(const store_bf16_state *s, int op, int variant) {
    static const uint32_t norm_widths[] = {SB_EMBD, 1024, 512, SB_EMBD};
    return op == 0 ? s->q8_out[variant] : op == 1 ? norm_widths[variant] :
           op == 4 ? SB_EMBD * SB_HC : op == 5 ? SB_FF : SB_EMBD;
}

static int store_bf16_run(store_bf16_state *s, int op, int variant, int mode,
                          const float *in_place, float *result, int *taken) {
    const uint32_t width = store_bf16_width(s, op, variant);
    CHECK(ds4_gpu_tensor_fill_f32(s->out, NAN, SB_EMBD * SB_HC));
    s->cur = ds4_gpu_tensor_view(s->out, 0, (uint64_t)width * 4);
    CHECK(s->cur);
    if (in_place) CHECK(ds4_gpu_tensor_write(s->cur, 0, in_place, (uint64_t)width * 4));
    CHECK(ds4_gpu_begin_commands());
    int ok = 1;
    if (mode == 1) {
        ds4_gpu_core_store_bf16_begin();
        ok = store_bf16_call(s, op, variant);
        *taken = ds4_gpu_core_store_bf16_end();
        if (ok && !*taken) ok = ds4_gpu_core_quantize(s->out, width, 1, DS4_GPU_ACT_BF16);
    } else {
        ok = store_bf16_call(s, op, variant) &&
             (mode == 2 || ds4_gpu_core_quantize(s->out, width, 1, DS4_GPU_ACT_BF16));
    }
    CHECK(ds4_gpu_end_commands() && ok);
    ds4_gpu_tensor_free(s->cur);
    s->cur = NULL;
    CHECK(ds4_gpu_tensor_read(s->out, 0, result, (uint64_t)width * 4));
    return 1;
}

static int check_store_bf16_qb(void) {
    enum { IN = 1280, OUT = 32768, ROUNDS = 64 };
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    uint64_t bytes = (uint64_t)IN / 32 * OUT * sizeof(q8_block);
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    q8_block *w = model;
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    for (uint64_t i = 0; i < (uint64_t)IN / 32 * OUT; i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *x = malloc(IN * 4), *a = malloc((size_t)OUT * 4), *b = malloc((size_t)OUT * 4);
    ds4_gpu_tensor *in = upload(NULL, IN * 4), *ref = upload(NULL, (uint64_t)OUT * 4), *got = upload(NULL, (uint64_t)OUT * 4);
    CHECK(x && a && b && in && ref && got);
    static const uint32_t rows[] = {OUT, 40 * 512, 24 * 512, 16 * 512, 8 * 512};
    const uint64_t row_bytes = (uint64_t)IN / 32 * sizeof(q8_block);
    uint32_t parted = 0, taken_all = 1;
    uint64_t values = 0;
    for (uint32_t round = 0; round < ROUNDS; round++) {
        for (int i = 0; i < IN; i++) x[i] = random_value() * 0.5f + random_value() * 1.0e-3f;
        CHECK(ds4_gpu_tensor_write(in, 0, x, IN * 4));
        for (unsigned k = 0; k < sizeof(rows) / sizeof(*rows); k++) {
            const uint32_t n = rows[k];
            const uint64_t off = (uint64_t)(OUT - n) / 2 / 512 * 512 * row_bytes;
            CHECK(ds4_gpu_tensor_fill_f32(ref, NAN, OUT) && ds4_gpu_tensor_fill_f32(got, NAN, OUT));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_matmul_q8_0_tensor(ref, model, bytes, off, IN, n, in, 1) &&
                  ds4_gpu_core_quantize(ref, n, 1, DS4_GPU_ACT_BF16));
            ds4_gpu_core_store_bf16_begin();
            const int ok = ds4_gpu_matmul_q8_0_tensor(got, model, bytes, off, IN, n, in, 1);
            const int taken = ds4_gpu_core_store_bf16_end();
            CHECK(ok && (taken || ds4_gpu_core_quantize(got, n, 1, DS4_GPU_ACT_BF16)));
            taken_all &= taken != 0;
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(ref, 0, a, (uint64_t)n * 4) && ds4_gpu_tensor_read(got, 0, b, (uint64_t)n * 4));
            for (uint32_t i = 0; i < n; i++) parted += memcmp(a + i, b + i, 4) != 0;
            values += n;
        }
    }
    fprintf(stderr, "store bf16 q_b (1280 -> 32768 and a rank's slices), %u rounds, %llu values: %u parted, %s\n",
            ROUNDS, (unsigned long long)values, parted, taken_all ? "rounded by its own store" : "NOT taken");
    CHECK(parted == 0 && taken_all);
    ds4_gpu_tensor_free(in); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(got);
    free(x); free(a); free(b); free(model);
    return 1;
}

static uint32_t fusion_partings(ds4_gpu_tensor *a, ds4_gpu_tensor *b, uint32_t n);

static int check_routed_pack2(void) {
    enum { E = 16, S = 6, ROUNDS = 64 };
    const bool v4 = getenv("DS4_TEST_ROUTED_SHAPE") && !strcmp(getenv("DS4_TEST_ROUTED_SHAPE"), "v4");
    const uint32_t K = v4 ? 4096 : 5120, F = v4 ? 2048 : 2304;
    const uint64_t g_row = K / 256 * 66, g_exp = (uint64_t)F * g_row, d_row = F / 256 * 84, d_exp = (uint64_t)K * d_row;
    const uint64_t off_g = 0, off_u = E * g_exp, off_d = 2 * E * g_exp, total = off_d + E * d_exp;
    const uint64_t bytes = (total + getpagesize() - 1) / getpagesize() * getpagesize();
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    for (uint64_t i = 0; i < total; i++) model[i] = (uint8_t)(random_value() * 8192);
    for (uint64_t b = 0; b < 2 * E * g_exp / 66; b++) { __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 7)); memcpy(model + off_g + b * 66, &d, 2); }
    for (uint64_t b = 0; b < E * d_exp / 84; b++) {
        __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 5)), m = (__fp16)1e-3f;
        memcpy(model + off_d + b * 84 + 80, &d, 2); memcpy(model + off_d + b * 84 + 82, &m, 2);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, K * 4), *gate = upload(NULL, S * F * 4), *up = upload(NULL, S * F * 4);
    ds4_gpu_tensor *mid = upload(NULL, S * F * 4), *experts = upload(NULL, S * K * 4);
    ds4_gpu_tensor *out_a = upload(NULL, K * 4), *out_b = upload(NULL, K * 4), *mid_a = upload(NULL, S * F * 4);
    ds4_gpu_tensor *sel = upload(NULL, S * 4), *wts = upload(NULL, S * 4);
    float *h = malloc(K * 4), *ha = malloc((size_t)S * F * 4), *hb = malloc((size_t)S * F * 4);
    CHECK(x && gate && up && mid && experts && out_a && out_b && mid_a && sel && wts && h && ha && hb);
    uint32_t parted_out = 0, parted_mid = 0;
    for (uint32_t round = 0; round < ROUNDS; round++) {
        for (int i = 0; i < (int)K; i++) h[i] = random_value() * 0.4f;
        int32_t ids[S]; float w[S];
        for (int i = 0; i < S; i++) {
            int dup; do { ids[i] = (int32_t)((uint32_t)(random_value() * 8192 + 40000) % E); dup = 0;
                          for (int j = 0; j < i; j++) dup |= ids[j] == ids[i]; } while (dup);
            w[i] = 0.1f + 0.05f * (float)i;
        }
        CHECK(ds4_gpu_tensor_write(x, 0, h, K * 4) && ds4_gpu_tensor_write(sel, 0, ids, sizeof(ids)) &&
              ds4_gpu_tensor_write(wts, 0, w, sizeof(w)));
        for (int pack2 = 0; pack2 < 2; pack2++) {
            if (pack2) unsetenv("DS4_METAL_DISABLE_M5_IQ2_PAIR_PACK2");
            else setenv("DS4_METAL_DISABLE_M5_IQ2_PAIR_PACK2", "1", 1);
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_routed_moe_one_tensor(pack2 ? out_b : out_a, gate, up, mid, experts, model, bytes,
                  off_g, off_u, off_d, 16u, 10u, g_exp, g_row, d_exp, d_row, K, F, K, sel, wts, E, S, 10.0f, x,
                  NULL, 3u, true));
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(mid, 0, pack2 ? hb : ha, (uint64_t)S * F * 4));
        }
        unsetenv("DS4_METAL_DISABLE_M5_IQ2_PAIR_PACK2");
        parted_out += fusion_partings(out_a, out_b, K);
        for (int i = 0; i < (int)(S * F); i++) parted_mid += memcmp(ha + i, hb + i, 4) != 0;
    }
    fprintf(stderr, "%s routed experts on the pack2 pair against the plain pair, %u rounds: sums %u of %u parted, "
                    "mids %u of %u\n", v4 ? "V4" : "V4.1", ROUNDS, parted_out, ROUNDS * K, parted_mid, ROUNDS * S * F);
    CHECK(parted_out == 0 && parted_mid == 0);
    ds4_gpu_tensor *all[] = {x, gate, up, mid, experts, out_a, out_b, mid_a, sel, wts};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(ha); free(hb); free(model);
    return 1;
}

static int check_routed_rows_at(uint32_t tp_world, uint32_t tp_rank, uint32_t first_rows);
static int check_routed_rows(void) { return check_routed_rows_at(1, 0, 2u); }
static int check_routed_rows_tp(void) {
    static const uint32_t worlds[][2] = {{2, 0}, {2, 1}, {3, 0}, {3, 1}, {3, 2}};
    setenv("DS4_METAL_TP_ROUTED_ROWS", "1", 1);
    int ok = 1;
    for (unsigned w = 0; ok && w < sizeof(worlds) / sizeof(*worlds); w++) {
        fprintf(stderr, "rank %u of %u:\n", worlds[w][1], worlds[w][0]);
        ok = check_routed_rows_at(worlds[w][0], worlds[w][1], 2u);
    }
    static const uint32_t slots2[] = {4, 2}, slots3[] = {3, 2, 1};
    for (unsigned w = 0; ok && w < sizeof(worlds) / sizeof(*worlds); w++) {
        fprintf(stderr, "rank %u of %u, experts by slot:\n", worlds[w][1], worlds[w][0]);
        ds4_gpu_tp_set_expert_slots(worlds[w][0] == 2u ? slots2 : slots3, worlds[w][0]);
        ok = check_routed_rows_at(worlds[w][0], worlds[w][1], 1u);
        ds4_gpu_tp_set_expert_slots(NULL, 0);
    }
    return ok;
}
static int check_routed_rows_at(uint32_t tp_world, uint32_t tp_rank, uint32_t first_rows) {
    enum { E = 24, S = 6, RMAX = 8, ROUNDS = 16, REPS = 7 };
    const uint32_t K = 5120, F = 2304;
    int ok_all = 1;
    if (tp_world > 1) CHECK(ds4_gpu_tp_init(tp_rank, tp_world, NULL, 0, 0, 0, NULL, NULL));
    for (int mx = 0; mx < 2; mx++) {
        const uint32_t gt = mx ? 39u : 16u, dt = mx ? 39u : 10u;
        const uint64_t g_row = mx ? K / 32 * 17 : K / 256 * 66, g_exp = (uint64_t)F * g_row;
        const uint64_t d_row = mx ? F / 32 * 17 : F / 256 * 84, d_exp = (uint64_t)K * d_row;
        const uint64_t off_g = 0, off_u = E * g_exp, off_d = 2 * E * g_exp, total = off_d + E * d_exp;
        const uint64_t bytes = (total + getpagesize() - 1) / getpagesize() * getpagesize();
        uint8_t *model = NULL;
        CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
        uint64_t st = 0x9e3779b97f4a7c15ull + (uint64_t)mx;
        for (uint64_t i = 0; i + 8 <= bytes; i += 8) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            memcpy(model + i, &st, 8);
        }
        if (mx) {
            for (uint64_t b = 0; b < total / 17; b++) model[b * 17] = (uint8_t)(120 + b % 8);
        } else {
            for (uint64_t b = 0; b < 2 * E * g_exp / 66; b++) { __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 7)); memcpy(model + off_g + b * 66, &d, 2); }
            for (uint64_t b = 0; b < E * d_exp / 84; b++) {
                __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 5)), m = (__fp16)1e-3f;
                memcpy(model + off_d + b * 84 + 80, &d, 2); memcpy(model + off_d + b * 84 + 82, &m, 2);
            }
        }
        CHECK(ds4_gpu_set_model_map(model, bytes));
        ds4_gpu_tensor *x = upload(NULL, (uint64_t)RMAX * K * 4), *sel = upload(NULL, RMAX * S * 4);
        ds4_gpu_tensor *wts = upload(NULL, RMAX * S * 4);
        ds4_gpu_tensor *gate = upload(NULL, (uint64_t)RMAX * S * F * 4), *up = upload(NULL, (uint64_t)RMAX * S * F * 4);
        ds4_gpu_tensor *mid1 = upload(NULL, (uint64_t)RMAX * S * F * 4), *midr = upload(NULL, (uint64_t)RMAX * S * F * 4);
        ds4_gpu_tensor *experts = upload(NULL, (uint64_t)RMAX * S * K * 4);
        ds4_gpu_tensor *out1 = upload(NULL, (uint64_t)RMAX * K * 4), *outr = upload(NULL, (uint64_t)RMAX * K * 4);
        float *h = malloc((size_t)RMAX * K * 4);
        CHECK(x && sel && wts && gate && up && mid1 && midr && experts && out1 && outr && h);
        uint64_t parted_out = 0, parted_mid = 0, values = 0;
        double t1[REPS], tr[REPS], one_us = 0, rows_us = 0;
        for (uint32_t n = first_rows; n <= RMAX; n++) {
            for (uint32_t round = 0; round < ROUNDS; round++) {
                for (uint32_t i = 0; i < n * K; i++) h[i] = random_value() * 0.4f;
                int32_t ids[RMAX * S]; float w[RMAX * S];
                for (uint32_t r = 0; r < n; r++)
                    for (int i = 0; i < S; i++) {
                        int dup; do { ids[r * S + i] = (int32_t)((uint32_t)(random_value() * 8192 + 40000) % E); dup = 0;
                                      for (int j = 0; j < i; j++) dup |= ids[r * S + j] == ids[r * S + i]; } while (dup);
                        w[r * S + i] = 0.1f + 0.05f * (float)i + 0.01f * (float)r;
                    }
                CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * K * 4) &&
                      ds4_gpu_tensor_write(sel, 0, ids, (uint64_t)n * S * 4) &&
                      ds4_gpu_tensor_write(wts, 0, w, (uint64_t)n * S * 4));
                CHECK(ds4_gpu_tensor_fill_f32(out1, NAN, n * K) && ds4_gpu_tensor_fill_f32(outr, NAN, n * K) &&
                      ds4_gpu_tensor_fill_f32(mid1, NAN, n * S * F) && ds4_gpu_tensor_fill_f32(midr, NAN, n * S * F));
                const bool timed = round == 0;
                for (int rep = timed ? -2 : REPS - 1; rep < REPS; rep++) {
                    double b0 = monotonic_seconds();
                    CHECK(ds4_gpu_begin_commands());
                    for (uint32_t r = 0; r < n; r++) {
                        ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * K * 4, (uint64_t)K * 4);
                        ds4_gpu_tensor *sr = ds4_gpu_tensor_view(sel, (uint64_t)r * S * 4, (uint64_t)S * 4);
                        ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wts, (uint64_t)r * S * 4, (uint64_t)S * 4);
                        ds4_gpu_tensor *mr = ds4_gpu_tensor_view(mid1, (uint64_t)r * S * F * 4, (uint64_t)S * F * 4);
                        ds4_gpu_tensor *orr = ds4_gpu_tensor_view(out1, (uint64_t)r * K * 4, (uint64_t)K * 4);
                        CHECK(xr && sr && wr && mr && orr &&
                              ds4_gpu_routed_moe_one_tensor(orr, gate, up, mr, experts, model, bytes, off_g, off_u, off_d,
                                  gt, dt, g_exp, g_row, d_exp, d_row, K, F, K, sr, wr, E, S, 10.0f, xr, NULL, 3u, true));
                        ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(sr); ds4_gpu_tensor_free(wr);
                        ds4_gpu_tensor_free(mr); ds4_gpu_tensor_free(orr);
                    }
                    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                    if (rep >= 0 && timed) t1[rep] = (monotonic_seconds() - b0) * 1e6;
                    b0 = monotonic_seconds();
                    CHECK(ds4_gpu_begin_commands());
                    const int rc = ds4_gpu_routed_moe_rows_tensor(outr, gate, up, midr, experts, model, bytes, off_g,
                        off_u, off_d, gt, dt, g_exp, g_row, d_exp, d_row, K, F, K, sel, wts, E, S, 10.0f, x, NULL,
                        3u, true, n);
                    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                    if (!rc) {
                        fprintf(stderr, "V4.1%s routed experts' rows form refused %u rows\n", mx ? " MXFP4" : "", n);
                        return 0;
                    }
                    if (rep >= 0 && timed) tr[rep] = (monotonic_seconds() - b0) * 1e6;
                }
                parted_out += fusion_partings(out1, outr, n * K);
                parted_mid += fusion_partings(mid1, midr, n * S * F);
                values += (uint64_t)n * K;
            }
            for (int a = 1; a < REPS; a++)
                for (int b = a; b > 0; b--) {
                    if (t1[b] < t1[b - 1]) { const double q = t1[b]; t1[b] = t1[b - 1]; t1[b - 1] = q; }
                    if (tr[b] < tr[b - 1]) { const double q = tr[b]; tr[b] = tr[b - 1]; tr[b - 1] = q; }
                }
            one_us = t1[REPS / 2]; rows_us = tr[REPS / 2];
            fprintf(stderr, "V4.1%s routed experts, %u rows: %u one-row calls %.1f us, one rows call %.1f us\n",
                    mx ? " MXFP4" : "", n, n, one_us, rows_us);
        }
        fprintf(stderr, "V4.1%s routed experts' rows form against one-row calls, %u-%u rows, %u rounds: sums %llu of "
                        "%llu values parted, mids %llu\n", mx ? " MXFP4" : "", first_rows, RMAX, ROUNDS,
                (unsigned long long)parted_out, (unsigned long long)values, (unsigned long long)parted_mid);
        ok_all &= parted_out == 0 && parted_mid == 0;
        ds4_gpu_tensor *all[] = {x, sel, wts, gate, up, mid1, midr, experts, out1, outr};
        for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
        free(h); free(model);
    }
    if (tp_world > 1) ds4_gpu_tp_shutdown();
    return ok_all;
}

static int check_router_rows(void) {
    enum { K = 5120, NE = 384, U = 6, RMAX = 8, ROUNDS = 16 };
    const uint64_t bytes = (uint64_t)getpagesize() * ((NE * 4 + getpagesize() - 1) / getpagesize());
    float *bias = NULL;
    CHECK(posix_memalign((void **)&bias, getpagesize(), bytes) == 0);
    for (int e = 0; e < NE; e++) bias[e] = (e % 7) * 0.03125f - 0.09375f;
    CHECK(ds4_gpu_set_model_map(bias, bytes));
    uint16_t *w = malloc((size_t)K * NE * 2);
    float *h = malloc((size_t)RMAX * K * 4);
    CHECK(w && h);
    for (uint64_t i = 0; i < (uint64_t)K * NE; i++) {
        const float v = random_value() * 0.004f;
        uint32_t u; memcpy(&u, &v, 4); w[i] = (uint16_t)(u >> 16);
    }
    ds4_gpu_tensor *w16 = upload(w, (size_t)K * NE * 2), *x = upload(NULL, (size_t)RMAX * K * 4);
    ds4_gpu_tensor *lg1 = upload(NULL, RMAX * NE * 4), *lgr = upload(NULL, RMAX * NE * 4);
    ds4_gpu_tensor *pr1 = upload(NULL, RMAX * NE * 4), *prr = upload(NULL, RMAX * NE * 4);
    ds4_gpu_tensor *se1 = upload(NULL, RMAX * U * 4), *ser = upload(NULL, RMAX * U * 4);
    ds4_gpu_tensor *wt1 = upload(NULL, RMAX * U * 4), *wtr = upload(NULL, RMAX * U * 4);
    CHECK(w16 && x && lg1 && lgr && pr1 && prr && se1 && ser && wt1 && wtr);
    uint64_t parted = 0, values = 0;
    for (uint32_t n = 2; n <= RMAX; n++)
        for (uint32_t round = 0; round < ROUNDS; round++) {
            for (uint32_t i = 0; i < n * K; i++) h[i] = random_value() * 0.5f;
            CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * K * 4));
            ds4_gpu_tensor *all[] = {lg1, lgr, pr1, prr, se1, ser, wt1, wtr};
            for (unsigned k = 0; k < 8; k++) CHECK(ds4_gpu_tensor_fill_f32(all[k], NAN, k < 4 ? n * NE : n * U));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * K * 4, K * 4);
                ds4_gpu_tensor *lr = ds4_gpu_tensor_view(lg1, (uint64_t)r * NE * 4, NE * 4);
                ds4_gpu_tensor *pv = ds4_gpu_tensor_view(pr1, (uint64_t)r * NE * 4, NE * 4);
                ds4_gpu_tensor *sv = ds4_gpu_tensor_view(se1, (uint64_t)r * U * 4, U * 4);
                ds4_gpu_tensor *wv = ds4_gpu_tensor_view(wt1, (uint64_t)r * U * 4, U * 4);
                CHECK(xr && lr && pv && sv && wv && ds4_gpu_matmul_bf16w_tensor(lr, w16, K, NE, xr) &&
                      ds4_gpu_router_select_tensor(sv, wv, pv, bias, bytes, 0, 0, 0, 0, NE, U, 1.5f, 0, 0, true, false, lr));
                ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(lr); ds4_gpu_tensor_free(pv);
                ds4_gpu_tensor_free(sv); ds4_gpu_tensor_free(wv);
            }
            CHECK(ds4_gpu_matmul_bf16w_rows_tensor(lgr, w16, K, NE, x, n));
            CHECK(ds4_gpu_router_select_rows_tensor(ser, wtr, prr, bias, bytes, 0, true, NE, U, 1.5f, lgr, n));
            CHECK(ds4_gpu_end_commands());
            parted += fusion_partings(lg1, lgr, n * NE) + fusion_partings(pr1, prr, n * NE) +
                      fusion_partings(se1, ser, n * U) + fusion_partings(wt1, wtr, n * U);
            values += (uint64_t)n * (2 * NE + 2 * U);
        }
    fprintf(stderr, "V4.1 router's rows forms against one-row calls (5120 -> 384, six used), 2-%u rows, %u rounds: "
                    "%llu of %llu values parted\n", RMAX, ROUNDS, (unsigned long long)parted, (unsigned long long)values);
    ds4_gpu_tensor *all[] = {w16, x, lg1, lgr, pr1, prr, se1, ser, wt1, wtr};
    for (unsigned k = 0; k < 10; k++) ds4_gpu_tensor_free(all[k]);
    free(w); free(h); free(bias);
    return parted == 0;
}

static int fusion_compare(const char *what, ds4_gpu_tensor *a, ds4_gpu_tensor *b, uint32_t n);
static int check_attn_rows(void) {
    enum { HMAX = 64, D = 512, CAP = 128, C = 2048, RMAX = 8 };
    const uint32_t rounds = getenv("DS4_TEST_ATTN_ROWS_ROUNDS") ? (uint32_t)atoi(getenv("DS4_TEST_ATTN_ROWS_ROUNDS")) : 3u;
    const uint64_t bytes = (uint64_t)getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    float *sinks = model;
    for (int h = 0; h < HMAX; h++) sinks[h] = random_value() * 2.0f - 1.0f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *ring = upload(NULL, (uint64_t)CAP * D * 4), *ring_ref = upload(NULL, (uint64_t)CAP * D * 4);
    ds4_gpu_tensor *fresh = upload(NULL, (uint64_t)RMAX * D * 4), *comp = upload(NULL, (uint64_t)C * D * 4);
    ds4_gpu_tensor *q = upload(NULL, (uint64_t)RMAX * HMAX * D * 4), *ids = upload(NULL, (uint64_t)RMAX * 512 * 4);
    ds4_gpu_tensor *h1 = upload(NULL, (uint64_t)RMAX * HMAX * D * 4), *hr = upload(NULL, (uint64_t)RMAX * HMAX * D * 4);
    ds4_gpu_tensor *q1 = upload(NULL, (uint64_t)RMAX * HMAX * D * 4), *k1 = upload(NULL, (uint64_t)RMAX * D * 4);
    ds4_gpu_tensor *win = upload(NULL, (uint64_t)CAP * D * 4);
    ds4_gpu_tensor *comp4 = upload(NULL, (uint64_t)C * DS4_GPU_FP4_E4M3_ROW512_BYTES);
    ds4_gpu_tensor *hr4 = upload(NULL, (uint64_t)RMAX * HMAX * D * 4);
    uint64_t packed_parted = 0;
    float *hbuf = malloc((size_t)RMAX * HMAX * D * 4);
    int32_t *hid = malloc((size_t)RMAX * 512 * 4);
    CHECK(ring && ring_ref && fresh && comp && q && ids && h1 && hr && q1 && k1 && win && hbuf && hid &&
          comp4 && hr4);
    static const uint32_t positions[] = {127, 300, 4095, 70000};
    static const uint32_t selected[] = {512, 100};
    uint64_t values = 0, parted = 0, front_values = 0, front_parted = 0;
    int refused = 0, back_unused = 0;
    static const uint32_t shares[][2] = {{64, 0}, {40, 0}, {24, 40}};
    for (unsigned sh = 0; sh < sizeof(shares) / sizeof(*shares); sh++)
    for (uint32_t round = 0; round < rounds; round++)
    for (unsigned ip = 0; ip < sizeof(positions) / sizeof(*positions); ip++)
    for (unsigned is = 0; is < 2; is++)
    for (uint32_t n = 2; n <= RMAX; n++) {
        const uint32_t pos0 = positions[ip], A = selected[is];
        const uint32_t H = shares[sh][0];
        const uint64_t sk = (uint64_t)shares[sh][1] * sizeof(float);
        for (uint32_t i = 0; i < CAP * D; i++) hbuf[i] = random_value() * 2.0f - 1.0f;
        CHECK(ds4_gpu_tensor_write(ring, 0, hbuf, (uint64_t)CAP * D * 4) &&
              ds4_gpu_tensor_write(ring_ref, 0, hbuf, (uint64_t)CAP * D * 4));
        for (uint32_t i = 0; i < n * D; i++) hbuf[i] = random_value() * 2.0f - 1.0f;
        CHECK(ds4_gpu_tensor_write(fresh, 0, hbuf, (uint64_t)n * D * 4));
        if (round == 0 && ip == 0 && is == 0 && n == 2) {
            for (uint32_t i = 0; i < C * D; i++) hbuf[i % (RMAX * H * D)] = random_value() * 2.0f - 1.0f;
            float *cb = malloc((size_t)C * D * 4);
            CHECK(cb);
            for (uint32_t i = 0; i < C * D; i++) cb[i] = random_value() * 2.0f - 1.0f;
            CHECK(ds4_gpu_tensor_write(comp, 0, cb, (uint64_t)C * D * 4));
            free(cb);
            CHECK(ds4_gpu_core_quantize_pack(comp, D, C, DS4_GPU_ACT_FP4_E4M3, comp4, 0) &&
                  ds4_gpu_core_quantize(comp, D, C, DS4_GPU_ACT_FP4_E4M3));
        }
        for (uint32_t i = 0; i < n * H * D; i++) hbuf[i] = random_value() * 0.5f;
        CHECK(ds4_gpu_tensor_write(q, 0, hbuf, (uint64_t)n * H * D * 4));
        for (uint32_t r = 0; r < n; r++)
            for (uint32_t k = 0; k < 512; k++) hid[r * 512 + k] = (int32_t)(k < A ? (uint32_t)(random_value() * 8192) % C : 0);
        CHECK(ds4_gpu_tensor_write(ids, 0, hid, (uint64_t)n * 512 * 4));
        CHECK(ds4_gpu_tensor_fill_f32(h1, NAN, n * H * D) && ds4_gpu_tensor_fill_f32(hr, NAN, n * H * D));
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < n; r++) {
            const uint32_t pos = pos0 + r;
            ds4_gpu_tensor *fr = ds4_gpu_tensor_view(fresh, (uint64_t)r * D * 4, D * 4);
            ds4_gpu_tensor *qr = ds4_gpu_tensor_view(q, (uint64_t)r * H * D * 4, (uint64_t)H * D * 4);
            ds4_gpu_tensor *hv = ds4_gpu_tensor_view(h1, (uint64_t)r * H * D * 4, (uint64_t)H * D * 4);
            ds4_gpu_tensor *iv = ds4_gpu_tensor_view(ids, (uint64_t)r * 512 * 4, 512 * 4);
            CHECK(fr && qr && hv && iv);
            CHECK(ds4_gpu_tensor_copy(ring_ref, (uint64_t)(pos % CAP) * D * 4, fr, 0, D * 4));
            CHECK(ds4_gpu_dsv41_reduce_heads_back(D, H, pos, true));
            CHECK(ds4_gpu_attention_decode_heads_gather_tensor(hv, model, bytes, sk, qr, ring_ref, CAP, CAP,
                  (pos + 1u - CAP) % CAP, comp, DS4_GPU_COMP_KV_F32, C, iv, A, H, D));
            if (!ds4_gpu_attention_decode_reduce_epilogue_used()) {
                back_unused++;
                CHECK(ds4_gpu_dsv41_heads_round_unrope(hv, D, H, pos, true) > 0);
            }
            ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
            ds4_gpu_tensor_free(fr); ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(hv); ds4_gpu_tensor_free(iv);
        }
        CHECK(ds4_gpu_dsv41_reduce_heads_back_rows(D, H, pos0, n, true));
        const int rc = ds4_gpu_attention_decode_heads_gather_rows_tensor(hr, model, bytes, sk, q, ring, CAP, CAP, pos0,
            fresh, comp, DS4_GPU_COMP_KV_F32, C, ids, 512, A, H, D, n);
        int used = ds4_gpu_attention_decode_reduce_epilogue_used();
        ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
        if (rc == 1 && !used)
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *hv = ds4_gpu_tensor_view(hr, (uint64_t)r * H * D * 4, (uint64_t)H * D * 4);
                CHECK(hv && ds4_gpu_dsv41_heads_round_unrope(hv, D, H, pos0 + r, true) > 0);
                ds4_gpu_tensor_free(hv);
            }
        CHECK(ds4_gpu_end_commands());
        if (rc != 1) { refused++; continue; }
        if (!used) back_unused++;
        CHECK(ds4_gpu_tensor_fill_f32(hr4, NAN, n * H * D));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_dsv41_reduce_heads_back_rows(D, H, pos0, n, true));
        const int rc4 = ds4_gpu_attention_decode_heads_gather_rows_tensor(hr4, model, bytes, sk, q, ring, CAP, CAP,
            pos0, fresh, comp4, DS4_GPU_COMP_KV_FP4_E4M3, C, ids, 512, A, H, D, n);
        const int used4 = ds4_gpu_attention_decode_reduce_epilogue_used();
        ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
        if (rc4 == 1 && !used4)
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *hv = ds4_gpu_tensor_view(hr4, (uint64_t)r * H * D * 4, (uint64_t)H * D * 4);
                CHECK(hv && ds4_gpu_dsv41_heads_round_unrope(hv, D, H, pos0 + r, true) > 0);
                ds4_gpu_tensor_free(hv);
            }
        CHECK(ds4_gpu_end_commands() && rc4 == 1 && used4 == used);
        packed_parted += fusion_partings(hr, hr4, n * H * D);
        parted += fusion_partings(h1, hr, n * H * D);
        values += (uint64_t)n * H * D;
        if (round == 0 && ip == 0 && n == 2) CHECK(fusion_compare("attention rows", h1, hr, n * H * D));

        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_tensor_copy(q1, 0, q, 0, (uint64_t)n * H * D * 4) && ds4_gpu_tensor_copy(k1, 0, fresh, 0, (uint64_t)n * D * 4));
        for (uint32_t r = 0; r < n; r++) {
            ds4_gpu_tensor *qr = ds4_gpu_tensor_view(q1, (uint64_t)r * H * D * 4, (uint64_t)H * D * 4);
            ds4_gpu_tensor *kr = ds4_gpu_tensor_view(k1, (uint64_t)r * D * 4, D * 4);
            CHECK(qr && kr && ds4_gpu_dsv41_rope_qkv_fp8_store(qr, H, kr, win, (uint64_t)((pos0 + r) % CAP) * D * 4,
                                                                 D, pos0 + r, true) > 0);
            ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(kr);
        }
        CHECK(ds4_gpu_dsv41_rope_qkv_fp8_rows(q, H, fresh, NULL, D, pos0, n, true) > 0);
        CHECK(ds4_gpu_end_commands());
        front_parted += fusion_partings(q1, q, n * H * D) + fusion_partings(k1, fresh, n * D);
        front_values += (uint64_t)n * (H + 1) * D;
    }
    fprintf(stderr, "V4.1 verify attention over 2-%u rows against one row at a time (64 heads, and a rank's 40 and 24 from heads 0 and 40, x 512, windows of 128 "
                    "ending at %u positions, 512 and 100 selected rows), %u rounds: %llu of %llu values parted, %d calls "
                    "refused, %d backs outside the reduce; the rows front %llu of %llu values parted; from the "
                    "packed compressed rows %llu values parted from the f32 rows'\n",
            RMAX, (unsigned)(sizeof(positions) / sizeof(*positions)), rounds, (unsigned long long)parted,
            (unsigned long long)values, refused, back_unused, (unsigned long long)front_parted,
            (unsigned long long)front_values, (unsigned long long)packed_parted);
    ds4_gpu_tensor *all[] = {ring, ring_ref, fresh, comp, q, ids, h1, hr, q1, k1, win, comp4, hr4};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(hbuf); free(hid); free(model);
    return parted == 0 && refused == 0 && front_parted == 0 && packed_parted == 0 && values > 0;
}

static int check_attn_sessions(void) {
    enum { H = 64, D = 512, CAP = 128, C = 2048, RMAX = 8 };
    const uint64_t bytes = (uint64_t)getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    float *sinks = model;
    for (int h = 0; h < H; h++) sinks[h] = random_value() * 2.0f - 1.0f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    static const uint32_t positions[RMAX] = {60, 70000, 300, 499, 4095, 501, 900, 20001};
    ds4_gpu_tensor *ring[RMAX], *comp[RMAX], *comp4[RMAX], *ids[RMAX];
    ds4_gpu_tensor *q = upload(NULL, (uint64_t)RMAX * H * D * 4);
    ds4_gpu_tensor *h1 = upload(NULL, (uint64_t)RMAX * H * D * 4), *hs = upload(NULL, (uint64_t)RMAX * H * D * 4);
    float *buf = malloc((size_t)C * D * 4);
    int32_t *hid = malloc(512 * 4);
    CHECK(q && h1 && hs && buf && hid);
    uint32_t n_raw[RMAX], start[RMAX], comp_rows[RMAX], attended[RMAX];
    for (uint32_t r = 0; r < RMAX; r++) {
        const uint32_t pos = positions[r], published = (pos + 1u) / 2u;
        n_raw[r] = pos + 1u < CAP ? pos + 1u : CAP;
        start[r] = (pos + 1u - n_raw[r]) % CAP;
        comp_rows[r] = published < C ? published : C;
        attended[r] = comp_rows[r] < 512u ? comp_rows[r] : 512u;
        ring[r] = upload(NULL, (uint64_t)CAP * D * 4);
        comp[r] = upload(NULL, (uint64_t)C * D * 4);
        comp4[r] = upload(NULL, (uint64_t)C * DS4_GPU_FP4_E4M3_ROW512_BYTES);
        ids[r] = upload(NULL, 512u * 4u);
        CHECK(ring[r] && comp[r] && comp4[r] && ids[r]);
        for (uint32_t i = 0; i < CAP * D; i++) buf[i] = random_value() * 2.0f - 1.0f;
        CHECK(ds4_gpu_tensor_write(ring[r], 0, buf, (uint64_t)CAP * D * 4));
        for (uint32_t i = 0; i < C * D; i++) buf[i] = random_value() * 2.0f - 1.0f;
        CHECK(ds4_gpu_tensor_write(comp[r], 0, buf, (uint64_t)C * D * 4));
        CHECK(ds4_gpu_core_quantize_pack(comp[r], D, C, DS4_GPU_ACT_FP4_E4M3, comp4[r], 0) &&
              ds4_gpu_core_quantize(comp[r], D, C, DS4_GPU_ACT_FP4_E4M3));
        for (uint32_t k = 0; k < 512; k++)
            hid[k] = (int32_t)(k < attended[r] ? (uint32_t)(random_value() * 8192) % comp_rows[r] : 0);
        CHECK(ds4_gpu_tensor_write(ids[r], 0, hid, 512u * 4u));
    }
    typedef struct { uint32_t batch, n, rows[RMAX]; } row_map;
    static const row_map gapped[] = {{1, 1, {0}}, {2, 1, {1}}, {6, 3, {0, 2, 5}}, {8, 3, {1, 4, 7}}};
    enum { N_GAPPED = sizeof(gapped) / sizeof(gapped[0]) };
    row_map maps[2 * (RMAX - 1) + N_GAPPED];
    uint32_t n_maps = 0;
    for (int reversed = 0; reversed < 2; reversed++)
        for (uint32_t n = 2; n <= RMAX; n++, n_maps++) {
            maps[n_maps].batch = maps[n_maps].n = n;
            for (uint32_t e = 0; e < n; e++) maps[n_maps].rows[e] = reversed ? n - 1u - e : e;
        }
    for (uint32_t k = 0; k < N_GAPPED; k++) maps[n_maps++] = gapped[k];
    uint64_t values = 0, parted = 0;
    uint32_t most_groups = 0;
    for (int packed = 0; packed < 2; packed++)
    for (uint32_t mi = 0; mi < n_maps; mi++) {
        const row_map *map = &maps[mi];
        const uint32_t batch = map->batch, n = map->n;
        ds4_gpu_tensor *const *caches = packed ? comp4 : comp;
        const uint32_t format = packed ? DS4_GPU_COMP_KV_FP4_E4M3 : DS4_GPU_COMP_KV_F32;
        for (uint32_t i = 0; i < batch * H * D; i++) buf[i] = random_value() * 0.5f;
        CHECK(ds4_gpu_tensor_write(q, 0, buf, (uint64_t)batch * H * D * 4));
        CHECK(ds4_gpu_tensor_fill_f32(h1, NAN, RMAX * H * D) && ds4_gpu_tensor_fill_f32(hs, NAN, RMAX * H * D));
        uint32_t row_of[RMAX], pos[RMAX], e_raw[RMAX], e_start[RMAX], e_rows[RMAX], e_att[RMAX];
        ds4_gpu_tensor *e_ring[RMAX], *e_comp[RMAX], *e_ids[RMAX];
        for (uint32_t e = 0; e < n; e++) {
            const uint32_t r = map->rows[e];
            row_of[e] = r;
            pos[e] = positions[r];
            e_raw[e] = n_raw[r]; e_start[e] = start[r]; e_rows[e] = comp_rows[r]; e_att[e] = attended[r];
            e_ring[e] = ring[r]; e_comp[e] = caches[r]; e_ids[e] = ids[r];
        }
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t e = 0; e < n; e++) {
            const uint32_t r = map->rows[e];
            ds4_gpu_tensor *qr = ds4_gpu_tensor_view(q, (uint64_t)r * H * D * 4, (uint64_t)H * D * 4);
            ds4_gpu_tensor *hv = ds4_gpu_tensor_view(h1, (uint64_t)r * H * D * 4, (uint64_t)H * D * 4);
            CHECK(qr && hv && ds4_gpu_dsv41_reduce_heads_back(D, H, positions[r], true));
            CHECK(ds4_gpu_attention_decode_heads_gather_tensor(hv, model, bytes, 0, qr, ring[r], n_raw[r], CAP,
                  start[r], caches[r], format, comp_rows[r], ids[r], attended[r], H, D));
            CHECK(ds4_gpu_attention_decode_reduce_epilogue_used());
            ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
            ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(hv);
        }
        uint32_t groups = 0;
        CHECK(ds4_gpu_dsv41_reduce_heads_back_sessions(D, H, pos, n, true));
        const int rc = ds4_gpu_attention_decode_heads_gather_sessions_tensor(hs, model, bytes, 0, q, e_ring, e_raw,
            CAP, e_start, e_comp, format, e_rows, e_ids, e_att, row_of, H, D, n, &groups);
        CHECK(ds4_gpu_attention_decode_reduce_epilogue_used());
        ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
        CHECK(ds4_gpu_end_commands() && rc == 1 && groups > 0);
        if (groups > most_groups) most_groups = groups;
        const uint32_t map_parted = fusion_partings(h1, hs, batch * H * D);
        if (map_parted)
            fprintf(stderr, "FAIL V4.1 session attention, %s, %u of %u batch rows taken (first %u): %u of %u values "
                            "parted from each alone, untaken rows left poisoned\n", packed ? "packed" : "f32", n,
                    batch, map->rows[0], map_parted, batch * H * D);
        parted += map_parted;
        values += (uint64_t)batch * H * D;
    }
    fprintf(stderr, "V4.1 session attention over 2-%u distinct sessions (own windows, own compressed caches, f32 "
                    "and packed, rows in and out of batch order, positions 60 to 70000; a lone row, gapped maps "
                    "beside sessions at their first token) against each alone: %llu "
                    "of %llu values parted, up to %u flash dispatches a call\n",
            RMAX, (unsigned long long)parted, (unsigned long long)values, most_groups);
    for (uint32_t r = 0; r < RMAX; r++) {
        ds4_gpu_tensor_free(ring[r]); ds4_gpu_tensor_free(comp[r]); ds4_gpu_tensor_free(comp4[r]);
        ds4_gpu_tensor_free(ids[r]);
    }
    ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(h1); ds4_gpu_tensor_free(hs);
    free(buf); free(hid); free(model);
    return parted == 0 && values > 0;
}

static int check_seam_w32(void) {
    enum { E = 5120, HC = 4, N = E * HC, MIX = 24, RMAX = 8, ROUNDS = 8 };
    const uint64_t fn_off = 0, fn32_off = (uint64_t)N * MIX * 2, scale_off = fn32_off + (uint64_t)N * MIX * 4,
                   base_off = scale_off + 64, norm_off = base_off + 256;
    const uint64_t bytes = ((norm_off + E * 4) + getpagesize() - 1) / getpagesize() * getpagesize();
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    __fp16 *fn = (__fp16 *)model;
    float *fn32 = (float *)(model + fn32_off);
    for (uint64_t i = 0; i < (uint64_t)N * MIX; i++) { fn[i] = (__fp16)(random_value() * 0.01f); fn32[i] = (float)fn[i]; }
    float *sc = (float *)(model + scale_off), *bs = (float *)(model + base_off), *nw = (float *)(model + norm_off);
    sc[0] = 0.9f; sc[1] = 1.1f; sc[2] = 0.7f;
    for (int i = 0; i < MIX; i++) bs[i] = random_value() * 0.1f;
    for (int i = 0; i < E; i++) nw[i] = 1.0f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *res = upload(NULL, (uint64_t)RMAX * N * 4), *pre = upload(NULL, RMAX * MIX * 4);
    ds4_gpu_tensor *t16[4], *t1[4], *tr[4];
    const uint32_t width[4] = {MIX, E, E, MIX};
    for (int k = 0; k < 4; k++) {
        t16[k] = upload(NULL, (uint64_t)RMAX * width[k] * 4);
        t1[k] = upload(NULL, (uint64_t)RMAX * width[k] * 4);
        tr[k] = upload(NULL, (uint64_t)RMAX * width[k] * 4);
    }
    float *h = malloc((size_t)RMAX * N * 4), *hp = malloc(RMAX * MIX * 4);
    CHECK(res && pre && h && hp);
    uint64_t parted16 = 0, parted = 0, values = 0;
    int refused = 0;
    for (int form = 0; form < 2; form++) {
        const uint32_t stride = form ? MIX : HC;
        for (uint32_t n = 2; n <= RMAX; n++)
            for (uint32_t round = 0; round < ROUNDS; round++) {
                for (uint32_t i = 0; i < n * N; i++) h[i] = random_value() * 0.5f;
                for (uint32_t i = 0; i < n * stride; i++) hp[i] = 0.2f + 0.05f * (float)(i % 7);
                CHECK(ds4_gpu_tensor_write(res, 0, h, (uint64_t)n * N * 4) &&
                      ds4_gpu_tensor_write(pre, 0, hp, (uint64_t)n * stride * 4));
                for (int k = 0; k < 4; k++)
                    CHECK(ds4_gpu_tensor_fill_f32(t16[k], NAN, n * width[k]) &&
                          ds4_gpu_tensor_fill_f32(t1[k], NAN, n * width[k]) &&
                          ds4_gpu_tensor_fill_f32(tr[k], NAN, n * width[k]));
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t r = 0; r < n; r++) {
                    ds4_gpu_tensor *a[4], *v[4], *rv = ds4_gpu_tensor_view(res, (uint64_t)r * N * 4, (uint64_t)N * 4);
                    ds4_gpu_tensor *pv = ds4_gpu_tensor_view(pre, (uint64_t)r * stride * 4, (uint64_t)stride * 4);
                    for (int k = 0; k < 4; k++) {
                        a[k] = ds4_gpu_tensor_view(t16[k], (uint64_t)r * width[k] * 4, (uint64_t)width[k] * 4);
                        v[k] = ds4_gpu_tensor_view(t1[k], (uint64_t)r * width[k] * 4, (uint64_t)width[k] * 4);
                        CHECK(a[k] && v[k]);
                    }
                    CHECK(rv && pv);
                    CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(a[0], a[1], a[2], a[3], rv, pv, model, bytes, fn_off,
                          scale_off, base_off, norm_off, E, HC, 20, 1e-20f, 1e-6f, 1e-20f) == 1);
                    if (ds4_gpu_hc_seam_prev_pre_rbf16_w32_tensor(v[0], v[1], v[2], v[3], rv, pv, 0, model, bytes,
                          fn32_off, scale_off, base_off, norm_off, E, HC, 20, 1e-20f, 1e-6f, 1e-20f, 1) != 1) refused++;
                    for (int k = 0; k < 4; k++) { ds4_gpu_tensor_free(a[k]); ds4_gpu_tensor_free(v[k]); }
                    ds4_gpu_tensor_free(rv); ds4_gpu_tensor_free(pv);
                }
                const int rc = ds4_gpu_hc_seam_prev_pre_rbf16_w32_tensor(tr[0], tr[1], tr[2], tr[3], res, pre, stride,
                    model, bytes, fn32_off, scale_off, base_off, norm_off, E, HC, 20, 1e-20f, 1e-6f, 1e-20f, n);
                CHECK(ds4_gpu_end_commands());
                if (rc != 1) { refused++; continue; }
                for (int k = 0; k < 4; k++) {
                    parted16 += fusion_partings(t16[k], t1[k], n * width[k]);
                    parted += fusion_partings(t1[k], tr[k], n * width[k]);
                }
                values += (uint64_t)n * (2 * MIX + 2 * E);
            }
    }
    fprintf(stderr, "V4.1 HC seam with F32 mix weights (5120 x 4, the mix 20480 -> 24, F16 values), 2-%u rows, %u "
                    "rounds: one row against the F16 seam %llu of %llu values parted, the rows form against one-row "
                    "%llu parted, %d calls refused\n",
            RMAX, ROUNDS, (unsigned long long)parted16, (unsigned long long)values, (unsigned long long)parted, refused);
    for (int k = 0; k < 4; k++) { ds4_gpu_tensor_free(t16[k]); ds4_gpu_tensor_free(t1[k]); ds4_gpu_tensor_free(tr[k]); }
    ds4_gpu_tensor_free(res); ds4_gpu_tensor_free(pre);
    free(h); free(hp); free(model);
    return parted16 == 0 && parted == 0 && refused == 0 && values > 0;
}

static int check_seam_rows(void) {
    enum { E = 5120, HC = 4, N = E * HC, MIX = 24, RMAX = 8, ROUNDS = 8 };
    const uint64_t fn_off = 0, scale_off = (uint64_t)N * MIX * 2, base_off = scale_off + 64, norm_off = base_off + 256;
    const uint64_t bytes = ((norm_off + E * 4) + getpagesize() - 1) / getpagesize() * getpagesize();
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    __fp16 *fn = (__fp16 *)model;
    for (uint64_t i = 0; i < (uint64_t)N * MIX; i++) fn[i] = (__fp16)(random_value() * 0.01f);
    float *sc = (float *)(model + scale_off), *bs = (float *)(model + base_off), *nw = (float *)(model + norm_off);
    sc[0] = 0.9f; sc[1] = 1.1f; sc[2] = 0.7f;
    for (int i = 0; i < MIX; i++) bs[i] = random_value() * 0.1f;
    for (int i = 0; i < E; i++) nw[i] = 1.0f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *res = upload(NULL, (uint64_t)RMAX * N * 4), *pre = upload(NULL, RMAX * MIX * 4);
    ds4_gpu_tensor *t1[4], *tr[4];
    const uint32_t width[4] = {MIX, E, E, MIX};
    for (int k = 0; k < 4; k++) { t1[k] = upload(NULL, (uint64_t)RMAX * width[k] * 4); tr[k] = upload(NULL, (uint64_t)RMAX * width[k] * 4); }
    float *h = malloc((size_t)RMAX * N * 4), *hp = malloc(RMAX * MIX * 4);
    CHECK(res && pre && h && hp);
    uint64_t parted = 0, values = 0;
    int refused = 0;
    for (int form = 0; form < 2; form++) {
        const uint32_t stride = form ? MIX : HC;
        for (uint32_t n = 2; n <= RMAX; n++)
            for (uint32_t round = 0; round < ROUNDS; round++) {
                for (uint32_t i = 0; i < n * N; i++) h[i] = random_value() * 0.5f;
                for (uint32_t i = 0; i < n * stride; i++) hp[i] = 0.2f + 0.05f * (float)(i % 7);
                CHECK(ds4_gpu_tensor_write(res, 0, h, (uint64_t)n * N * 4) &&
                      ds4_gpu_tensor_write(pre, 0, hp, (uint64_t)n * stride * 4));
                for (int k = 0; k < 4; k++)
                    CHECK(ds4_gpu_tensor_fill_f32(t1[k], NAN, n * width[k]) && ds4_gpu_tensor_fill_f32(tr[k], NAN, n * width[k]));
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t r = 0; r < n; r++) {
                    ds4_gpu_tensor *v[4], *rv = ds4_gpu_tensor_view(res, (uint64_t)r * N * 4, (uint64_t)N * 4);
                    ds4_gpu_tensor *pv = ds4_gpu_tensor_view(pre, (uint64_t)r * stride * 4, (uint64_t)stride * 4);
                    for (int k = 0; k < 4; k++) v[k] = ds4_gpu_tensor_view(t1[k], (uint64_t)r * width[k] * 4, (uint64_t)width[k] * 4);
                    CHECK(rv && pv && v[0] && v[1] && v[2] && v[3]);
                    CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(v[0], v[1], v[2], v[3], rv, pv, model, bytes, fn_off,
                          scale_off, base_off, norm_off, E, HC, 20, 1e-20f, 1e-6f, 1e-20f) == 1);
                    for (int k = 0; k < 4; k++) ds4_gpu_tensor_free(v[k]);
                    ds4_gpu_tensor_free(rv); ds4_gpu_tensor_free(pv);
                }
                const int rc = ds4_gpu_hc_seam_prev_pre_rbf16_rows_tensor(tr[0], tr[1], tr[2], tr[3], res, pre, stride,
                    model, bytes, fn_off, scale_off, base_off, norm_off, E, HC, 20, 1e-20f, 1e-6f, 1e-20f, n);
                CHECK(ds4_gpu_end_commands());
                if (rc != 1) { refused++; continue; }
                for (int k = 0; k < 4; k++) parted += fusion_partings(t1[k], tr[k], n * width[k]);
                values += (uint64_t)n * (2 * MIX + 2 * E);
            }
    }
    fprintf(stderr, "V4.1 HC seam's rows form against one-row seams (5120 x 4, the mix 20480 -> 24), the pre four "
                    "and 24 floats a row, 2-%u rows, %u rounds: %llu of %llu values parted, %d calls refused\n",
            RMAX, ROUNDS, (unsigned long long)parted, (unsigned long long)values, refused);
    for (int k = 0; k < 4; k++) { ds4_gpu_tensor_free(t1[k]); ds4_gpu_tensor_free(tr[k]); }
    ds4_gpu_tensor_free(res); ds4_gpu_tensor_free(pre);
    free(h); free(hp); free(model);
    return parted == 0 && refused == 0;
}

static int check_qkv_norm_rows(void) {
    enum { QN = 1280, KN = 512, RMAX = 8, ROUNDS = 8 };
    const uint64_t bytes = (uint64_t)getpagesize() * (((QN + KN) * 4 + getpagesize() - 1) / getpagesize());
    float *wt = NULL;
    CHECK(posix_memalign((void **)&wt, getpagesize(), bytes) == 0);
    for (int i = 0; i < QN + KN; i++) wt[i] = 1.0f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(wt, bytes));
    ds4_gpu_tensor *q = upload(NULL, RMAX * QN * 4), *kv = upload(NULL, RMAX * KN * 4);
    ds4_gpu_tensor *q1 = upload(NULL, RMAX * QN * 4), *k1 = upload(NULL, RMAX * KN * 4);
    ds4_gpu_tensor *qr = upload(NULL, RMAX * QN * 4), *kr = upload(NULL, RMAX * KN * 4);
    float *h = malloc(RMAX * (QN + KN) * 4);
    CHECK(q && kv && q1 && k1 && qr && kr && h);
    uint64_t parted = 0, values = 0;
    for (uint32_t n = 2; n <= RMAX; n++)
        for (uint32_t round = 0; round < ROUNDS; round++) {
            for (uint32_t i = 0; i < n * (QN + KN); i++) h[i] = random_value() * 0.7f;
            CHECK(ds4_gpu_tensor_write(q, 0, h, (uint64_t)n * QN * 4) &&
                  ds4_gpu_tensor_write(kv, 0, h + n * QN, (uint64_t)n * KN * 4));
            CHECK(ds4_gpu_tensor_fill_f32(q1, NAN, n * QN) && ds4_gpu_tensor_fill_f32(qr, NAN, n * QN) &&
                  ds4_gpu_tensor_fill_f32(k1, NAN, n * KN) && ds4_gpu_tensor_fill_f32(kr, NAN, n * KN));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *qi = ds4_gpu_tensor_view(q, (uint64_t)r * QN * 4, QN * 4);
                ds4_gpu_tensor *ki = ds4_gpu_tensor_view(kv, (uint64_t)r * KN * 4, KN * 4);
                ds4_gpu_tensor *qo = ds4_gpu_tensor_view(q1, (uint64_t)r * QN * 4, QN * 4);
                ds4_gpu_tensor *ko = ds4_gpu_tensor_view(k1, (uint64_t)r * KN * 4, KN * 4);
                CHECK(qi && ki && qo && ko && ds4_gpu_core_qkv_rms_norm_rbf16_tensor(qo, qi, wt, bytes, 0, QN, ko, ki,
                      QN * 4, KN, 1e-20f));
                ds4_gpu_tensor_free(qi); ds4_gpu_tensor_free(ki); ds4_gpu_tensor_free(qo); ds4_gpu_tensor_free(ko);
            }
            CHECK(ds4_gpu_core_qkv_rms_norm_rows_rbf16_tensor(qr, q, wt, bytes, 0, QN, kr, kv, QN * 4, KN, n, 1e-20f));
            CHECK(ds4_gpu_end_commands());
            parted += fusion_partings(q1, qr, n * QN) + fusion_partings(k1, kr, n * KN);
            values += (uint64_t)n * (QN + KN);
        }
    fprintf(stderr, "V4.1 q/kv norms' rows form with the BF16 store against one-row calls (1280, 512), 2-%u rows, %u "
                    "rounds: %llu of %llu values parted\n", RMAX, ROUNDS, (unsigned long long)parted,
            (unsigned long long)values);
    ds4_gpu_tensor *all[] = {q, kv, q1, k1, qr, kr};
    for (int k = 0; k < 6; k++) ds4_gpu_tensor_free(all[k]);
    free(h); free(wt);
    return parted == 0;
}

static int check_routed_bw(void) {
    enum { SMAX = 8, CALLS = 40, REPS = 7 };
    const bool v4 = getenv("DS4_TEST_ROUTED_SHAPE") && !strcmp(getenv("DS4_TEST_ROUTED_SHAPE"), "v4");
    const uint32_t K = v4 ? 4096 : 5120, F = v4 ? 2048 : 2304, E = v4 ? 256 : 384;
    const char *se = getenv("DS4_TEST_ROUTED_S");
    const int S = se && atoi(se) >= 1 && atoi(se) <= SMAX ? atoi(se) : 6;
    const bool same = getenv("DS4_TEST_ROUTED_SAME") != NULL;
    const bool mx = getenv("DS4_TEST_ROUTED_FMT") && !strcmp(getenv("DS4_TEST_ROUTED_FMT"), "mxfp4");
    const uint32_t gt = mx ? 39u : 16u, dt = mx ? 39u : 10u;
    const uint64_t g_row = mx ? K / 32 * 17 : K / 256 * 66, g_exp = (uint64_t)F * g_row;
    const uint64_t d_row = mx ? F / 32 * 17 : F / 256 * 84, d_exp = (uint64_t)K * d_row;
    const uint64_t off_g = 0, off_u = E * g_exp, off_d = 2 * E * g_exp, total = off_d + E * d_exp;
    const uint64_t bytes = (total + getpagesize() - 1) / getpagesize() * getpagesize();
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    uint64_t st = 0x9e3779b97f4a7c15ull;
    for (uint64_t i = 0; i + 8 <= bytes; i += 8) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        memcpy(model + i, &st, 8);
    }
    if (mx) {
        for (uint64_t b = 0; b < total / 17; b++) model[b * 17] = (uint8_t)(120 + b % 8);
    } else {
        for (uint64_t b = 0; b < 2 * E * g_exp / 66; b++) { __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 7)); memcpy(model + off_g + b * 66, &d, 2); }
        for (uint64_t b = 0; b < E * d_exp / 84; b++) {
            __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 5)), m = (__fp16)1e-3f;
            memcpy(model + off_d + b * 84 + 80, &d, 2); memcpy(model + off_d + b * 84 + 82, &m, 2);
        }
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, K * 4), *gate = upload(NULL, SMAX * F * 4), *up = upload(NULL, SMAX * F * 4);
    ds4_gpu_tensor *mid = upload(NULL, SMAX * F * 4), *experts = upload(NULL, SMAX * K * 4), *out = upload(NULL, K * 4);
    ds4_gpu_tensor *wts = upload(NULL, SMAX * 4), *sel[CALLS];
    CHECK(x && gate && up && mid && experts && out && wts && ds4_gpu_tensor_fill_f32(x, 0.01f, K));
    float w[SMAX];
    for (int i = 0; i < SMAX; i++) w[i] = 0.1f + 0.05f * (float)i;
    CHECK(ds4_gpu_tensor_write(wts, 0, w, sizeof(w)));
    for (int c = 0; c < CALLS; c++) {
        int32_t ids[SMAX];
        for (int i = 0; i < S; i++) {
            if (same) { ids[i] = 7; continue; }
            int dup; do { ids[i] = (int32_t)((uint32_t)(random_value() * 8192 + 40000) * 2654435761u % E); dup = 0;
                          for (int j = 0; j < i; j++) dup |= ids[j] == ids[i]; } while (dup);
        }
        sel[c] = upload(NULL, (uint64_t)S * 4);
        CHECK(sel[c] && ds4_gpu_tensor_write(sel[c], 0, ids, (uint64_t)S * 4));
    }
    double t[REPS];
    for (int rep = -3; rep < REPS; rep++) {
        const double begin = monotonic_seconds();
        CHECK(ds4_gpu_begin_commands());
        for (int c = 0; c < CALLS; c++)
            CHECK(ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, experts, model, bytes, off_g, off_u, off_d,
                  gt, dt, g_exp, g_row, d_exp, d_row, K, F, K, sel[c], wts, E, S, 10.0f, x, NULL, 3u, true));
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        if (rep >= 0) t[rep] = (monotonic_seconds() - begin) * 1e6 / CALLS;
    }
    for (int a = 1; a < REPS; a++)
        for (int b = a; b > 0 && t[b] < t[b - 1]; b--) { const double tt = t[b]; t[b] = t[b - 1]; t[b - 1] = tt; }
    const double wb = (double)S * (2.0 * (double)g_exp + (double)d_exp);
    fprintf(stderr, "%s%s routed experts, %u a layer, %d %s a call: %.1f us a call (median of %d batches of %d), "
                    "%.0f GB/s of weights\n", v4 ? "V4" : "V4.1", mx ? " MXFP4" : "", E, S, same ? "of one cached expert" : "fresh", t[REPS / 2], REPS, CALLS,
            wb / t[REPS / 2] / 1e3);
    {
        const uint32_t rows = (uint32_t)((2.0 * S * (double)g_exp) / ((double)K / 32 * 34)) / 32 * 32;
        const uint64_t mb = (uint64_t)rows * (K / 32) * 34;
        CHECK((uint64_t)CALLS * mb <= bytes);
        double q[REPS];
        for (int rep = -3; rep < REPS; rep++) {
            const double begin = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < CALLS; c++)
                CHECK(ds4_gpu_matmul_q8_0_tensor(experts, model, bytes, (uint64_t)c * mb / 4096 * 4096, K, rows, x, 1));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            if (rep >= 0) q[rep] = (monotonic_seconds() - begin) * 1e6 / CALLS;
        }
        for (int a = 1; a < REPS; a++)
            for (int b = a; b > 0 && q[b] < q[b - 1]; b--) { const double tt = q[b]; q[b] = q[b - 1]; q[b - 1] = tt; }
        fprintf(stderr, "a Q8_0 matvec %u -> %u (%.1f MB), fresh a call: %.1f us, %.0f GB/s of weights\n", K, rows,
                (double)mb / 1e6, q[REPS / 2], (double)mb / q[REPS / 2] / 1e3);
    }
    const uint64_t cb = 1ull << 30;
    ds4_gpu_tensor *src = upload(NULL, cb), *dst = upload(NULL, cb);
    CHECK(src && dst && ds4_gpu_tensor_fill_f32(src, 1.0f, cb / 4));
    double c[REPS];
    for (int rep = -2; rep < REPS; rep++) {
        const double begin = monotonic_seconds();
        CHECK(ds4_gpu_begin_commands() && ds4_gpu_tensor_copy(dst, 0, src, 0, cb));
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        if (rep >= 0) c[rep] = monotonic_seconds() - begin;
    }
    for (int a = 1; a < REPS; a++)
        for (int b = a; b > 0 && c[b] < c[b - 1]; b--) { const double tt = c[b]; c[b] = c[b - 1]; c[b - 1] = tt; }
    fprintf(stderr, "a 1 GiB blit copy: %.2f ms, %.0f GB/s read, %.0f GB/s read and write\n", c[REPS / 2] * 1e3,
            (double)cb / c[REPS / 2] / 1e9, 2.0 * (double)cb / c[REPS / 2] / 1e9);
    ds4_gpu_tensor *all[] = {x, gate, up, mid, experts, out, wts, src, dst};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    for (int i = 0; i < CALLS; i++) ds4_gpu_tensor_free(sel[i]);
    free(model);
    return 1;
}

static int check_routed_spair(void) {
    enum { K = 5120, F = 2304, E = 384, S = 6, CALLS = 40, ROUNDS = 64, REPS = 8 };
    const uint64_t g_row = K / 256 * 66, g_exp = (uint64_t)F * g_row, d_row = F / 256 * 84, d_exp = (uint64_t)K * d_row;
    const uint64_t off_g = 0, off_u = E * g_exp, off_d = 2 * E * g_exp, off_s = off_d + E * d_exp;
    const uint64_t s_bytes = (uint64_t)K * (F / 32) * 34, s_stride = (s_bytes + 4095) / 4096 * 4096;
    const uint64_t total = off_s + CALLS * s_stride;
    const uint64_t bytes = (total + getpagesize() - 1) / getpagesize() * getpagesize();
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    uint64_t st = 0x2545f4914f6cdd1dull;
    for (uint64_t i = 0; i + 8 <= bytes; i += 8) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        memcpy(model + i, &st, 8);
    }
    for (uint64_t b = 0; b < 2 * E * g_exp / 66; b++) { __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 7)); memcpy(model + off_g + b * 66, &d, 2); }
    for (uint64_t b = 0; b < E * d_exp / 84; b++) {
        __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 5)), m = (__fp16)1e-3f;
        memcpy(model + off_d + b * 84 + 80, &d, 2); memcpy(model + off_d + b * 84 + 82, &m, 2);
    }
    for (int c = 0; c < CALLS; c++)
        for (uint64_t b = 0; b < s_bytes / 34; b++) {
            __fp16 d = (__fp16)(1e-3f + 1e-4f * (b % 3)); memcpy(model + off_s + c * s_stride + b * 34, &d, 2);
        }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, K * 4), *gate = upload(NULL, S * F * 4), *up = upload(NULL, S * F * 4);
    ds4_gpu_tensor *mid_a = upload(NULL, S * F * 4), *mid_b = upload(NULL, S * F * 4), *experts = upload(NULL, S * K * 4);
    ds4_gpu_tensor *smid = upload(NULL, F * 4), *routed = upload(NULL, K * 4), *wts = upload(NULL, S * 4), *sel[CALLS];
    ds4_gpu_tensor *shared_a = upload(NULL, K * 4), *block_a = upload(NULL, K * 4);
    ds4_gpu_tensor *shared_b = upload(NULL, K * 4), *block_b = upload(NULL, K * 4);
    float *h = malloc(K * 4), *ha = malloc((size_t)S * F * 4), *hb = malloc((size_t)S * F * 4);
    CHECK(x && gate && up && mid_a && mid_b && experts && smid && routed && wts && shared_a && block_a && shared_b &&
          block_b && h && ha && hb);
    for (int c = 0; c < CALLS; c++) {
        int32_t ids[S];
        for (int i = 0; i < S; i++) {
            int dup; do { ids[i] = (int32_t)((uint32_t)(random_value() * 8192 + 40000) * 2654435761u % E); dup = 0;
                          for (int j = 0; j < i; j++) dup |= ids[j] == ids[i]; } while (dup);
        }
        sel[c] = upload(NULL, sizeof(ids));
        CHECK(sel[c] && ds4_gpu_tensor_write(sel[c], 0, ids, sizeof(ids)));
    }
    float w[S];
    for (int i = 0; i < S; i++) w[i] = 0.1f + 0.05f * (float)i;
    CHECK(ds4_gpu_tensor_write(wts, 0, w, sizeof(w)));
#define ROUTED(c, o, m, a) ds4_gpu_routed_moe_one_tensor((o), gate, up, (m), experts, model, bytes, off_g, off_u, off_d, \
        16u, 10u, g_exp, g_row, d_exp, d_row, K, F, K, sel[c], wts, E, S, 10.0f, x, (a), 3u, true)
#define TODAY(c) (ROUTED(c, routed, mid_a, NULL) && \
        ds4_gpu_shared_down_add_q8_0_rbf16_tensor(block_a, shared_a, model, bytes, off_s + (c) * s_stride, F, K, smid, routed))
#define SPAIR(c) (ds4_gpu_routed_moe_shared_down_q8_0_next(shared_b, model, bytes, off_s + (c) * s_stride, F, K, smid) && \
        (ds4_gpu_core_store_bf16_begin(), ROUTED(c, block_b, mid_b, shared_b)) && \
        (ds4_gpu_core_store_bf16_end() || ds4_gpu_core_quantize(block_b, K, 1, DS4_GPU_ACT_BF16)))
    uint32_t parted_shared = 0, parted_block = 0, parted_mid = 0;
    for (uint32_t round = 0; round < ROUNDS; round++) {
        for (int i = 0; i < K; i++) h[i] = random_value() * 0.4f;
        CHECK(ds4_gpu_tensor_write(x, 0, h, K * 4));
        for (int i = 0; i < F; i++) h[i] = random_value() * 0.5f;
        CHECK(ds4_gpu_tensor_write(smid, 0, h, F * 4));
        CHECK(ds4_gpu_tensor_fill_f32(shared_b, NAN, K) && ds4_gpu_tensor_fill_f32(block_b, NAN, K) &&
              ds4_gpu_tensor_fill_f32(mid_b, NAN, S * F));
        CHECK(ds4_gpu_begin_commands());
        CHECK(TODAY(round % CALLS));
        CHECK(SPAIR(round % CALLS));
        CHECK(ds4_gpu_end_commands());
        parted_shared += fusion_partings(shared_a, shared_b, K);
        parted_block += fusion_partings(block_a, block_b, K);
        CHECK(ds4_gpu_tensor_read(mid_a, 0, ha, (uint64_t)S * F * 4) && ds4_gpu_tensor_read(mid_b, 0, hb, (uint64_t)S * F * 4));
        for (int i = 0; i < S * F; i++) parted_mid += memcmp(ha + i, hb + i, 4) != 0;
    }
    fprintf(stderr, "V4.1 shared down in the routed pair's dispatch against today's, %u rounds: shared %u of %u parted, "
                    "block %u of %u, mids %u of %u\n", ROUNDS, parted_shared, ROUNDS * K, parted_block, ROUNDS * K,
            parted_mid, ROUNDS * S * F);
    CHECK(parted_shared == 0 && parted_block == 0 && parted_mid == 0);
    double ta[REPS], tb[REPS];
    int na = 0, nb = 0;
    for (int rep = -2; rep < 2 * REPS; rep++) {
        const int spair = rep < 0 ? rep & 1 : ((rep / 2) % 2 == 0) == (rep % 2 == 0);
        const double begin = monotonic_seconds();
        CHECK(ds4_gpu_begin_commands());
        for (int c = 0; c < CALLS; c++) CHECK(spair ? SPAIR(c) : TODAY(c));
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        const double us = (monotonic_seconds() - begin) * 1e6 / CALLS;
        if (rep >= 0) { if (spair) tb[nb++] = us; else ta[na++] = us; }
    }
    static const uint32_t worlds[][2] = {{2, 0}, {2, 1}, {3, 0}, {3, 1}, {3, 2}};
    for (unsigned w = 0; w < sizeof(worlds) / sizeof(*worlds); w++) {
        CHECK(ds4_gpu_tp_init(worlds[w][1], worlds[w][0], NULL, 0, 0, 0, NULL, NULL));
        uint32_t tp_shared = 0, tp_partial = 0;
        for (uint32_t round = 0; round < 16; round++) {
            for (int i = 0; i < K; i++) h[i] = random_value() * 0.4f;
            CHECK(ds4_gpu_tensor_write(x, 0, h, K * 4));
            for (int i = 0; i < F; i++) h[i] = random_value() * 0.5f;
            CHECK(ds4_gpu_tensor_write(smid, 0, h, F * 4));
            CHECK(ds4_gpu_tensor_fill_f32(shared_b, NAN, K) && ds4_gpu_tensor_fill_f32(block_b, NAN, K));
            const int c = (int)(round % CALLS);
            CHECK(ds4_gpu_begin_commands());
            ds4_gpu_core_store_bf16_begin();
            CHECK(ds4_gpu_matmul_q8_0_tensor(shared_a, model, bytes, off_s + c * s_stride, F, K, smid, 1));
            CHECK(ds4_gpu_core_store_bf16_end());
            CHECK(ROUTED(c, block_a, mid_a, NULL) && ds4_gpu_add_tensor(block_a, block_a, shared_a, K));
            CHECK(ds4_gpu_routed_moe_shared_down_q8_0_next(shared_b, model, bytes, off_s + c * s_stride, F, K, smid) &&
                  ROUTED(c, block_b, mid_b, shared_b));
            CHECK(ds4_gpu_end_commands());
            tp_shared += fusion_partings(shared_a, shared_b, K);
            tp_partial += fusion_partings(block_a, block_b, K);
        }
        ds4_gpu_tp_shutdown();
        fprintf(stderr, "  rank %u of %u: shared %u of %u parted, partial %u of %u\n", worlds[w][1], worlds[w][0],
                tp_shared, 16 * K, tp_partial, 16 * K);
        CHECK(tp_shared == 0 && tp_partial == 0);
    }
#undef SPAIR
#undef TODAY
#undef ROUTED
    for (int a = 1; a < na; a++) for (int b = a; b > 0 && ta[b] < ta[b - 1]; b--) { const double t = ta[b]; ta[b] = ta[b - 1]; ta[b - 1] = t; }
    for (int a = 1; a < nb; a++) for (int b = a; b > 0 && tb[b] < tb[b - 1]; b--) { const double t = tb[b]; tb[b] = tb[b - 1]; tb[b - 1] = t; }
    fprintf(stderr, "a layer's routed experts and shared down: today %.1f us, in the pair's dispatch %.1f us (medians of "
                    "%d and %d batches of %d)\n", (ta[na / 2 - 1] + ta[na / 2]) / 2, (tb[nb / 2 - 1] + tb[nb / 2]) / 2,
            na, nb, CALLS);
    ds4_gpu_tensor *all[] = {x, gate, up, mid_a, mid_b, experts, smid, routed, wts, shared_a, block_a, shared_b, block_b};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    for (int i = 0; i < CALLS; i++) ds4_gpu_tensor_free(sel[i]);
    free(h); free(ha); free(hb); free(model);
    return 1;
}

static int check_router_plan(void) {
    enum { EMBD = 5120, NE = 384, ROWS = 2048, ROUNDS = 8 };
    const uint64_t wbytes = (uint64_t)NE * EMBD * 4;
    const uint64_t bytes = (wbytes + getpagesize() - 1) / getpagesize() * getpagesize();
    float *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    for (uint64_t i = 0; i < (uint64_t)NE * EMBD; i++) model[i] = random_value() * 0.01f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *hx = malloc((size_t)ROWS * EMBD * 4), *a = malloc((size_t)ROWS * NE * 4), *b = malloc((size_t)ROWS * NE * 4);
    ds4_gpu_tensor *x = upload(NULL, (uint64_t)ROWS * EMBD * 4), *whole = upload(NULL, (uint64_t)ROWS * NE * 4);
    ds4_gpu_tensor *part = upload(NULL, (uint64_t)ROWS * NE * 4);
    CHECK(hx && a && b && x && whole && part);
    static const uint32_t counts[] = {1, 7, 33, 100, 255, 256, 300, 2047};
    uint64_t parted = 0, compared = 0;
    for (int round = 0; round < ROUNDS; round++) {
        for (uint64_t i = 0; i < (uint64_t)ROWS * EMBD; i++) hx[i] = random_value() * (round & 1 ? 3.0f : 0.4f);
        CHECK(ds4_gpu_tensor_write(x, 0, hx, (uint64_t)ROWS * EMBD * 4));
        CHECK(ds4_gpu_begin_commands() && ds4_gpu_matmul_f32_tensor(whole, model, bytes, 0, EMBD, NE, x, ROWS) &&
              ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(whole, 0, a, (uint64_t)ROWS * NE * 4));
        for (unsigned c = 0; c < sizeof(counts) / sizeof(*counts); c++) {
            const uint32_t n = counts[c], first = (uint32_t)((round * 131u + c * 257u) % (ROWS - n + 1u));
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)first * EMBD * 4, (uint64_t)n * EMBD * 4);
            CHECK(xv && ds4_gpu_tensor_fill_f32(part, NAN, (uint64_t)ROWS * NE));
            CHECK(ds4_gpu_begin_commands() && ds4_gpu_matmul_f32_plan_tensor(part, model, bytes, 0, EMBD, NE, xv, n,
                  ROWS) && ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(part, 0, b, (uint64_t)n * NE * 4));
            for (uint64_t i = 0; i < (uint64_t)n * NE; i++)
                parted += memcmp(a + (uint64_t)first * NE + i, b + i, 4) != 0;
            compared += (uint64_t)n * NE;
            ds4_gpu_tensor_free(xv);
        }
    }
    fprintf(stderr, "V4.1 router of a pruned chunk on the whole chunk's kernel: %llu of %llu logits parted\n",
            (unsigned long long)parted, (unsigned long long)compared);
    CHECK(parted == 0);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(whole); ds4_gpu_tensor_free(part);
    free(hx); free(a); free(b); free(model);
    return 1;
}

static int check_attention_gather(void) {
    enum { D = 512, RAW = 128, ROWS = 2000, HEADS = 64, ROUNDS = 24 };
    const uint64_t bytes = (uint64_t)getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    float *sinks = model;
    for (int i = 0; i < HEADS; i++) sinks[i] = random_value() * 0.5f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *h = malloc((size_t)ROWS * D * 4), *a = malloc((size_t)HEADS * D * 4), *b = malloc((size_t)HEADS * D * 4);
    ds4_gpu_tensor *q = upload(NULL, (uint64_t)HEADS * D * 4), *window = upload(NULL, (uint64_t)RAW * D * 4);
    ds4_gpu_tensor *comp = upload(NULL, (uint64_t)ROWS * D * 4), *ids = upload(NULL, 512 * 4);
    ds4_gpu_tensor *selected = upload(NULL, (uint64_t)512 * D * 4);
    ds4_gpu_tensor *comp4 = upload(NULL, (uint64_t)ROWS * DS4_GPU_FP4_E4M3_ROW512_BYTES);
    ds4_gpu_tensor *got4 = upload(NULL, (uint64_t)HEADS * D * 4), *ref4 = upload(NULL, (uint64_t)HEADS * D * 4);
    float *c4 = malloc((size_t)HEADS * D * 4);
    CHECK(comp4 && got4 && ref4 && c4);
    uint32_t packed_parted = 0;
    ds4_gpu_tensor *ref = upload(NULL, (uint64_t)HEADS * D * 4), *got = upload(NULL, (uint64_t)HEADS * D * 4);
    CHECK(h && a && b && q && window && comp && ids && selected && ref && got);
    static const uint32_t n_raws[] = {RAW, 100}, attendeds[] = {512, 37, 1}, head_counts[] = {64, 40, 24, 8};
    uint32_t cases = 0, parted = 0;
    for (uint32_t round = 0; round < ROUNDS; round++) {
        for (uint64_t i = 0; i < (uint64_t)ROWS * D; i++) h[i] = bf16(random_value() * 0.25f);
        CHECK(ds4_gpu_tensor_write(comp, 0, h, (uint64_t)ROWS * D * 4));
        CHECK(ds4_gpu_core_quantize_pack(comp, D, ROWS, DS4_GPU_ACT_FP4_E4M3, comp4, 0) &&
              ds4_gpu_core_quantize(comp, D, ROWS, DS4_GPU_ACT_FP4_E4M3));
        for (uint64_t i = 0; i < (uint64_t)RAW * D; i++) h[i] = bf16(random_value() * 0.25f);
        CHECK(ds4_gpu_tensor_write(window, 0, h, (uint64_t)RAW * D * 4));
        for (uint64_t i = 0; i < (uint64_t)HEADS * D; i++) h[i] = bf16(random_value() * 0.1f);
        CHECK(ds4_gpu_tensor_write(q, 0, h, (uint64_t)HEADS * D * 4));
        int32_t sel[512];
        for (int i = 0; i < 512; i++) {
            int dup;
            do { sel[i] = (int32_t)((uint32_t)(random_value() * 8192 + 40000) * 7u % ROWS); dup = 0;
                 for (int j = 0; j < i; j++) dup |= sel[j] == sel[i]; } while (dup);
        }
        CHECK(ds4_gpu_tensor_write(ids, 0, sel, sizeof(sel)));
        for (unsigned r = 0; r < 2; r++) for (unsigned k = 0; k < 3; k++) for (unsigned hc = 0; hc < 4; hc++) {
            const uint32_t n_raw = n_raws[r], attended = attendeds[k], n_head = head_counts[hc];
            const uint32_t raw_start = n_raw == RAW ? (37u + round) % RAW : 0u;
            CHECK(ds4_gpu_tensor_fill_f32(ref, NAN, HEADS * D) && ds4_gpu_tensor_fill_f32(got, NAN, HEADS * D));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_dsv41_gather_kv(selected, comp, DS4_GPU_COMP_KV_F32, ids, ROWS, attended) &&
                  ds4_gpu_attention_decode_heads_tensor(ref, model, bytes, 0, q, window, n_raw, RAW, raw_start,
                      selected, 0, attended, NULL, 0, n_head, D));
            CHECK(ds4_gpu_attention_decode_heads_gather_tensor(got, model, bytes, 0, q, window, n_raw, RAW,
                      raw_start, comp, DS4_GPU_COMP_KV_F32, ROWS, ids, attended, n_head, D));
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_fill_f32(ref4, NAN, HEADS * D) && ds4_gpu_tensor_fill_f32(got4, NAN, HEADS * D));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_dsv41_gather_kv(selected, comp4, DS4_GPU_COMP_KV_FP4_E4M3, ids, ROWS, attended) &&
                  ds4_gpu_attention_decode_heads_tensor(ref4, model, bytes, 0, q, window, n_raw, RAW, raw_start,
                      selected, 0, attended, NULL, 0, n_head, D));
            CHECK(ds4_gpu_attention_decode_heads_gather_tensor(got4, model, bytes, 0, q, window, n_raw, RAW,
                      raw_start, comp4, DS4_GPU_COMP_KV_FP4_E4M3, ROWS, ids, attended, n_head, D));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            CHECK(ds4_gpu_tensor_read(got4, 0, c4, (uint64_t)n_head * D * 4));
            packed_parted += memcmp(c4, ds4_gpu_tensor_contents(got), (size_t)n_head * D * 4) != 0;
            CHECK(ds4_gpu_tensor_read(ref4, 0, c4, (uint64_t)n_head * D * 4));
            packed_parted += memcmp(c4, ds4_gpu_tensor_contents(ref), (size_t)n_head * D * 4) != 0;
            CHECK(ds4_gpu_tensor_read(ref, 0, a, (uint64_t)n_head * D * 4) && ds4_gpu_tensor_read(got, 0, b, (uint64_t)n_head * D * 4));
            uint32_t p = 0;
            for (uint32_t i = 0; i < n_head * D; i++) p += memcmp(a + i, b + i, 4) != 0;
            if (p && !parted) fprintf(stderr, "attention gather: n_raw %u attended %u heads %u: %u of %u differ\n",
                                      n_raw, attended, n_head, p, n_head * D);
            parted += p;
            cases++;
        }
    }
    fprintf(stderr, "V4.1 decode attention, the selected rows gathered by the staging, %u cases: %u values parted; "
            "from the packed rows, %u cases parted from the f32 rows'\n", cases, parted, packed_parted);
    CHECK(parted == 0 && packed_parted == 0);
    uint32_t back_cases = 0, back_parted = 0;
    for (uint32_t k = 0; k < 1200; k++) {
        const uint32_t pos = 7u + k * 211u, n_head = k % 3 == 0 ? 64u : k % 3 == 1 ? 40u : 24u;
        const bool compressed = (k & 1u) != 0;
        if (k % 50 == 0) {
            for (uint64_t i = 0; i < (uint64_t)HEADS * D; i++) h[i] = bf16(random_value() * 0.1f);
            CHECK(ds4_gpu_tensor_write(q, 0, h, (uint64_t)HEADS * D * 4));
        }
        CHECK(ds4_gpu_tensor_fill_f32(ref, NAN, HEADS * D) && ds4_gpu_tensor_fill_f32(got, NAN, HEADS * D));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_attention_decode_heads_gather_tensor(ref, model, bytes, 0, q, window, RAW, RAW, 5u, comp,
                  DS4_GPU_COMP_KV_F32, ROWS, ids, 512, n_head, D) &&
              ds4_gpu_core_quantize(ref, n_head * D, 1, DS4_GPU_ACT_BF16) &&
              ds4_gpu_dsv41_rope(ref, D, n_head, 1, pos, compressed, true));
        CHECK(ds4_gpu_dsv41_reduce_heads_back(D, n_head, pos, compressed) &&
              ds4_gpu_attention_decode_heads_gather_tensor(got, model, bytes, 0, q, window, RAW, RAW, 5u, comp,
                  DS4_GPU_COMP_KV_F32, ROWS, ids, 512, n_head, D));
        const int used = ds4_gpu_attention_decode_reduce_epilogue_used();
        ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
        CHECK(ds4_gpu_end_commands() && used);
        CHECK(ds4_gpu_tensor_read(ref, 0, a, (uint64_t)n_head * D * 4) && ds4_gpu_tensor_read(got, 0, b, (uint64_t)n_head * D * 4));
        uint32_t p = 0;
        for (uint32_t i = 0; i < n_head * D; i++) p += memcmp(a + i, b + i, 4) != 0;
        if (p && !back_parted) fprintf(stderr, "reduce + back: pos %u compressed %d heads %u: %u of %u differ\n",
                                       pos, compressed, n_head, p, n_head * D);
        back_parted += p;
        back_cases++;
    }
    fprintf(stderr, "V4.1 decode attention with the heads' back in its reduce, %u cases: %u values parted\n",
            back_cases, back_parted);
    CHECK(back_parted == 0);
    ds4_gpu_tensor *all[] = {q, window, comp, ids, selected, ref, got, comp4, got4, ref4};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(a); free(b); free(c4); free(model);
    return 1;
}

static int check_gate_into_expand(void) {
    enum { N = 5120, HC = 4, SPLIT = 2 * HC + HC * HC, ROUNDS = 200, ROWS = 8 };
    float *h = malloc((size_t)HC * N * ROWS * 4), sp[SPLIT * ROWS];
    ds4_gpu_tensor *a = upload(NULL, N * 4 * ROWS), *b = upload(NULL, N * 4 * ROWS);
    ds4_gpu_tensor *block = upload(NULL, N * 4 * ROWS);
    ds4_gpu_tensor *res = upload(NULL, HC * N * 4 * ROWS), *split = upload(NULL, SPLIT * 4 * ROWS);
    ds4_gpu_tensor *ref = upload(NULL, HC * N * 4 * ROWS), *got = upload(NULL, HC * N * 4 * ROWS);
    CHECK(h && a && b && block && res && split && ref && got);
    uint32_t parted_pair[ROWS + 1] = {0}, parted_mesh[ROWS + 1] = {0}, taken_all = 1;
    for (uint32_t round = 0; round < ROUNDS; round++) {
        for (int i = 0; i < N * ROWS; i++) h[i] = random_value() * 0.3f;
        CHECK(ds4_gpu_tensor_write(a, 0, h, (uint64_t)N * ROWS * 4));
        for (int i = 0; i < N * ROWS; i++) h[i] = random_value() * 0.3f;
        CHECK(ds4_gpu_tensor_write(b, 0, h, (uint64_t)N * ROWS * 4));
        for (int i = 0; i < HC * N * ROWS; i++) h[i] = bf16(random_value() * 2.0f);
        CHECK(ds4_gpu_tensor_write(res, 0, h, (uint64_t)HC * N * ROWS * 4));
        for (int i = 0; i < SPLIT * ROWS; i++) {
            const int k = i % SPLIT;
            sp[i] = k < HC ? random_value() * 0.5f + 0.5f
                           : k < 2 * HC ? random_value() + 1.0f : random_value() * 0.5f + 0.5f;
        }
        CHECK(ds4_gpu_tensor_write(split, 0, sp, (uint64_t)SPLIT * ROWS * 4));
        for (uint32_t rows = 1; rows <= ROWS; rows++) {
            const uint32_t n_embd_rows = rows * N, hc_rows = rows * HC * N;
            ds4_gpu_tensor *av = ds4_gpu_tensor_view(a, 0, (uint64_t)n_embd_rows * 4);
            ds4_gpu_tensor *bv = ds4_gpu_tensor_view(b, 0, (uint64_t)n_embd_rows * 4);
            ds4_gpu_tensor *blockv = ds4_gpu_tensor_view(block, 0, (uint64_t)n_embd_rows * 4);
            ds4_gpu_tensor *resv = ds4_gpu_tensor_view(res, 0, (uint64_t)hc_rows * 4);
            ds4_gpu_tensor *splitv = ds4_gpu_tensor_view(split, 0, (uint64_t)rows * SPLIT * 4);
            ds4_gpu_tensor *refv = ds4_gpu_tensor_view(ref, 0, (uint64_t)hc_rows * 4);
            ds4_gpu_tensor *gotv = ds4_gpu_tensor_view(got, 0, (uint64_t)hc_rows * 4);
            CHECK(av && bv && blockv && resv && splitv && refv && gotv);
            for (int mesh = 0; mesh < 2; mesh++) {
                CHECK(ds4_gpu_tensor_fill_f32(refv, NAN, hc_rows) &&
                      ds4_gpu_tensor_fill_f32(gotv, NAN, hc_rows));
                CHECK(ds4_gpu_begin_commands());
                CHECK((mesh ? ds4_gpu_tensor_copy(blockv, 0, av, 0, (uint64_t)n_embd_rows * 4)
                            : ds4_gpu_add_tensor(blockv, av, bv, n_embd_rows)) &&
                      ds4_gpu_core_quantize(blockv, n_embd_rows, 1, DS4_GPU_ACT_BF16) &&
                      ds4_gpu_hc_expand_split_tensor(refv, blockv, resv, splitv, N, HC) &&
                      ds4_gpu_core_quantize(refv, hc_rows, 1, DS4_GPU_ACT_BF16));
                ds4_gpu_core_store_bf16_begin();
                const int ok = mesh ? ds4_gpu_hc_expand_split_tensor(gotv, av, resv, splitv, N, HC)
                                    : ds4_gpu_hc_expand_add_split_tensor(gotv, av, bv, resv, splitv, N, HC);
                const int taken = ds4_gpu_core_store_bf16_end();
                CHECK(ok);
                taken_all &= taken != 0;
                CHECK(ds4_gpu_end_commands());
                const uint32_t p = fusion_partings(refv, gotv, hc_rows);
                if (mesh) parted_mesh[rows] += p; else parted_pair[rows] += p;
            }
            ds4_gpu_tensor *views[] = {av, bv, blockv, resv, splitv, refv, gotv};
            for (unsigned i = 0; i < sizeof(views) / sizeof(*views); i++) ds4_gpu_tensor_free(views[i]);
        }
    }
    fprintf(stderr, "V4.1 gate sums in the expand, %u rounds, rows", ROUNDS);
    for (uint32_t rows = 1; rows <= ROWS; rows++) fprintf(stderr, " %u", rows);
    fprintf(stderr, " (pair/mesh parted a row):");
    for (uint32_t rows = 1; rows <= ROWS; rows++)
        fprintf(stderr, " %u/%u", parted_pair[rows], parted_mesh[rows]);
    fprintf(stderr, ", %s\n", taken_all ? "the rounding expand taken" : "NOT taken");
    for (uint32_t rows = 1; rows <= ROWS; rows++) CHECK(parted_pair[rows] == 0 && parted_mesh[rows] == 0);
    CHECK(taken_all);
    ds4_gpu_tensor *all[] = {a, b, block, res, split, ref, got};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h);
    return 1;
}

static int check_store_bf16(void) {
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    store_bf16_state s = {0};
    const uint32_t ins[5] = {SB_EMBD, SB_FF, SB_LOW, SB_EMBD, SB_EMBD};
    const uint32_t outs[5] = {SB_FF, SB_EMBD, SB_EMBD, 1024, 512};
    uint64_t at = 0;
    for (int i = 0; i < 5; i++) {
        s.q8[i] = at; s.q8_in[i] = ins[i]; s.q8_out[i] = outs[i];
        at += (uint64_t)ins[i] / 32 * outs[i] * sizeof(q8_block);
    }
    s.norm_w = at;
    at += SB_EMBD * sizeof(float);
    s.model_bytes = (at + getpagesize() - 1) / getpagesize() * getpagesize();
    CHECK(posix_memalign(&s.model, getpagesize(), s.model_bytes) == 0);
    q8_block *w = s.model;
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    for (uint64_t i = 0; i < s.norm_w / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    float *norm_w = (float *)((char *)s.model + s.norm_w);
    for (int i = 0; i < SB_EMBD; i++) norm_w[i] = 0.75f + random_value() * 0.0371f;
    CHECK(ds4_gpu_set_model_map(s.model, s.model_bytes));

    const uint64_t big = (uint64_t)SB_LOW * 4 > (uint64_t)SB_EMBD * SB_HC * 4 ?
                         (uint64_t)SB_LOW * 4 : (uint64_t)SB_EMBD * SB_HC * 4;
    float *host = malloc(big), *host2 = malloc(big), *ref = malloc(big), *got = malloc(big),
          *plain = malloc(big);
    CHECK(host && host2 && ref && got && plain);
    for (uint64_t i = 0; i < big / 4; i++) {
        host[i] = random_value() * 0.7071f + random_value() * 1.0e-3f;
        host2[i] = random_value() * 0.5773f;
    }
    float split[SB_SPLIT], pre[SB_HC];
    for (int i = 0; i < SB_SPLIT; i++) split[i] = 0.25f + random_value() * 0.0913f;
    for (int i = 0; i < SB_HC; i++) pre[i] = 0.3f + random_value() * 0.0517f;
    s.in = upload(host, big); s.in2 = upload(host2, big);
    {
        float *rounded = malloc(big);
        CHECK(rounded);
        for (uint64_t i = 0; i < big / 4; i++) rounded[i] = bf16(host[i]);
        s.in_bf16 = upload(rounded, big);
        free(rounded);
        CHECK(s.in_bf16);
    }
    s.res = upload(host2, big); s.split = upload(split, sizeof(split)); s.pre = upload(pre, sizeof(pre));
    s.out = upload(NULL, big);
    CHECK(s.in && s.in2 && s.res && s.split && s.pre && s.out);

    static const char *names[] = {"Q8_0 matvec", "RMS norm", "HC weighted sum", "HC split sum",
                                  "HC expand", "SwiGLU", "add"};
    static const int variants[] = {5, 4, 1, 1, 1, 1, 1};
    for (int op = 0; op < 7; op++) {
        for (int v = 0; v < variants[op]; v++) {
            const uint32_t width = store_bf16_width(&s, op, v);
            const float *in_place = op == 1 && v == 3 ? host : NULL;
            int taken = 0, unused = 0;
            CHECK(store_bf16_run(&s, op, v, 0, in_place, ref, &unused));
            CHECK(store_bf16_run(&s, op, v, 1, in_place, got, &taken));
            for (uint32_t i = 0; i < width; i++) {
                if (memcmp(ref + i, got + i, 4)) {
                    fprintf(stderr, "store bf16 %s variant %d index %u: %.9g != %.9g (taken %d)\n",
                            names[op], v, i, got[i], ref[i], taken);
                    return 0;
                }
            }
            CHECK(store_bf16_run(&s, op, v, 2, in_place, got, &unused));
            CHECK(store_bf16_run(&s, op, v, 2, in_place, plain, &unused));
            uint32_t unrounded = 0;
            for (uint32_t i = 0; i < width; i++) {
                CHECK(!memcmp(got + i, plain + i, 4));
                uint32_t bits;
                memcpy(&bits, got + i, 4);
                unrounded += (bits & 0xffffu) != 0;
            }
            CHECK(unrounded > width / 2);
            fprintf(stderr, "store bf16 %s width %u: exact, %s\n", names[op], width,
                    taken ? "rounded by its own store" : "not taken, rounded by the pass");
        }
    }

    static const uint32_t edges[] = {
        0x3f808000u, 0x3f818000u, 0xbf808000u, 0xbf818000u, 0x3f807fffu, 0x3f808001u,
        0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7fc12345u,
        0x00000000u, 0x80000000u, 0x00000001u, 0x007fffffu, 0x00808000u, 0x477fe000u,
    };
    const uint32_t n_edges = sizeof(edges) / sizeof(*edges);
    for (uint32_t i = 0; i < SB_EMBD; i++) {
        uint32_t bits = edges[i % n_edges];
        memcpy(host + i, &bits, 4);
        host2[i] = 0.0f;
    }
    CHECK(ds4_gpu_tensor_write(s.in, 0, host, SB_EMBD * 4));
    CHECK(ds4_gpu_tensor_write(s.in2, 0, host2, SB_EMBD * 4));
    int taken = 0, unused = 0;
    CHECK(store_bf16_run(&s, 6, 0, 0, NULL, ref, &unused));
    CHECK(store_bf16_run(&s, 6, 0, 1, NULL, got, &taken));
    for (uint32_t i = 0; i < n_edges; i++) {
        if (memcmp(ref + i, got + i, 4)) {
            uint32_t a, b;
            memcpy(&a, ref + i, 4); memcpy(&b, got + i, 4);
            fprintf(stderr, "store bf16 edge 0x%08x: stored 0x%08x, the pass 0x%08x\n", edges[i], b, a);
            return 0;
        }
    }
    CHECK(!memcmp(ref, got, SB_EMBD * 4));
    fprintf(stderr, "store bf16 edges (%u values through the add): exact\n", n_edges);

    {
        enum { GROUP = 4096, RANK = 1024, GROUPS = 8 };
        const uint64_t a_bytes = (uint64_t)GROUPS * RANK * GROUP / 32 * sizeof(q8_block);
        void *am = NULL;
        CHECK(posix_memalign(&am, getpagesize(), a_bytes) == 0);
        q8_block *aw = am;
        for (uint64_t i = 0; i < a_bytes / sizeof(q8_block); i++) {
            aw[i].d = scales[i % 4];
            for (int j = 0; j < 32; j++) aw[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
        }
        CHECK(ds4_gpu_set_model_map(am, a_bytes));
        float *hh = malloc((size_t)GROUPS * GROUP * 4), *r = malloc((size_t)GROUPS * RANK * 4),
              *gg = malloc((size_t)GROUPS * RANK * 4);
        CHECK(hh && r && gg);
        for (int i = 0; i < GROUPS * GROUP; i++) hh[i] = random_value() * 0.3f + random_value() * 1.0e-3f;
        ds4_gpu_tensor *heads = upload(hh, (uint64_t)GROUPS * GROUP * 4);
        ds4_gpu_tensor *low = upload(NULL, (uint64_t)GROUPS * RANK * 4);
        CHECK(heads && low);
        for (int arm = 0; arm < 2; arm++) {
            CHECK(ds4_gpu_tensor_fill_f32(low, NAN, GROUPS * RANK) && ds4_gpu_begin_commands());
            int tk = 0;
            if (arm) ds4_gpu_core_store_bf16_begin();
            CHECK(ds4_gpu_attention_output_low_q8_tensor(low, am, a_bytes, 0, GROUP, RANK, GROUPS, heads));
            if (arm) tk = ds4_gpu_core_store_bf16_end();
            if (!arm || !tk) CHECK(ds4_gpu_core_quantize(low, GROUPS * RANK, 1, DS4_GPU_ACT_BF16));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_tensor_read(low, 0, arm ? gg : r, (uint64_t)GROUPS * RANK * 4));
            if (arm) {
                CHECK(!memcmp(r, gg, (size_t)GROUPS * RANK * 4));
                fprintf(stderr, "store bf16 attention output a (8 x 4096 -> 1024): exact, %s\n",
                        tk ? "rounded by its own store" : "not taken, rounded by the pass");
            }
        }
        ds4_gpu_tensor_free(heads); ds4_gpu_tensor_free(low);
        free(hh); free(r); free(gg); free(am);
        CHECK(ds4_gpu_set_model_map(s.model, s.model_bytes));
    }

    s.cur = ds4_gpu_tensor_view(s.out, 0, SB_EMBD * 4);
    CHECK(s.cur && ds4_gpu_begin_commands());
    ds4_gpu_core_store_bf16_begin();
    const int twice = ds4_gpu_add_tensor(s.cur, s.in, s.in2, SB_EMBD) &&
                      ds4_gpu_add_tensor(s.cur, s.in, s.in2, SB_EMBD);
    taken = ds4_gpu_core_store_bf16_end();
    CHECK(ds4_gpu_end_commands() && twice);
    ds4_gpu_tensor_free(s.cur);
    s.cur = NULL;
    if (getenv("DS4_METAL_DISABLE_STORE_BF16") == NULL) CHECK(taken == 0);
    fprintf(stderr, "store bf16 two dispatches in one bracket: refused\n");

    ds4_gpu_tensor_free(s.in); ds4_gpu_tensor_free(s.in2); ds4_gpu_tensor_free(s.in_bf16); ds4_gpu_tensor_free(s.res);
    ds4_gpu_tensor_free(s.split); ds4_gpu_tensor_free(s.pre); ds4_gpu_tensor_free(s.out);
    free(host); free(host2); free(ref); free(got); free(plain); free(s.model);
    return 1;
}

static uint32_t fusion_partings(ds4_gpu_tensor *a, ds4_gpu_tensor *b, uint32_t n) {
    float *x = malloc((size_t)n * 4), *y = malloc((size_t)n * 4);
    uint32_t parted = 0;
    if (!x || !y || !ds4_gpu_tensor_read(a, 0, x, (uint64_t)n * 4) || !ds4_gpu_tensor_read(b, 0, y, (uint64_t)n * 4))
        parted = n;
    else for (uint32_t i = 0; i < n; i++) parted += memcmp(x + i, y + i, 4) != 0;
    free(x); free(y);
    return parted;
}

static int fusion_compare(const char *what, ds4_gpu_tensor *a, ds4_gpu_tensor *b, uint32_t n) {
    float *x = malloc((size_t)n * 4), *y = malloc((size_t)n * 4);
    CHECK(x && y && ds4_gpu_tensor_read(a, 0, x, (uint64_t)n * 4) && ds4_gpu_tensor_read(b, 0, y, (uint64_t)n * 4));
    for (uint32_t i = 0; i < n; i++) {
        if (memcmp(x + i, y + i, 4)) {
            fprintf(stderr, "%s index %u: fused %.9g, separate %.9g\n", what, i, y[i], x[i]);
            free(x); free(y);
            return 0;
        }
    }
    uint32_t unrounded = 0;
    for (uint32_t i = 0; i < n; i++) { uint32_t bits; memcpy(&bits, x + i, 4); unrounded += (bits & 0xffffu) != 0; }
    free(x); free(y);
    CHECK(unrounded == 0);
    return 1;
}

static int check_decode_fusions(void) {
    enum { EMBD = 5120, FF = 2304, LOW = 8192, HC = 4, SPLIT = 2 * HC + HC * HC };
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint64_t gate_b = (uint64_t)EMBD / 32 * FF * sizeof(q8_block);
    const uint64_t down_b = (uint64_t)FF / 32 * EMBD * sizeof(q8_block);
    const uint64_t outb_b = (uint64_t)LOW / 32 * EMBD * sizeof(q8_block);
    const uint64_t off_gate = 0, off_up = gate_b, off_down = 2 * gate_b, off_outb = 2 * gate_b + down_b;
    uint64_t bytes = off_outb + outb_b;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    q8_block *w = model;
    for (uint64_t i = 0; i < (off_outb + outb_b) / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *h = malloc((size_t)HC * EMBD * 4);
    CHECK(h);
    #define FUSION_UPLOAD(name, n, amp) ds4_gpu_tensor *name; do { \
        for (uint32_t i = 0; i < (n); i++) h[i] = random_value() * (amp) + random_value() * 1.0e-3f; \
        name = upload(h, (uint64_t)(n) * 4); CHECK(name); } while (0)
    FUSION_UPLOAD(norm, EMBD, 0.37f);
    FUSION_UPLOAD(low, LOW, 0.11f);
    FUSION_UPLOAD(routed, EMBD, 0.21f);
    FUSION_UPLOAD(residual, HC * EMBD, 0.5f);
    FUSION_UPLOAD(after_attn, HC * EMBD, 0.5f);
    for (int i = 0; i < SPLIT; i++) h[i] = 0.25f + random_value() * 0.0913f;
    ds4_gpu_tensor *split = upload(h, SPLIT * 4);
    #undef FUSION_UPLOAD
    ds4_gpu_tensor *gate = upload(NULL, FF * 4), *up = upload(NULL, FF * 4);
    ds4_gpu_tensor *mid_ref = upload(NULL, FF * 4), *mid = upload(NULL, FF * 4);
    ds4_gpu_tensor *shared_ref = upload(NULL, EMBD * 4), *shared = upload(NULL, EMBD * 4);
    ds4_gpu_tensor *block_ref = upload(NULL, EMBD * 4), *block = upload(NULL, EMBD * 4);
    ds4_gpu_tensor *hc_ref = upload(NULL, HC * EMBD * 4), *hc = upload(NULL, HC * EMBD * 4);
    CHECK(split && gate && up && mid_ref && mid && shared_ref && shared && block_ref && block && hc_ref && hc);
    const float clamp = 10.0f;

    CHECK(ds4_gpu_tensor_fill_f32(mid_ref, NAN, FF) && ds4_gpu_tensor_fill_f32(mid, NAN, FF));
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_matmul_q8_0_tensor(gate, model, bytes, off_gate, EMBD, FF, norm, 1) &&
          ds4_gpu_core_quantize(gate, FF, 1, DS4_GPU_ACT_BF16) &&
          ds4_gpu_matmul_q8_0_tensor(up, model, bytes, off_up, EMBD, FF, norm, 1) &&
          ds4_gpu_core_quantize(up, FF, 1, DS4_GPU_ACT_BF16) &&
          ds4_gpu_swiglu_tensor(mid_ref, gate, up, FF, clamp, 1.0f) &&
          ds4_gpu_core_quantize(mid_ref, FF, 1, DS4_GPU_ACT_BF16));
    CHECK(ds4_gpu_shared_mid_swiglu_q8_0_rbf16_tensor(mid, model, bytes, off_gate, off_up, EMBD, FF, norm, clamp));
    CHECK(ds4_gpu_end_commands());
    CHECK(fusion_compare("shared mid", mid_ref, mid, FF));
    fprintf(stderr, "V4.1 fused shared mid (gate, up, SwiGLU, three roundings): exact\n");

    CHECK(ds4_gpu_tensor_fill_f32(block, NAN, EMBD) && ds4_gpu_tensor_fill_f32(shared, NAN, EMBD));
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_matmul_q8_0_tensor(shared_ref, model, bytes, off_down, FF, EMBD, mid_ref, 1) &&
          ds4_gpu_core_quantize(shared_ref, EMBD, 1, DS4_GPU_ACT_BF16) &&
          ds4_gpu_add_tensor(block_ref, routed, shared_ref, EMBD) &&
          ds4_gpu_core_quantize(block_ref, EMBD, 1, DS4_GPU_ACT_BF16));
    CHECK(ds4_gpu_shared_down_add_q8_0_rbf16_tensor(block, shared, model, bytes, off_down, FF, EMBD,
          mid_ref, routed));
    CHECK(ds4_gpu_end_commands());
    CHECK(fusion_compare("shared down: block", block_ref, block, EMBD));
    CHECK(fusion_compare("shared down: shared output", shared_ref, shared, EMBD));
    fprintf(stderr, "V4.1 fused shared down + routed sum: exact\n");

    for (int plain = 0; plain < 2; plain++) {
        if (plain) setenv("DS4_METAL_DISABLE_M5_Q8_HC_VEC", "1", 1);
        CHECK(ds4_gpu_tensor_fill_f32(hc_ref, NAN, HC * EMBD) && ds4_gpu_tensor_fill_f32(hc, NAN, HC * EMBD));
        CHECK(ds4_gpu_tensor_fill_f32(block, NAN, EMBD) && ds4_gpu_tensor_fill_f32(block_ref, NAN, EMBD));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_matmul_q8_0_tensor(block_ref, model, bytes, off_outb, LOW, EMBD, low, 1) &&
              ds4_gpu_core_quantize(block_ref, EMBD, 1, DS4_GPU_ACT_BF16) &&
              ds4_gpu_hc_expand_split_tensor(hc_ref, block_ref, residual, split, EMBD, HC) &&
              ds4_gpu_core_quantize(hc_ref, HC * EMBD, 1, DS4_GPU_ACT_BF16));
        CHECK(ds4_gpu_matmul_q8_0_hc_expand_rbf16_tensor(hc, block, model, bytes, off_outb, LOW, EMBD,
              low, residual, split, EMBD, HC));
        CHECK(ds4_gpu_end_commands());
        CHECK(fusion_compare("output b: stream", hc_ref, hc, HC * EMBD));
        CHECK(fusion_compare("output b: block", block_ref, block, EMBD));
        fprintf(stderr, "V4.1 fused output b + attention expand (%s expand): exact\n", plain ? "plain" : "M5 vector");
    }
    unsetenv("DS4_METAL_DISABLE_M5_Q8_HC_VEC");

    {
        enum { ROUNDS = 400 };
        uint32_t parted_down = 0, parted_outb = 0;
        float *stream = malloc((size_t)HC * EMBD * 4), *row = malloc((size_t)EMBD * 4), sp[SPLIT];
        CHECK(stream && row);
        for (uint32_t round = 0; round < ROUNDS; round++) {
            for (uint32_t i = 0; i < HC * EMBD; i++) stream[i] = random_value() * 2.0f;
            for (uint32_t i = 0; i < EMBD; i++) row[i] = random_value() * 0.6f;
            for (int i = 0; i < SPLIT; i++) sp[i] = i < HC ? random_value() * 0.5f + 0.5f
                                                   : i < 2 * HC ? random_value() + 1.0f : random_value() * 0.5f + 0.5f;
            CHECK(ds4_gpu_tensor_write(after_attn, 0, stream, (uint64_t)HC * EMBD * 4) &&
                  ds4_gpu_tensor_write(residual, 0, stream, (uint64_t)HC * EMBD * 4) &&
                  ds4_gpu_tensor_write(routed, 0, row, (uint64_t)EMBD * 4) &&
                  ds4_gpu_tensor_write(split, 0, sp, sizeof(sp)));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_matmul_q8_0_tensor(shared_ref, model, bytes, off_down, FF, EMBD, mid_ref, 1) &&
                  ds4_gpu_core_quantize(shared_ref, EMBD, 1, DS4_GPU_ACT_BF16) &&
                  ds4_gpu_add_tensor(block_ref, routed, shared_ref, EMBD) &&
                  ds4_gpu_core_quantize(block_ref, EMBD, 1, DS4_GPU_ACT_BF16));
            CHECK(ds4_gpu_shared_down_add_q8_0_rbf16_tensor(block, shared, model, bytes, off_down, FF, EMBD,
                  mid_ref, routed));
            CHECK(ds4_gpu_end_commands());
            parted_down += fusion_partings(block_ref, block, EMBD);
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_matmul_q8_0_tensor(block_ref, model, bytes, off_outb, LOW, EMBD, low, 1) &&
                  ds4_gpu_core_quantize(block_ref, EMBD, 1, DS4_GPU_ACT_BF16) &&
                  ds4_gpu_hc_expand_split_tensor(hc_ref, block_ref, residual, split, EMBD, HC) &&
                  ds4_gpu_core_quantize(hc_ref, HC * EMBD, 1, DS4_GPU_ACT_BF16));
            CHECK(ds4_gpu_matmul_q8_0_hc_expand_rbf16_tensor(hc, block, model, bytes, off_outb, LOW, EMBD,
                  low, residual, split, EMBD, HC));
            CHECK(ds4_gpu_end_commands());
            parted_outb += fusion_partings(hc_ref, hc, HC * EMBD);
        }
        free(stream); free(row);
        fprintf(stderr, "V4.1 fused shared down and output b over %u stressed rounds (%u blocks' values, %u stream "
                        "values): %u and %u parted\n", ROUNDS, ROUNDS * EMBD, ROUNDS * HC * EMBD, parted_down, parted_outb);
        CHECK(parted_down == 0 && parted_outb == 0);
    }

    {
        enum { QA = 1280, KV = 512 };
        ds4_gpu_tensor *qr_ref = upload(NULL, QA * 4), *qr = upload(NULL, QA * 4);
        ds4_gpu_tensor *kv_ref = upload(NULL, KV * 4), *kv = upload(NULL, KV * 4);
        CHECK(qr_ref && qr && kv_ref && kv);
        const uint64_t qnorm_off = off_outb, kvnorm_off = off_outb + QA * 4;
        float *nw = (float *)((char *)model + off_outb);
        for (int i = 0; i < QA + KV; i++) nw[i] = 0.7f + random_value() * 0.07f;
        CHECK(ds4_gpu_tensor_fill_f32(qr, NAN, QA) && ds4_gpu_tensor_fill_f32(kv, NAN, KV));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_matmul_q8_0_tensor(qr_ref, model, bytes, off_gate, EMBD, QA, norm, 1) &&
              ds4_gpu_core_quantize(qr_ref, QA, 1, DS4_GPU_ACT_BF16) &&
              ds4_gpu_rms_norm_weight_tensor(qr_ref, qr_ref, model, bytes, qnorm_off, QA, 1.0e-6f) &&
              ds4_gpu_core_quantize(qr_ref, QA, 1, DS4_GPU_ACT_BF16) &&
              ds4_gpu_matmul_q8_0_tensor(kv_ref, model, bytes, off_up, EMBD, KV, norm, 1) &&
              ds4_gpu_core_quantize(kv_ref, KV, 1, DS4_GPU_ACT_BF16) &&
              ds4_gpu_rms_norm_weight_tensor(kv_ref, kv_ref, model, bytes, kvnorm_off, KV, 1.0e-6f) &&
              ds4_gpu_core_quantize(kv_ref, KV, 1, DS4_GPU_ACT_BF16));
        CHECK(ds4_gpu_matmul_q8_0_pair_rbf16_tensor(qr, kv, model, bytes, off_gate, off_up, EMBD, QA, KV, norm, 1) &&
              ds4_gpu_core_qkv_rms_norm_rbf16_tensor(qr, qr, model, bytes, qnorm_off, QA, kv, kv, kvnorm_off, KV, 1.0e-6f));
        CHECK(ds4_gpu_end_commands());
        CHECK(fusion_compare("q_a + norm", qr_ref, qr, QA));
        CHECK(fusion_compare("kv + norm", kv_ref, kv, KV));
        ds4_gpu_tensor_free(qr_ref); ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(kv_ref); ds4_gpu_tensor_free(kv);
        fprintf(stderr, "V4.1 fused q_a + kv matvec and their norms: exact\n");
    }
    {
        void *own = NULL;
        const uint64_t own_bytes = (gate_b + getpagesize() - 1) / getpagesize() * getpagesize();
        CHECK(posix_memalign(&own, getpagesize(), own_bytes) == 0);
        memcpy(own, (char *)model + off_gate, gate_b);
        CHECK(ds4_gpu_add_weight_map(own, own_bytes) && ds4_gpu_add_weight_map(own, own_bytes));
        CHECK(ds4_gpu_tensor_fill_f32(mid, NAN, FF) && ds4_gpu_tensor_fill_f32(mid_ref, NAN, FF));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_matmul_q8_0_tensor(mid_ref, model, bytes, off_gate, EMBD, FF, norm, 1) &&
              ds4_gpu_matmul_q8_0_tensor(mid, own, own_bytes, 0, EMBD, FF, norm, 1));
        CHECK(ds4_gpu_end_commands());
        float a[FF], b[FF];
        CHECK(ds4_gpu_tensor_read(mid_ref, 0, a, FF * 4) && ds4_gpu_tensor_read(mid, 0, b, FF * 4));
        CHECK(!memcmp(a, b, FF * 4));
        fprintf(stderr, "weights mapped beside the model read as the model's: exact\n");
    }
    ds4_gpu_tensor *all[] = {norm, low, routed, residual, after_attn, split, gate, up, mid_ref, mid,
                             shared_ref, shared, block_ref, block, hc_ref, hc};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(model);
    return 1;
}

static int check_q8_tok_rows(void) {
    static const struct { const char *name; uint32_t in, out; } shapes[] = {
        {"q_a", 5120, 1280}, {"kv", 5120, 512}, {"q_b", 1280, 32768}, {"shared gate", 5120, 2304},
        {"shared down", 2304, 5120}, {"compressor kv", 5120, 512}, {"indexer weights", 5120, 64},
        {"head", 5120, 129280},
    };
    enum { RMAX = 8 };
    const uint32_t rounds = getenv("DS4_TEST_Q8TOK_ROUNDS") ? (uint32_t)atoi(getenv("DS4_TEST_Q8TOK_ROUNDS")) : 4u;
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    uint64_t wmax = 0, omax = 0;
    for (unsigned k = 0; k < sizeof(shapes) / sizeof(*shapes); k++) {
        const uint64_t b = (uint64_t)shapes[k].in / 32 * shapes[k].out * sizeof(q8_block);
        if (b > wmax) wmax = b;
        if (shapes[k].out > omax) omax = shapes[k].out;
    }
    const uint64_t bytes = (wmax + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    q8_block *w = model;
    for (uint64_t i = 0; i < wmax / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, (uint64_t)RMAX * 5120 * 4);
    ds4_gpu_tensor *y1 = upload(NULL, (uint64_t)RMAX * omax * 4), *yt = upload(NULL, (uint64_t)RMAX * omax * 4);
    ds4_gpu_tensor *ye = upload(NULL, (uint64_t)RMAX * omax * 4);
    ds4_gpu_tensor *r1 = upload(NULL, (uint64_t)RMAX * omax * 4), *rt = upload(NULL, (uint64_t)RMAX * omax * 4);
    ds4_gpu_tensor *rp = upload(NULL, (uint64_t)RMAX * omax * 4);
    float *h = malloc((size_t)RMAX * 5120 * 4);
    CHECK(x && y1 && yt && ye && r1 && rt && rp && h);
    int ok_all = 1;
    for (unsigned k = 0; k < sizeof(shapes) / sizeof(*shapes); k++) {
        const uint32_t in = shapes[k].in, out = shapes[k].out;
        uint64_t values = 0, parted_tok = 0, parted_exact = 0, parted_rb = 0, parted_pass = 0, took = 0;
        for (uint32_t round = 0; round < rounds; round++) {
            for (uint32_t n = 2; n <= RMAX; n++) {
                for (uint32_t i = 0; i < n * in; i++) h[i] = random_value() * 0.4f + random_value() * 1.0e-3f;
                CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * in * 4));
                CHECK(ds4_gpu_tensor_fill_f32(y1, NAN, n * out) && ds4_gpu_tensor_fill_f32(yt, NAN, n * out) &&
                      ds4_gpu_tensor_fill_f32(ye, NAN, n * out));
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t r = 0; r < n; r++) {
                    ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * in * 4, (uint64_t)in * 4);
                    ds4_gpu_tensor *yr = ds4_gpu_tensor_view(y1, (uint64_t)r * out * 4, (uint64_t)out * 4);
                    CHECK(xr && yr && ds4_gpu_matmul_q8_0_tensor(yr, model, bytes, 0, in, out, xr, 1));
                    ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(yr);
                }
                CHECK(ds4_gpu_matmul_q8_0_tensor(yt, model, bytes, 0, in, out, x, n) &&
                      ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(ye, model, bytes, 0, in, out, x, n));
                CHECK(ds4_gpu_tensor_fill_f32(r1, NAN, n * out) && ds4_gpu_tensor_fill_f32(rt, NAN, n * out) &&
                      ds4_gpu_tensor_fill_f32(rp, NAN, n * out));
                for (uint32_t r = 0; r < n; r++) {
                    ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * in * 4, (uint64_t)in * 4);
                    ds4_gpu_tensor *yr = ds4_gpu_tensor_view(r1, (uint64_t)r * out * 4, (uint64_t)out * 4);
                    ds4_gpu_core_store_bf16_begin();
                    CHECK(xr && yr && ds4_gpu_matmul_q8_0_tensor(yr, model, bytes, 0, in, out, xr, 1));
                    if (!ds4_gpu_core_store_bf16_end()) CHECK(ds4_gpu_core_quantize(yr, out, 1, DS4_GPU_ACT_BF16));
                    ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(yr);
                }
                ds4_gpu_core_store_bf16_begin();
                CHECK(ds4_gpu_matmul_q8_0_tensor(rt, model, bytes, 0, in, out, x, n));
                const int taken = ds4_gpu_core_store_bf16_end();
                if (!taken) CHECK(ds4_gpu_core_quantize(rt, out, n, DS4_GPU_ACT_BF16));
                took += taken != 0;
                CHECK(ds4_gpu_matmul_q8_0_tensor(rp, model, bytes, 0, in, out, x, n) &&
                      ds4_gpu_core_quantize(rp, out, n, DS4_GPU_ACT_BF16));
                CHECK(ds4_gpu_end_commands());
                parted_tok += fusion_partings(y1, yt, n * out);
                parted_exact += fusion_partings(y1, ye, n * out);
                parted_rb += fusion_partings(r1, rt, n * out);
                parted_pass += fusion_partings(rp, rt, n * out);
                values += (uint64_t)n * out;
            }
        }
        fprintf(stderr, "Q8_0 %s (%u -> %u) over 2-8 rows against the one-row matvec, %u rounds: read once %llu, "
                        "rows on the grid %llu of %llu values parted; rounded at the store (%llu of %u calls) "
                        "against the one-row rounded %llu, against the rounding pass %llu\n", shapes[k].name, in,
                out, rounds, (unsigned long long)parted_tok, (unsigned long long)parted_exact,
                (unsigned long long)values, (unsigned long long)took, rounds * (RMAX - 1),
                (unsigned long long)parted_rb, (unsigned long long)parted_pass);
        ok_all &= parted_tok == 0 && parted_rb == 0 && parted_pass == 0 && took == rounds * (RMAX - 1);
    }
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(y1); ds4_gpu_tensor_free(yt); ds4_gpu_tensor_free(ye);
    ds4_gpu_tensor_free(r1); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(rp);
    free(h); free(model);
    return ok_all;
}

static int check_q6_tok_rows(void) {
    static const struct { const char *name; uint32_t in, out; } shapes[] = {
        {"Muse q", 8192, 8192}, {"a head's slice", 8192, 32768}, {"Qwen3.8 attention output", 4096, 2560},
        {"narrow", 2048, 96},
    };
    enum { RMAX = 8, Q6_K = 14, BLK = 210 };
    const uint32_t rounds = getenv("DS4_TEST_Q8TOK_ROUNDS") ? (uint32_t)atoi(getenv("DS4_TEST_Q8TOK_ROUNDS")) : 3u;
    uint64_t wmax = 0, omax = 0, imax = 0;
    for (unsigned k = 0; k < sizeof(shapes) / sizeof(*shapes); k++) {
        const uint64_t b = (uint64_t)shapes[k].in / 256 * shapes[k].out * BLK;
        if (b > wmax) wmax = b;
        if (shapes[k].out > omax) omax = shapes[k].out;
        if (shapes[k].in > imax) imax = shapes[k].in;
    }
    const uint64_t bytes = (wmax + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    uint8_t *w = model;
    for (uint64_t i = 0; i < wmax / BLK; i++) {
        uint8_t *b = w + i * BLK;
        for (int j = 0; j < 192; j++) b[j] = (uint8_t)((int)(random_value() * 65536) & 0xff);
        for (int j = 0; j < 16; j++) b[192 + j] = (uint8_t)(int8_t)((int)(random_value() * 8192) % 32);
        memcpy(b + 208, &scales[i % 4], 2);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, (uint64_t)RMAX * imax * 4);
    ds4_gpu_tensor *y1 = upload(NULL, (uint64_t)RMAX * omax * 4), *yt = upload(NULL, (uint64_t)RMAX * omax * 4);
    float *h = malloc((size_t)RMAX * imax * 4);
    CHECK(x && y1 && yt && h);
    int ok_all = 1;
    for (unsigned k = 0; k < sizeof(shapes) / sizeof(*shapes); k++) {
        const uint32_t in = shapes[k].in, out = shapes[k].out;
        uint64_t values = 0, parted = 0;
        for (uint32_t round = 0; round < rounds; round++) {
            for (uint32_t n = 2; n <= RMAX; n++) {
                for (uint32_t i = 0; i < n * in; i++) h[i] = random_value() * 0.4f + random_value() * 1.0e-3f;
                CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * in * 4));
                CHECK(ds4_gpu_tensor_fill_f32(y1, NAN, n * out) && ds4_gpu_tensor_fill_f32(yt, NAN, n * out));
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t r = 0; r < n; r++) {
                    ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * in * 4, (uint64_t)in * 4);
                    ds4_gpu_tensor *yr = ds4_gpu_tensor_view(y1, (uint64_t)r * out * 4, (uint64_t)out * 4);
                    CHECK(xr && yr && ds4_gpu_matmul_quant_tensor(yr, model, bytes, 0, Q6_K, in, out, xr, 1));
                    ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(yr);
                }
                CHECK(ds4_gpu_matmul_quant_tensor(yt, model, bytes, 0, Q6_K, in, out, x, n));
                CHECK(ds4_gpu_end_commands());
                const uint32_t pn = fusion_partings(y1, yt, n * out);
                if (pn && round == 0) fprintf(stderr, "  Q6_K %s %u rows: %u of %u parted\n", shapes[k].name, n, pn, n * out);
                parted += pn;
                values += (uint64_t)n * out;
            }
        }
        fprintf(stderr, "Q6_K %s (%u -> %u) over 2-8 rows against the one-row kernel, %u rounds: %llu of %llu values "
                        "parted\n", shapes[k].name, in, out, rounds, (unsigned long long)parted,
                (unsigned long long)values);
        ok_all &= parted == 0;
    }
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(y1); ds4_gpu_tensor_free(yt);
    free(h); free(model);
    return ok_all;
}

static int check_shared_q8_tok_rows(void) {
    static const struct { const char *name; uint32_t in, out; } shapes[] = {
        {"V4.1 shared", 5120, 2304}, {"V4.1 shared, a rank's half", 5120, 1152}, {"V4 shared", 4096, 2048},
        {"GLM-5.3 Flash shared", 2048, 1536},
    };
    enum { RMAX = 8 };
    const uint32_t rounds = getenv("DS4_TEST_Q8TOK_ROUNDS") ? (uint32_t)atoi(getenv("DS4_TEST_Q8TOK_ROUNDS")) : 3u;
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    uint64_t wmax = 0, omax = 0, imax = 0;
    for (unsigned k = 0; k < sizeof(shapes) / sizeof(*shapes); k++) {
        const uint64_t b = (uint64_t)shapes[k].in / 32 * shapes[k].out * sizeof(q8_block);
        if (b > wmax) wmax = b;
        if (shapes[k].out > omax) omax = shapes[k].out;
        if (shapes[k].in > imax) imax = shapes[k].in;
    }
    const uint64_t bytes = (2 * wmax + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    q8_block *w = model;
    for (uint64_t i = 0; i < 2 * wmax / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, (uint64_t)RMAX * imax * 4);
    ds4_gpu_tensor *o1[3], *ot[3];
    for (int k = 0; k < 3; k++) {
        o1[k] = upload(NULL, (uint64_t)RMAX * omax * 4);
        ot[k] = upload(NULL, (uint64_t)RMAX * omax * 4);
        CHECK(o1[k] && ot[k]);
    }
    float *h = malloc((size_t)RMAX * imax * 4);
    CHECK(x && h);
    int ok_all = 1;
    for (unsigned k = 0; k < sizeof(shapes) / sizeof(*shapes); k++) {
        const uint32_t in = shapes[k].in, out = shapes[k].out;
        const uint64_t up_off = (uint64_t)in / 32 * out * sizeof(q8_block);
        for (int clamped = 0; clamped < 2; clamped++) {
            const float clamp = clamped ? 10.0f : 0.0f;
            uint64_t values = 0, parted[3] = {0, 0, 0};
            for (uint32_t round = 0; round < rounds; round++) {
                for (uint32_t n = 2; n <= RMAX; n++) {
                    for (uint32_t i = 0; i < n * in; i++) h[i] = random_value() * 2.0f + random_value() * 1.0e-3f;
                    CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * in * 4));
                    for (int j = 0; j < 3; j++)
                        CHECK(ds4_gpu_tensor_fill_f32(o1[j], NAN, n * out) &&
                              ds4_gpu_tensor_fill_f32(ot[j], NAN, n * out));
                    CHECK(ds4_gpu_begin_commands());
                    for (uint32_t r = 0; r < n; r++) {
                        ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * in * 4, (uint64_t)in * 4);
                        ds4_gpu_tensor *v[3];
                        for (int j = 0; j < 3; j++)
                            v[j] = ds4_gpu_tensor_view(o1[j], (uint64_t)r * out * 4, (uint64_t)out * 4);
                        CHECK(xr && v[0] && v[1] && v[2] &&
                              ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(v[0], v[1], v[2], model, bytes, 0, up_off,
                                                                        in, out, xr, clamp));
                        ds4_gpu_tensor_free(xr);
                        for (int j = 0; j < 3; j++) ds4_gpu_tensor_free(v[j]);
                    }
                    CHECK(ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(ot[0], ot[1], ot[2], model, bytes, 0,
                                                                                up_off, in, out, x, n, clamp));
                    CHECK(ds4_gpu_end_commands());
                    for (int j = 0; j < 3; j++) parted[j] += fusion_partings(o1[j], ot[j], n * out);
                    values += (uint64_t)n * out;
                }
            }
            fprintf(stderr, "shared Q8_0 gate/up %s (%u -> %u)%s over 2-8 rows against the one-row kernel, %u rounds: "
                            "gate %llu, up %llu, mid %llu of %llu values parted\n", shapes[k].name, in, out,
                    clamped ? ", clamped" : "", rounds, (unsigned long long)parted[0],
                    (unsigned long long)parted[1], (unsigned long long)parted[2], (unsigned long long)values);
            ok_all &= parted[0] == 0 && parted[1] == 0 && parted[2] == 0;
        }
    }
    ds4_gpu_tensor_free(x);
    for (int k = 0; k < 3; k++) { ds4_gpu_tensor_free(o1[k]); ds4_gpu_tensor_free(ot[k]); }
    free(h); free(model);
    return ok_all;
}

static float bf16_bits_value(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t bf16_encode(float v) {
    const float r = bf16(v);
    uint32_t u;
    memcpy(&u, &r, 4);
    return (uint16_t)(u >> 16);
}

typedef struct {
    int32_t prev;
    uint32_t stopped, produced;
    float conf0;
    uint32_t stop_next;
    int32_t tokens[15];
    float xscale[64];
    char xq[2048];
    float confs[16];
    float cum;
} dspark_state_host;

static int check_dspark_markov_bf16(void) {
    enum { V = 129280, R = 256, E = 5120, B = 5 };
    const uint64_t mk = (uint64_t)V * R * 2u, conf_b = (uint64_t)(E + R) * 4u;
    const uint64_t bytes = (2u * mk + conf_b + (uint64_t)getpagesize() - 1u) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    uint16_t *w1 = model, *w2 = (uint16_t *)((char *)model + mk);
    float *conf = (float *)((char *)model + 2u * mk);
    for (uint64_t i = 0; i < (uint64_t)V * R; i++) {
        w1[i] = bf16_encode(random_value() * 0.05f);
        w2[i] = bf16_encode(random_value() * 0.05f);
    }
    for (uint32_t i = 0; i < E + R; i++) conf[i] = random_value() * 0.002f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *hidden = malloc((size_t)B * E * 4), *logits = malloc((size_t)B * V * 4);
    CHECK(hidden && logits);
    for (uint32_t i = 0; i < B * E; i++) hidden[i] = random_value() * 0.5f;
    for (uint64_t i = 0; i < (uint64_t)B * V; i++) logits[i] = random_value();
    ds4_gpu_tensor *th = upload(hidden, (size_t)B * E * 4), *tl = upload(logits, (size_t)B * V * 4);
    ds4_gpu_tensor *st = upload(NULL, 4096), *parts = upload(NULL, 2u * 4096u * 4u);
    CHECK(th && tl && st && parts && ds4_gpu_dspark_draft_bf16_partials(V) <= 4096u);
    const int32_t first = 4242;
    int ok_all = 1;
    for (int pass = 0; pass < 2; pass++) {
        const float tau = pass ? 0.2f : 0.0f;
        CHECK(ds4_gpu_tensor_fill_f32(st, NAN, 1024) && ds4_gpu_tensor_fill_f32(parts, NAN, 2u * 4096u));
        ds4_gpu_dspark_draft_set_rule(0.0f, 1.0f, tau);
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_dspark_draft_markov_bf16_tensor(st, parts, th, tl, model, bytes, 0, mk, 2u * mk, E, R, V, B,
                                                      first, 0.0f, 1u, 0.0f));
        CHECK(ds4_gpu_end_commands());
        dspark_state_host h;
        CHECK(ds4_gpu_tensor_read(st, 0, &h, sizeof(h)));
        uint32_t bad_conf = 0, bad_tok = 0, want = B;
        double cum = 1.0;
        for (uint32_t d = 0; d < B && d <= h.produced; d++) {
            const int32_t prev = d ? h.tokens[d - 1] : first;
            CHECK(prev >= 0 && prev < V);
            double c = 0.0;
            for (uint32_t k = 0; k < E; k++) c += (double)conf[k] * hidden[(uint64_t)d * E + k];
            for (uint32_t k = 0; k < R; k++) c += (double)conf[E + k] * bf16_bits_value(w1[(uint64_t)prev * R + k]);
            if (fabs(c - h.confs[d]) > 1e-3 * fabs(c) + 1e-6) bad_conf++;
            cum *= 1.0 / (1.0 + exp(-c));
            if (d < h.produced) {
                double best = -INFINITY, got = -INFINITY;
                for (uint32_t v = 0; v < V; v++) {
                    double sc = logits[(uint64_t)d * V + v];
                    for (uint32_t k = 0; k < R; k++)
                        sc += (double)bf16_bits_value(w2[(uint64_t)v * R + k]) *
                              bf16_bits_value(w1[(uint64_t)prev * R + k]);
                    if (sc > best) best = sc;
                    if ((int32_t)v == h.tokens[d]) got = sc;
                }
                if (!(got >= best - 1e-4)) bad_tok++;
            }
            if (cum < tau) {
                want = d ? d : 1u;
                break;
            }
        }
        fprintf(stderr, "DSpark BF16 Markov draft (vocabulary %u, rank %u, block %u, tau %.1f): %u positions, "
                        "%u confidences and %u tokens off the host's, produced %u (host %u)%s\n",
                V, R, B, (double)tau, h.produced, bad_conf, bad_tok, h.produced, want,
                pass ? "" : ", the rule never stopping");
        ok_all &= bad_conf == 0 && bad_tok == 0 && h.produced == want;
    }
    ds4_gpu_tensor_free(th); ds4_gpu_tensor_free(tl); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(parts);
    free(hidden); free(logits); free(model);
    return ok_all;
}

static int check_formp_bench(void) {
    enum { EMBD = 5120, NE = 384, FF = 2304, COPIES = 24 };
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint32_t reps = getenv("DS4_TEST_FORMP_REPS") ? (uint32_t)atoi(getenv("DS4_TEST_FORMP_REPS")) : 7u;
    const uint64_t router_b = (uint64_t)NE * EMBD * 4, q8_b = (uint64_t)EMBD / 32 * FF * sizeof(q8_block);
    const uint64_t copy_b = (router_b + 2 * q8_b + NE * 4 + 4095) / 4096 * 4096;
    uint64_t bytes = (COPIES * copy_b + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    for (uint32_t c = 0; c < COPIES; c++) {
        char *base = (char *)model + c * copy_b;
        float *rw = (float *)base;
        for (uint64_t i = 0; i < (uint64_t)NE * EMBD; i++) rw[i] = random_value() * 0.01f;
        q8_block *w = (q8_block *)(base + router_b);
        for (uint64_t i = 0; i < 2 * q8_b / sizeof(q8_block); i++) {
            w[i].d = scales[i % 4];
            for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
        }
        float *bias = (float *)(base + router_b + 2 * q8_b);
        for (int e = 0; e < NE; e++) bias[e] = (e % 5) * 0.0625f - 0.125f;
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *hx = malloc(EMBD * 4);
    CHECK(hx);
    for (int i = 0; i < EMBD; i++) hx[i] = random_value() * 0.5f;
    ds4_gpu_tensor *x = upload(hx, EMBD * 4), *lg = upload(NULL, 512 * 4), *pr = upload(NULL, 512 * 4);
    ds4_gpu_tensor *id = upload(NULL, 8 * 4), *wt = upload(NULL, 8 * 4), *md = upload(NULL, FF * 4);
    ds4_gpu_tensor *pg = upload(NULL, FF * 4), *pu = upload(NULL, FF * 4);
    CHECK(x && lg && pr && id && wt && md && pg && pu);
    double t[3][16];
    const char arms_order[] = {0, 1, 1, 0};
    uint32_t n_arm[3] = {0, 0, 0};
    for (uint32_t rep = 0; rep < reps + 1; rep++) {
        for (int k = 0; k < 5; k++) {
            const int arm = k < 4 ? arms_order[k] : 2;
            CHECK(ds4_gpu_synchronize());
            const double t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t c = 0; c < COPIES; c++) {
                const uint64_t off = c * copy_b;
                if (arm != 0)
                    CHECK(ds4_gpu_matmul_q8_0_tensor(pg, model, bytes, off + router_b, EMBD, FF, x, 1) &&
                          ds4_gpu_matmul_q8_0_tensor(pu, model, bytes, off + router_b + q8_b, EMBD, FF, x, 1));
                if (arm != 2)
                    CHECK(ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(id, wt, pr, lg, md, model, bytes,
                          off, off + router_b + 2 * q8_b, true, off + router_b, off + router_b + q8_b,
                          EMBD, NE, FF, x, 10.0f, 1.5f) == 1);
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            const double us = (monotonic_seconds() - t0) * 1e6 / COPIES;
            if (rep > 0 && n_arm[arm] < 16) t[arm][n_arm[arm]++] = us;
        }
    }
    double med[3];
    for (int arm = 0; arm < 3; arm++) {
        for (uint32_t a = 1; a < n_arm[arm]; a++)
            for (uint32_t b = a; b > 0 && t[arm][b] < t[arm][b - 1]; b--) {
                const double tt = t[arm][b]; t[arm][b] = t[arm][b - 1]; t[arm][b - 1] = tt;
            }
        med[arm] = t[arm][n_arm[arm] / 2];
    }
    const double cached = med[1] - med[2];
    double tb[16];
    uint32_t nb = 0;
    for (uint32_t rep = 0; rep < reps + 1; rep++) {
        CHECK(ds4_gpu_synchronize());
        const double t0 = monotonic_seconds();
        CHECK(ds4_gpu_begin_commands());
        for (int k = 0; k < 240; k++) CHECK(ds4_gpu_core_quantize(md, 32, 1, DS4_GPU_ACT_BF16));
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        if (rep > 0 && nb < 16) tb[nb++] = (monotonic_seconds() - t0) * 1e6 / 240.0;
    }
    for (uint32_t a = 1; a < nb; a++)
        for (uint32_t b = a; b > 0 && tb[b] < tb[b - 1]; b--) { const double tt = tb[b]; tb[b] = tb[b - 1]; tb[b - 1] = tt; }
    fprintf(stderr, "Form P bench: a dispatch with nothing in it costs %.2f us in a command batch (median of %u "
                    "batches of 240)\n", tb[nb / 2], nb);
    fprintf(stderr, "Form P bench, V4.1 shapes, %u copies, medians of %u/%u/%u batches: router + shared mid fresh "
                    "%.1f us (%.0f GB/s of %.1f MB); the shared gate and up read alone %.1f us (%.0f GB/s of %.1f MB); "
                    "both %.1f us, so the dispatch after the reads %.1f us: %.1f us a layer saved if a persistent "
                    "dispatch hid the reads entirely\n",
            COPIES, n_arm[0], n_arm[1], n_arm[2], med[0], (router_b + 2 * q8_b) / med[0] / 1e3,
            (router_b + 2 * q8_b) / 1e6, med[2], 2 * q8_b / med[2] / 1e3, 2 * q8_b / 1e6, med[1], cached,
            med[0] - cached);
    ds4_gpu_tensor *all[] = {x, lg, pr, id, wt, md, pg, pu};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(hx); free(model);
    return 1;
}

static int check_tp_rows_out(void) {
    enum { EMBD = 5120, LOW = 8192, RMAX = 8, GROUPS = 8, GROUP_DIM = 4096, RANK = 1024, GH = 8, D = 512 };
    const uint32_t rounds = getenv("DS4_TEST_TP_ROWS_ROUNDS") ? (uint32_t)atoi(getenv("DS4_TEST_TP_ROWS_ROUNDS")) : 12u;
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint64_t outb_b = (uint64_t)LOW / 32 * EMBD * sizeof(q8_block);
    const uint64_t row_a = (uint64_t)GROUP_DIM / 32 * sizeof(q8_block);
    const uint64_t outa_b = (uint64_t)GROUPS * RANK * row_a, off_outa = outb_b;
    const uint64_t bytes = (outb_b + outa_b + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    q8_block *w = model;
    for (uint64_t i = 0; i < (outb_b + outa_b) / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    static const uint32_t cuts[][2] = {{0, 4}, {4, 4}, {0, 5}, {5, 3}, {0, 3}, {3, 5},
                                       {0, 3}, {3, 3}, {6, 2}, {0, 2}, {2, 3}};
    ds4_gpu_tensor *heads = upload(NULL, (uint64_t)RMAX * GROUPS * GH * D * 4);
    ds4_gpu_tensor *low = upload(NULL, (uint64_t)RMAX * LOW * 4), *low_ref = upload(NULL, (uint64_t)RMAX * LOW * 4);
    ds4_gpu_tensor *block = upload(NULL, (uint64_t)RMAX * EMBD * 4), *block_ref = upload(NULL, (uint64_t)RMAX * EMBD * 4);
    float *h = malloc((size_t)RMAX * GROUPS * GH * D * 4);
    CHECK(heads && low && low_ref && block && block_ref && h);
    uint64_t low_values = 0, block_values = 0, parted_low = 0, parted_block = 0;
    for (uint32_t round = 0; round < rounds; round++)
    for (size_t c = 0; c < sizeof(cuts) / sizeof(*cuts); c++)
    for (uint32_t n = 2; n <= RMAX; n++) {
        const uint32_t g0 = cuts[c][0], ng = cuts[c][1], q_dim = ng * GH * D, cols = ng * RANK;
        for (uint32_t i = 0; i < n * q_dim; i++) h[i] = random_value() * 0.8f;
        CHECK(ds4_gpu_tensor_write(heads, 0, h, (uint64_t)n * q_dim * 4));
        CHECK(ds4_gpu_tensor_fill_f32(low, NAN, RMAX * LOW) && ds4_gpu_tensor_fill_f32(low_ref, NAN, RMAX * LOW) &&
              ds4_gpu_tensor_fill_f32(block, NAN, RMAX * EMBD) && ds4_gpu_tensor_fill_f32(block_ref, NAN, RMAX * EMBD));
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < n; r++) {
            ds4_gpu_tensor *hd = ds4_gpu_tensor_view(heads, (uint64_t)r * q_dim * 4, (uint64_t)q_dim * 4);
            ds4_gpu_tensor *lw = ds4_gpu_tensor_view(low_ref, (uint64_t)r * cols * 4, (uint64_t)cols * 4);
            ds4_gpu_tensor *bk = ds4_gpu_tensor_view(block_ref, (uint64_t)r * EMBD * 4, EMBD * 4);
            CHECK(hd && lw && bk);
            CHECK(ds4_gpu_attention_output_low_q8_tensor(lw, model, bytes, off_outa + (uint64_t)g0 * RANK * row_a,
                                                         GROUP_DIM, RANK, ng, hd) &&
                  ds4_gpu_core_quantize(lw, cols, 1, DS4_GPU_ACT_BF16) &&
                  ds4_gpu_matmul_quant_kslice_tensor(bk, model, bytes, 0, 8u , LOW,
                                                     (uint64_t)g0 * RANK, cols, EMBD, lw, 0));
            ds4_gpu_tensor_free(hd); ds4_gpu_tensor_free(lw); ds4_gpu_tensor_free(bk);
        }
        ds4_gpu_core_store_bf16_begin();
        CHECK(ds4_gpu_attention_output_low_q8_rows_range_tensor(low, 0, ng, model, bytes, off_outa, GROUP_DIM, RANK,
                                                                GROUPS, g0, ng, heads, 0, q_dim, n));
        if (!ds4_gpu_core_store_bf16_end()) CHECK(ds4_gpu_core_quantize(low, cols, n, DS4_GPU_ACT_BF16));
        CHECK(ds4_gpu_matmul_q8_0_kslice_tok_tensor(block, model, bytes, 0, LOW, (uint64_t)g0 * RANK, cols, EMBD,
                                                    low, 0, cols, n));
        CHECK(ds4_gpu_end_commands());
        parted_low += fusion_partings(low_ref, low, n * cols);
        parted_block += fusion_partings(block_ref, block, n * EMBD);
        low_values += (uint64_t)n * cols;
        block_values += (uint64_t)n * EMBD;
        if (round == 0 && n == RMAX) {
            CHECK(fusion_compare("rank rows: output a", low_ref, low, n * cols));
        }
    }
    fprintf(stderr, "V4.1 a rank's verify rows, output a over its groups and output b's K-slice against the one-row "
                    "rank's, 2-8 rows, %zu cuts, %u rounds: output a %llu of %llu values parted, output b %llu of %llu\n",
            sizeof(cuts) / sizeof(*cuts), rounds, (unsigned long long)parted_low, (unsigned long long)low_values,
            (unsigned long long)parted_block, (unsigned long long)block_values);
    CHECK(parted_low == 0 && parted_block == 0);
    ds4_gpu_tensor_free(heads); ds4_gpu_tensor_free(low); ds4_gpu_tensor_free(low_ref);
    ds4_gpu_tensor_free(block); ds4_gpu_tensor_free(block_ref);
    free(h);
    free(model);
    return 1;
}

static int check_outb_rows(void) {
    enum { EMBD = 5120, LOW = 8192, HC = 4, SPLIT = 2 * HC + HC * HC, RMAX = 8,
           GROUPS = 8, GROUP_DIM = 4096, RANK = 1024, HEADS = GROUPS * GROUP_DIM };
    const uint32_t rounds = getenv("DS4_TEST_OUTB_ROUNDS") ? (uint32_t)atoi(getenv("DS4_TEST_OUTB_ROUNDS")) : 40u;
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint64_t outb_b = (uint64_t)LOW / 32 * EMBD * sizeof(q8_block);
    const uint64_t outa_b = (uint64_t)GROUPS * RANK * (GROUP_DIM / 32) * sizeof(q8_block), off_outa = outb_b;
    const uint64_t bytes = (outb_b + outa_b + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    q8_block *w = model;
    for (uint64_t i = 0; i < (outb_b + outa_b) / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *heads = upload(NULL, (uint64_t)RMAX * HEADS * 4);
    ds4_gpu_tensor *low_a = upload(NULL, (uint64_t)RMAX * LOW * 4), *low_a_ref = upload(NULL, (uint64_t)RMAX * LOW * 4);
    ds4_gpu_tensor *low_a_rb = upload(NULL, (uint64_t)RMAX * LOW * 4);
    CHECK(heads && low_a && low_a_ref && low_a_rb);
    uint64_t parted_low = 0, parted_low_rb = 0, took = 0, calls = 0;
    ds4_gpu_tensor *low = upload(NULL, (uint64_t)RMAX * LOW * 4), *res = upload(NULL, (uint64_t)RMAX * HC * EMBD * 4);
    ds4_gpu_tensor *split = upload(NULL, (uint64_t)RMAX * SPLIT * 4);
    ds4_gpu_tensor *hc = upload(NULL, (uint64_t)RMAX * HC * EMBD * 4), *block = upload(NULL, (uint64_t)RMAX * EMBD * 4);
    ds4_gpu_tensor *hc_ref = upload(NULL, (uint64_t)RMAX * HC * EMBD * 4), *block_ref = upload(NULL, (uint64_t)RMAX * EMBD * 4);
    float *h = malloc((size_t)RMAX * (HEADS > HC * EMBD ? HEADS : HC * EMBD) * 4);
    CHECK(low && res && split && hc && block && hc_ref && block_ref && h);
    uint64_t values = 0, parted_hc = 0, parted_block = 0;
    for (uint32_t round = 0; round < rounds; round++) {
        for (uint32_t n = 2; n <= RMAX; n++) {
            for (uint32_t i = 0; i < n * LOW; i++) h[i] = random_value() * 0.11f + random_value() * 1.0e-3f;
            CHECK(ds4_gpu_tensor_write(low, 0, h, (uint64_t)n * LOW * 4));
            for (uint32_t i = 0; i < n * HC * EMBD; i++) h[i] = random_value() * 2.0f;
            CHECK(ds4_gpu_tensor_write(res, 0, h, (uint64_t)n * HC * EMBD * 4));
            for (uint32_t r = 0; r < n; r++)
                for (int i = 0; i < SPLIT; i++)
                    h[r * SPLIT + i] = i < HC ? random_value() * 0.5f + 0.5f
                                     : i < 2 * HC ? random_value() + 1.0f : random_value() * 0.5f + 0.5f;
            CHECK(ds4_gpu_tensor_write(split, 0, h, (uint64_t)n * SPLIT * 4));
            for (uint32_t i = 0; i < n * HEADS; i++) h[i] = random_value() * 0.8f;
            CHECK(ds4_gpu_tensor_write(heads, 0, h, (uint64_t)n * HEADS * 4));
            CHECK(ds4_gpu_tensor_fill_f32(low_a, NAN, n * LOW) && ds4_gpu_tensor_fill_f32(low_a_ref, NAN, n * LOW) &&
                  ds4_gpu_tensor_fill_f32(low_a_rb, NAN, n * LOW));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *hd = ds4_gpu_tensor_view(heads, (uint64_t)r * HEADS * 4, HEADS * 4);
                ds4_gpu_tensor *lw = ds4_gpu_tensor_view(low_a_ref, (uint64_t)r * LOW * 4, LOW * 4);
                CHECK(hd && lw);
                CHECK(ds4_gpu_attention_output_low_q8_tensor(lw, model, bytes, off_outa, GROUP_DIM, RANK, GROUPS, hd));
                ds4_gpu_tensor_free(hd); ds4_gpu_tensor_free(lw);
            }
            CHECK(ds4_gpu_core_quantize(low_a_ref, LOW, n, DS4_GPU_ACT_BF16));
            CHECK(ds4_gpu_attention_output_low_q8_rows_tensor(low_a, model, bytes, off_outa, GROUP_DIM, RANK, GROUPS,
                                                              heads, n) &&
                  ds4_gpu_core_quantize(low_a, LOW, n, DS4_GPU_ACT_BF16));
            ds4_gpu_core_store_bf16_begin();
            CHECK(ds4_gpu_attention_output_low_q8_rows_tensor(low_a_rb, model, bytes, off_outa, GROUP_DIM, RANK,
                                                              GROUPS, heads, n));
            const int taken = ds4_gpu_core_store_bf16_end();
            if (!taken) CHECK(ds4_gpu_core_quantize(low_a_rb, LOW, n, DS4_GPU_ACT_BF16));
            took += taken != 0; calls++;
            CHECK(ds4_gpu_end_commands());
            parted_low += fusion_partings(low_a_ref, low_a, n * LOW);
            parted_low_rb += fusion_partings(low_a_ref, low_a_rb, n * LOW);
            if (round == 0) CHECK(fusion_compare("output a rows", low_a_ref, low_a, n * LOW));
            CHECK(ds4_gpu_tensor_fill_f32(hc, NAN, n * HC * EMBD) && ds4_gpu_tensor_fill_f32(block, NAN, n * EMBD) &&
                  ds4_gpu_tensor_fill_f32(hc_ref, NAN, n * HC * EMBD) && ds4_gpu_tensor_fill_f32(block_ref, NAN, n * EMBD));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *lr = ds4_gpu_tensor_view(low, (uint64_t)r * LOW * 4, LOW * 4);
                ds4_gpu_tensor *rr = ds4_gpu_tensor_view(res, (uint64_t)r * HC * EMBD * 4, HC * EMBD * 4);
                ds4_gpu_tensor *sr = ds4_gpu_tensor_view(split, (uint64_t)r * SPLIT * 4, SPLIT * 4);
                ds4_gpu_tensor *hr = ds4_gpu_tensor_view(hc_ref, (uint64_t)r * HC * EMBD * 4, HC * EMBD * 4);
                ds4_gpu_tensor *br = ds4_gpu_tensor_view(block_ref, (uint64_t)r * EMBD * 4, EMBD * 4);
                CHECK(lr && rr && sr && hr && br);
                CHECK(ds4_gpu_matmul_q8_0_hc_expand_rbf16_tensor(hr, br, model, bytes, 0, LOW, EMBD, lr, rr, sr, EMBD, HC));
                ds4_gpu_tensor_free(lr); ds4_gpu_tensor_free(rr); ds4_gpu_tensor_free(sr);
                ds4_gpu_tensor_free(hr); ds4_gpu_tensor_free(br);
            }
            CHECK(ds4_gpu_matmul_q8_0_hc_expand_rows_rbf16_tensor(hc, block, model, bytes, 0, LOW, EMBD, low, res, split,
                                                                  EMBD, HC, n));
            CHECK(ds4_gpu_end_commands());
            parted_hc += fusion_partings(hc_ref, hc, n * HC * EMBD);
            parted_block += fusion_partings(block_ref, block, n * EMBD);
            values += (uint64_t)n * HC * EMBD;
            if (round == 0) {
                CHECK(fusion_compare("output b rows: stream", hc_ref, hc, n * HC * EMBD));
                CHECK(fusion_compare("output b rows: block", block_ref, block, n * EMBD));
            }
        }
    }
    fprintf(stderr, "V4.1 output a over 2-8 rows against the one-row kernel, %u rounds: %llu of %llu values parted; "
                    "rounded at the store (%llu of %llu calls) %llu parted\n",
            rounds, (unsigned long long)parted_low, (unsigned long long)(values / (HC * EMBD) * LOW),
            (unsigned long long)took, (unsigned long long)calls, (unsigned long long)parted_low_rb);
    fprintf(stderr, "V4.1 output b + expand over 2-8 rows against the one-row kernel, %u rounds: %llu of %llu stream "
                    "values and %llu blocks' values parted\n", rounds, (unsigned long long)parted_hc,
            (unsigned long long)values, (unsigned long long)parted_block);
    ds4_gpu_tensor *all[] = {heads, low_a, low_a_ref, low_a_rb, low, res, split, hc, block, hc_ref, block_ref};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(model);
    return parted_low == 0 && parted_low_rb == 0 && took == calls && parted_hc == 0 && parted_block == 0;
}

static int check_router_wide(void) {
    enum { MAX_N = 512, USED = 6 };
    const size_t page = (size_t)getpagesize();
    float *bias = NULL;
    CHECK(posix_memalign((void **)&bias, page, page) == 0);
    for (unsigned e = 0; e < MAX_N; e++) bias[e] = (e % 5) * 0.0625f - 0.125f;
    CHECK(ds4_gpu_set_model_map(bias, page));
    float host[MAX_N];
    ds4_gpu_tensor *logits = upload(NULL, MAX_N * 4);
    ds4_gpu_tensor *probs[2] = {upload(NULL, MAX_N * 4), upload(NULL, MAX_N * 4)};
    ds4_gpu_tensor *ids[2] = {upload(NULL, USED * 4), upload(NULL, USED * 4)};
    ds4_gpu_tensor *wts[2] = {upload(NULL, USED * 4), upload(NULL, USED * 4)};
    CHECK(logits && probs[0] && probs[1] && ids[0] && ids[1] && wts[0] && wts[1]);
    static const unsigned widths[] = {260, 320, 384, 448, 512};
    unsigned cases = 0;
    for (unsigned wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
        const unsigned n = widths[wi];
        for (int mode = 0; mode < 4; mode++) {
            for (int with_bias = 0; with_bias < 2; with_bias++) {
                for (unsigned i = 0; i < n; i++) {
                    const float r = random_value();
                    host[i] = mode == 0 ? r * 6.0f :
                              mode == 1 ? (float)((int)(r * 4.0f)) * 0.5f :
                              mode == 2 ? r * 40.0f :
                              (i % 7 == 3 ? 3.0f : r * 0.01f);
                }
                CHECK(ds4_gpu_tensor_write(logits, 0, host, n * 4));
                for (int arm = 0; arm < 2; arm++) {
                    if (arm) unsetenv("DS4_METAL_DISABLE_ROUTER_SELECT_WIDE");
                    else setenv("DS4_METAL_DISABLE_ROUTER_SELECT_WIDE", "1", 1);
                    ds4_gpu_test_set_flags(arm ? DS4_GPU_TEST_REQUIRE_ROUTER_WIDE : 0u);
                    CHECK(ds4_gpu_tensor_fill_f32(probs[arm], NAN, MAX_N) &&
                          ds4_gpu_tensor_fill_f32(wts[arm], NAN, USED));
                    CHECK(ds4_gpu_router_select_tensor(ids[arm], wts[arm], probs[arm], bias, page,
                        0, 0, 0, 0, n, USED, 1.5f, 0, 0, with_bias != 0, false, logits));
                }
                CHECK(ds4_gpu_synchronize());
                const float *p0 = ds4_gpu_tensor_contents(probs[0]), *p1 = ds4_gpu_tensor_contents(probs[1]);
                const int32_t *i0 = ds4_gpu_tensor_contents(ids[0]), *i1 = ds4_gpu_tensor_contents(ids[1]);
                const float *w0 = ds4_gpu_tensor_contents(wts[0]), *w1 = ds4_gpu_tensor_contents(wts[1]);
                CHECK(p0 && p1 && i0 && i1 && w0 && w1);
                if (memcmp(p0, p1, n * 4) || memcmp(i0, i1, USED * 4) || memcmp(w0, w1, USED * 4)) {
                    fprintf(stderr, "router wide n=%u mode=%d bias=%d differs:\n", n, mode, with_bias);
                    for (unsigned k = 0; k < USED; k++)
                        fprintf(stderr, "  %u: general %d %.9g, fused %d %.9g\n", k, i0[k], w0[k], i1[k], w1[k]);
                    for (unsigned k = 0; k < n; k++)
                        if (memcmp(p0 + k, p1 + k, 4)) { fprintf(stderr, "  prob %u: %.9g vs %.9g\n", k, p0[k], p1[k]); break; }
                    return 0;
                }
                cases++;
            }
        }
    }
    unsetenv("DS4_METAL_DISABLE_ROUTER_SELECT_WIDE");
    ds4_gpu_test_set_flags(0u);
    ds4_gpu_tensor *all[] = {logits, probs[0], probs[1], ids[0], ids[1], wts[0], wts[1]};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(bias);
    fprintf(stderr, "V4.1 router in one dispatch (%u cases, widths 260-512): exact\n", cases);
    return 1;
}

static int seam_rounds(void) {
    return getenv("DS4_TEST_SEAM_ROUNDS") ? atoi(getenv("DS4_TEST_SEAM_ROUNDS")) : 3;
}

static void seam_draw(uint16_t *fn, uint64_t n, float *scale, float *base, int mix, int round) {
    const float wmag = round % 3 == 0 ? 0.02f : round % 3 == 1 ? 0.2f : 1.0f;
    for (uint64_t i = 0; i < n; i++) {
        _Float16 hv = (_Float16)(random_value() * wmag);
        memcpy(fn + i, &hv, 2);
    }
    for (int i = 0; i < 3; i++) scale[i] = 0.05f + fabsf(random_value()) * 0.6f;
    const float bmag = round % 4 == 0 ? 0.25f : round % 4 == 1 ? 1.0f : round % 4 == 2 ? 4.0f : 0.05f;
    for (int i = 0; i < mix; i++) base[i] = random_value() * bmag;
}

static int check_seam_prev_pre(void) {
    enum { EMBD = 5120, HC = 4, N = EMBD * HC, MIX = 24 };
    const float eps = 1.0e-6f, hc_eps = 1.0e-6f;
    const uint32_t iters = 20;
    const uint64_t fn_b = (uint64_t)N * MIX * 2, scale_off = fn_b, base_off = fn_b + 64, norm_off = fn_b + 256;
    uint64_t bytes = norm_off + EMBD * 4;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    uint16_t *fn = model;
    for (uint64_t i = 0; i < (uint64_t)N * MIX; i++) {
        _Float16 h = (_Float16)(random_value() * 0.02f);
        memcpy(fn + i, &h, 2);
    }
    float *scale = (float *)((char *)model + scale_off), *base = (float *)((char *)model + base_off);
    float *normw = (float *)((char *)model + norm_off);
    scale[0] = 0.75f; scale[1] = 0.5f; scale[2] = 0.33f;
    for (int i = 0; i < MIX; i++) base[i] = random_value() * 0.25f;
    for (int i = 0; i < EMBD; i++) normw[i] = 0.8f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *h = malloc((size_t)N * 4);
    CHECK(h);
    for (int i = 0; i < N; i++) h[i] = random_value() * 0.9f + random_value() * 1.0e-3f;
    ds4_gpu_tensor *res = upload(h, (uint64_t)N * 4);
    float pre[HC] = { 0.31f, 0.27f, 0.22f, 0.19f };
    for (int i = 0; i < HC; i++) pre[i] += random_value() * 0.01f;
    ds4_gpu_tensor *pre_prev = upload(pre, sizeof(pre));
    ds4_gpu_tensor *flat = upload(NULL, (uint64_t)N * 4);
    ds4_gpu_tensor *mix_r = upload(NULL, 32 * 4), *mix_f = upload(NULL, 32 * 4);
    ds4_gpu_tensor *split_r = upload(NULL, 32 * 4), *split_f = upload(NULL, 32 * 4);
    ds4_gpu_tensor *x_r = upload(NULL, EMBD * 4), *x_f = upload(NULL, EMBD * 4);
    ds4_gpu_tensor *n_r = upload(NULL, EMBD * 4), *n_f = upload(NULL, EMBD * 4);
    ds4_gpu_tensor *mix_p = upload(NULL, 32 * 4), *split_p = upload(NULL, 32 * 4);
    ds4_gpu_tensor *x_p = upload(NULL, EMBD * 4), *n_p = upload(NULL, EMBD * 4);
    CHECK(res && pre_prev && flat && mix_r && mix_f && split_r && split_f && x_r && x_f && n_r && n_f);
    CHECK(mix_p && split_p && x_p && n_p);
    const int rounds = seam_rounds();
    for (int round = 0; round < rounds; round++) {
        if (round >= 3) {
            seam_draw(fn, (uint64_t)N * MIX, scale, base, MIX, round);
            const float smag = round % 5 == 0 ? 0.05f : round % 5 == 1 ? 0.5f : round % 5 == 2 ? 3.0f : 1.0f;
            for (int i = 0; i < N; i++) h[i] = random_value() * smag;
            CHECK(ds4_gpu_tensor_write(res, 0, h, (uint64_t)N * 4));
            for (int i = 0; i < HC; i++) pre[i] = 0.05f + fabsf(random_value()) * 0.3f;
            CHECK(ds4_gpu_tensor_write(pre_prev, 0, pre, sizeof(pre)));
        } else if (round) {
            for (int i = 0; i < N; i++) h[i] = random_value() * (round == 1 ? 3.0f : 0.05f);
            CHECK(ds4_gpu_tensor_write(res, 0, h, (uint64_t)N * 4));
            for (int i = 0; i < HC; i++) pre[i] = 0.25f + random_value() * 0.2f;
            CHECK(ds4_gpu_tensor_write(pre_prev, 0, pre, sizeof(pre)));
        }
        ds4_gpu_tensor *outs[] = {mix_r, mix_f, split_r, split_f, x_r, x_f, n_r, n_f, mix_p, split_p, x_p, n_p};
        for (unsigned i = 0; i < sizeof(outs) / sizeof(*outs); i++)
            CHECK(ds4_gpu_tensor_fill_f32(outs[i], NAN, ds4_gpu_tensor_bytes(outs[i]) / 4));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_rms_norm_plain_tensor(flat, res, N, eps) &&
              ds4_gpu_matmul_f16_tensor(mix_r, model, bytes, 0, N, MIX, flat, 1) &&
              ds4_gpu_hc_split_sinkhorn_tensor(split_r, mix_r, model, bytes, scale_off, base_off, HC, iters, hc_eps) &&
              ds4_gpu_hc_weighted_sum_tensor(x_r, res, pre_prev, EMBD, HC) &&
              ds4_gpu_core_quantize(x_r, EMBD, 1, DS4_GPU_ACT_BF16) &&
              ds4_gpu_rms_norm_weight_tensor(n_r, x_r, model, bytes, norm_off, EMBD, eps) &&
              ds4_gpu_core_quantize(n_r, EMBD, 1, DS4_GPU_ACT_BF16));
        CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(mix_f, x_f, n_f, split_f, res, pre_prev, model, bytes,
              0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps) == 1);
        CHECK(ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mix_p, x_p, n_p, split_p, res, pre_prev, model, bytes,
              0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps, 1) == 1);
        CHECK(ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mix_p, x_p, n_p, split_p, res, pre_prev, model, bytes,
              0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps, 2) == 1);
        CHECK(ds4_gpu_end_commands());
        float a[EMBD], b[EMBD];
        struct { const char *name; ds4_gpu_tensor *r, *f; uint32_t n; } cmp[] = {
            {"mix", mix_r, mix_f, MIX}, {"split", split_r, split_f, MIX},
            {"collapse", x_r, x_f, EMBD}, {"norm", n_r, n_f, EMBD},
            {"half 2's mix", mix_r, mix_p, MIX}, {"half 2's split", split_r, split_p, MIX},
            {"half 1's collapse", x_r, x_p, EMBD}, {"half 1's norm", n_r, n_p, EMBD}};
        for (unsigned c = 0; c < 8; c++) {
            CHECK(ds4_gpu_tensor_read(cmp[c].r, 0, a, cmp[c].n * 4) && ds4_gpu_tensor_read(cmp[c].f, 0, b, cmp[c].n * 4));
            for (uint32_t i = 0; i < cmp[c].n; i++) {
                if (memcmp(a + i, b + i, 4)) {
                    fprintf(stderr, "seam round %d of %d %s index %u: fused %.9g, separate %.9g\n",
                            round, rounds, cmp[c].name, i, b[i], a[i]);
                    return 0;
                }
            }
        }
    }
    double t_all[9][9];
    for (int rep = -3; rep < 9; rep++) {
        for (int path = 0; path < 9; path++) {
            const double begin = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int call = 0; call < 40; call++) {
                if (path == 0)
                    CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(mix_f, x_f, n_f, split_f, res, pre_prev, model, bytes,
                          0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps) == 1);
                else if (path == 1)
                    CHECK(ds4_gpu_rms_norm_plain_tensor(flat, res, N, eps) &&
                          ds4_gpu_matmul_f16_tensor(mix_r, model, bytes, 0, N, MIX, flat, 1) &&
                          ds4_gpu_hc_split_sinkhorn_tensor(split_r, mix_r, model, bytes, scale_off, base_off, HC, iters, hc_eps) &&
                          ds4_gpu_hc_weighted_sum_tensor(x_r, res, pre_prev, EMBD, HC) &&
                          ds4_gpu_core_quantize(x_r, EMBD, 1, DS4_GPU_ACT_BF16) &&
                          ds4_gpu_rms_norm_weight_tensor(n_r, x_r, model, bytes, norm_off, EMBD, eps) &&
                          ds4_gpu_core_quantize(n_r, EMBD, 1, DS4_GPU_ACT_BF16));
                else if (path == 2)
                    CHECK(ds4_gpu_matmul_f16_tensor(mix_r, model, bytes, 0, N, MIX, flat, 1));
                else if (path == 3)
                    CHECK(ds4_gpu_rms_norm_plain_tensor(flat, res, N, eps));
                else if (path == 4)
                    CHECK(ds4_gpu_hc_split_sinkhorn_tensor(split_r, mix_r, model, bytes, scale_off, base_off, HC, iters, hc_eps));
                else if (path == 5)
                    CHECK(ds4_gpu_hc_weighted_sum_tensor(x_r, res, pre_prev, EMBD, HC));
                else if (path == 6)
                    CHECK(ds4_gpu_rms_norm_weight_tensor(n_r, x_r, model, bytes, norm_off, EMBD, eps));
                else
                    CHECK(ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mix_p, x_p, n_p, split_p, res, pre_prev, model,
                          bytes, 0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps, path - 6) == 1);
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            if (rep >= 0) t_all[path][rep] = (monotonic_seconds() - begin) * 1e6 / 40;
        }
    }
    double us[9];
    for (int path = 0; path < 9; path++) {
        double *v = t_all[path];
        for (int i = 1; i < 9; i++)
            for (int j = i; j > 0 && v[j] < v[j - 1]; j--) { const double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
        us[path] = v[4];
    }
    ds4_gpu_tensor *all[] = {res, pre_prev, flat, mix_r, mix_f, split_r, split_f, x_r, x_f, n_r, n_f,
                             mix_p, split_p, x_p, n_p};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(model);
    fprintf(stderr, "V4.1 seam halves: the collapse and its norm %.1f us, the mix and its split %.1f us a call\n",
            us[7], us[8]);
    fprintf(stderr, "V4.1 seam in one dispatch (norm, mix, split, collapse, norm; 3 streams), and its two halves: exact; "
                    "fused %.1f us, five dispatches %.1f us; alone: the mix matvec %.1f, the plain norm %.1f, "
                    "Sinkhorn %.1f, the collapse %.1f, the norm %.1f us a call\n", us[0], us[1], us[2], us[3], us[4], us[5], us[6]);
    return 1;
}

static int check_seam_fold(void) {
    enum { EMBD = 5120, HC = 4, N = EMBD * HC, MIX = 24, QIN = 1280, QOUT = 32768 };
    const float eps = 1.0e-6f, hc_eps = 1.0e-6f;
    const uint32_t iters = 20;
    const uint64_t qrow = (QIN / 32) * 34;
    const uint64_t fn_b = (uint64_t)N * MIX * 2, scale_off = fn_b, base_off = fn_b + 64, norm_off = fn_b + 256;
    const uint64_t q_off = (norm_off + EMBD * 4 + 4095) / 4096 * 4096;
    uint64_t bytes = q_off + (uint64_t)QOUT * qrow;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    uint16_t *fn = model;
    for (uint64_t i = 0; i < (uint64_t)N * MIX; i++) {
        _Float16 h = (_Float16)(random_value() * 0.02f);
        memcpy(fn + i, &h, 2);
    }
    float *scale = (float *)((char *)model + scale_off), *base = (float *)((char *)model + base_off);
    float *normw = (float *)((char *)model + norm_off);
    scale[0] = 0.75f; scale[1] = 0.5f; scale[2] = 0.33f;
    for (int i = 0; i < MIX; i++) base[i] = random_value() * 0.25f;
    for (int i = 0; i < EMBD; i++) normw[i] = 0.8f + random_value() * 0.05f;
    for (uint64_t r = 0; r < QOUT; r++) {
        uint8_t *row = (uint8_t *)model + q_off + r * qrow;
        for (int b = 0; b < QIN / 32; b++) {
            _Float16 d = (_Float16)(0.002f + 0.004f * fabsf(random_value()));
            memcpy(row + b * 34, &d, 2);
            for (int k = 0; k < 32; k++) row[b * 34 + 2 + k] = (uint8_t)(int8_t)(int)(random_value() * 127.0f);
        }
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *h = malloc((size_t)N * 4), qx[QIN];
    CHECK(h);
    for (int i = 0; i < N; i++) h[i] = random_value() * 0.9f + random_value() * 1.0e-3f;
    for (int i = 0; i < QIN; i++) qx[i] = random_value() * 0.7f;
    ds4_gpu_tensor *res = upload(h, (uint64_t)N * 4);
    float pre[HC] = { 0.31f, 0.27f, 0.22f, 0.19f };
    ds4_gpu_tensor *pre_prev = upload(pre, sizeof(pre)), *xq = upload(qx, sizeof(qx));
    ds4_gpu_tensor *mix_p = upload(NULL, 32 * 4), *split_p = upload(NULL, 32 * 4);
    ds4_gpu_tensor *mix_f = upload(NULL, 32 * 4), *split_f = upload(NULL, 32 * 4);
    ds4_gpu_tensor *x_p = upload(NULL, EMBD * 4), *n_p = upload(NULL, EMBD * 4);
    ds4_gpu_tensor *q_r = upload(NULL, (uint64_t)QOUT * 4), *q_f = upload(NULL, (uint64_t)QOUT * 4);
    CHECK(res && pre_prev && xq && mix_p && split_p && mix_f && split_f && x_p && n_p && q_r && q_f);
    static const struct { uint32_t first, count; } shapes[] = { {0, QOUT}, {0, 40 * 512}, {40 * 512, 24 * 512} };
    static const char *nsgs[] = { "2", "4", "8" };
    const char *nsg_was = getenv("DS4_METAL_Q8_MV_NSG");
    char *nsg_keep = nsg_was ? strdup(nsg_was) : NULL;
    float *a = malloc((size_t)QOUT * 4), *b = malloc((size_t)QOUT * 4);
    CHECK(a && b);
    uint64_t compared = 0;
    const ds4_gpu_seam_mix seam = {
        .mix = mix_f, .split = split_f, .residual_hc = res, .mix_weight_offset = 0, .scale_offset = scale_off,
        .base_offset = base_off, .n_embd = EMBD, .n_hc = HC, .sinkhorn_iters = iters, .eps = eps, .hc_eps = hc_eps,
    };
    for (unsigned ns = 0; ns < 3; ns++) {
        setenv("DS4_METAL_Q8_MV_NSG", nsgs[ns], 1);
        for (unsigned sh = 0; sh < 3; sh++) {
            const uint64_t w_off = q_off + (uint64_t)shapes[sh].first * qrow;
            const uint32_t qn = shapes[sh].count;
            for (int round = 0; round < seam_rounds(); round++) {
                if (round >= 3) seam_draw(fn, (uint64_t)N * MIX, scale, base, MIX, round);
                for (int i = 0; i < N; i++) h[i] = random_value() * (round == 1 ? 3.0f : round == 2 ? 0.05f : 0.9f);
                CHECK(ds4_gpu_tensor_write(res, 0, h, (uint64_t)N * 4));
                for (int i = 0; i < HC; i++) pre[i] = 0.25f + random_value() * 0.2f;
                CHECK(ds4_gpu_tensor_write(pre_prev, 0, pre, sizeof(pre)));
                for (int i = 0; i < QIN; i++) qx[i] = random_value() * (round == 1 ? 2.0f : 0.5f);
                CHECK(ds4_gpu_tensor_write(xq, 0, qx, sizeof(qx)));
                ds4_gpu_tensor *outs[] = {mix_p, split_p, mix_f, split_f, x_p, n_p, q_r, q_f};
                for (unsigned i = 0; i < sizeof(outs) / sizeof(*outs); i++)
                    CHECK(ds4_gpu_tensor_fill_f32(outs[i], NAN, ds4_gpu_tensor_bytes(outs[i]) / 4));
                CHECK(ds4_gpu_begin_commands());
                CHECK(ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mix_p, x_p, n_p, split_p, res, pre_prev, model, bytes,
                      0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps, 2) == 1);
                ds4_gpu_core_store_bf16_begin();
                CHECK(ds4_gpu_matmul_q8_0_tensor(q_r, model, bytes, w_off, QIN, qn, xq, 1));
                CHECK(ds4_gpu_core_store_bf16_end());
                CHECK(ds4_gpu_matmul_q8_0_rbf16_seam_mix_tensor(q_f, model, bytes, w_off, QIN, qn, xq, &seam) == 1);
                CHECK(ds4_gpu_end_commands());
                struct { const char *name; ds4_gpu_tensor *r, *f; uint32_t n; } cmp[] = {
                    {"q_b", q_r, q_f, qn}, {"mix", mix_p, mix_f, MIX}, {"split", split_p, split_f, MIX}};
                for (unsigned c = 0; c < 3; c++) {
                    CHECK(ds4_gpu_tensor_read(cmp[c].r, 0, a, cmp[c].n * 4) && ds4_gpu_tensor_read(cmp[c].f, 0, b, cmp[c].n * 4));
                    for (uint32_t i = 0; i < cmp[c].n; i++) {
                        if (memcmp(a + i, b + i, 4)) {
                            fprintf(stderr, "seam fold nsg %s, q_b rows %u+%u, round %d, %s index %u: folded %.9g, "
                                            "separate %.9g\n", nsgs[ns], shapes[sh].first, qn, round, cmp[c].name, i,
                                    b[i], a[i]);
                            return 0;
                        }
                    }
                    compared += cmp[c].n;
                }
            }
        }
    }
    if (nsg_keep) { setenv("DS4_METAL_Q8_MV_NSG", nsg_keep, 1); free(nsg_keep); } else unsetenv("DS4_METAL_Q8_MV_NSG");
    double t_all[6][9];
    ds4_gpu_tensor *mix_w = upload(NULL, 32 * 4), *split_w = upload(NULL, 32 * 4);
    ds4_gpu_tensor *x_w = upload(NULL, EMBD * 4), *n_w = upload(NULL, EMBD * 4);
    CHECK(mix_w && split_w && x_w && n_w);
    for (int rep = -3; rep < 9; rep++) {
        for (int path = 0; path < 6; path++) {
            const double begin = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int call = 0; call < 40; call++) {
                if (path == 0) {
                    CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(mix_w, x_w, n_w, split_w, res, pre_prev, model, bytes,
                          0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps) == 1);
                    ds4_gpu_core_store_bf16_begin();
                    CHECK(ds4_gpu_matmul_q8_0_tensor(q_r, model, bytes, q_off, QIN, QOUT, xq, 1));
                    CHECK(ds4_gpu_core_store_bf16_end());
                } else if (path == 1) {
                    CHECK(ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mix_p, x_p, n_p, split_p, res, pre_prev, model,
                          bytes, 0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps, 1) == 1);
                    CHECK(ds4_gpu_matmul_q8_0_rbf16_seam_mix_tensor(q_f, model, bytes, q_off, QIN, QOUT, xq, &seam) == 1);
                } else if (path == 2) {
                    ds4_gpu_core_store_bf16_begin();
                    CHECK(ds4_gpu_matmul_q8_0_tensor(q_r, model, bytes, q_off, QIN, QOUT, xq, 1));
                    CHECK(ds4_gpu_core_store_bf16_end());
                } else if (path == 3) {
                    CHECK(ds4_gpu_matmul_q8_0_rbf16_seam_mix_tensor(q_f, model, bytes, q_off, QIN, QOUT, xq, &seam) == 1);
                } else {
                    CHECK(ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mix_p, x_p, n_p, split_p, res, pre_prev, model,
                          bytes, 0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps, path == 4 ? 0 : 1)
                          == 1 || path == 4);
                    if (path == 4)
                        CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(mix_w, x_w, n_w, split_w, res, pre_prev, model,
                              bytes, 0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps) == 1);
                }
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            if (rep >= 0) t_all[path][rep] = (monotonic_seconds() - begin) * 1e6 / 40;
        }
    }
    double us[6];
    for (int path = 0; path < 6; path++) {
        double *v = t_all[path];
        for (int i = 1; i < 9; i++)
            for (int j = i; j > 0 && v[j] < v[j - 1]; j--) { const double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
        us[path] = v[4];
    }
    ds4_gpu_tensor *all[] = {res, pre_prev, xq, mix_p, split_p, mix_f, split_f, x_p, n_p, q_r, q_f,
                             mix_w, split_w, x_w, n_w};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(a); free(b); free(model);
    fprintf(stderr, "V4.1 seam's mix in q_b's dispatch (q_b 1280 -> 32768, 20480 and 12288+12288; nsg 2, 4, 8; 3 "
                    "streams): exact, %llu values; the seam and q_b %.1f us, half 1 and the fold %.1f us; alone: q_b %.1f, "
                    "the fold %.1f, the seam %.1f, half 1 %.1f us a call; on the critical path the fold saves the seam "
                    "less half 1 less what the mix adds to q_b's dispatch: %.1f us\n", (unsigned long long)compared,
                    us[0], us[1], us[2], us[3], us[4], us[5], (us[4] - us[5]) - (us[3] - us[2]));
    return 1;
}

static int check_decode_matvecs(void) {
    static const struct { const char *name; uint32_t in, out; } shapes[] = {
        {"q_a", 5120, 1280}, {"kv", 5120, 512}, {"q_b", 1280, 32768}, {"output b", 8192, 5120},
        {"output a (a group)", 4096, 1024}, {"shared gate", 5120, 2304}, {"shared down", 2304, 5120},
        {"head", 5120, 129280},
    };
    enum { N = sizeof(shapes) / sizeof(shapes[0]) };
    uint64_t off[N], bytes = 0;
    for (int i = 0; i < N; i++) {
        off[i] = bytes;
        bytes += (uint64_t)shapes[i].out * (shapes[i].in / 32u) * 34u;
        bytes = (bytes + 4095u) / 4096u * 4096u;
    }
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    uint8_t *w = model;
    for (uint64_t i = 0; i < bytes; i += 34) {
        w[i] = 0x00; w[i + 1] = 0x2c;
        for (int k = 2; k < 34 && i + k < bytes; k++) w[i + k] = (uint8_t)(rand() & 0xff);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, 8192 * 4), *y = upload(NULL, 129280 * 4);
    CHECK(x && y && ds4_gpu_tensor_fill_f32(x, 0.01f, 8192));
    for (int warm = 0; warm < 6; warm++) {
        CHECK(ds4_gpu_begin_commands());
        for (int call = 0; call < 20; call++)
            CHECK(ds4_gpu_matmul_q8_0_tensor(y, model, bytes, off[N - 1], 5120, 129280, x, 1));
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
    }
    for (int i = 0; i < N; i++) {
        double t[7];
        for (int rep = -2; rep < 7; rep++) {
            const double begin = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int call = 0; call < 40; call++)
                CHECK(ds4_gpu_matmul_q8_0_tensor(y, model, bytes, off[i], shapes[i].in, shapes[i].out, x, 1));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            if (rep >= 0) t[rep] = (monotonic_seconds() - begin) * 1e6 / 40;
        }
        for (int a = 1; a < 7; a++)
            for (int b = a; b > 0 && t[b] < t[b - 1]; b--) { const double tt = t[b]; t[b] = t[b - 1]; t[b - 1] = tt; }
        const double wb = (double)shapes[i].out * (shapes[i].in / 32u) * 34u;
        fprintf(stderr, "V4.1 Q8_0 matvec %-20s %5u -> %6u: %7.1f us, %5.0f GB/s of weights\n", shapes[i].name,
                shapes[i].in, shapes[i].out, t[3], wb / t[3] / 1e3);
    }
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(y);
    free(model);
    return 1;
}

uint64_t ds4_kvpack_row_bytes(int format, uint32_t width);
bool ds4_kvpack_row(int format, const float *v, uint32_t width, uint8_t *out);
void ds4_kvpack_unpack_row(int format, const uint8_t *in, uint32_t width, float *v);
bool ds4_kvpack_rows(int format, uint32_t width, uint64_t rows, float *f, uint8_t *p, bool unpack);
#define DS4_KVPACK_F16 16
#define DS4_KVPACK_E4M3_64_F16 17
typedef struct { int format; uint32_t width; } ds4_kvpack_seg;
uint64_t ds4_kvpack_segs_row_bytes(const ds4_kvpack_seg *segs, int nsegs);
bool ds4_kvpack_rows_segs(const ds4_kvpack_seg *segs, int nsegs, uint64_t rows, float *f, uint8_t *p, bool unpack);
int payload_write_tensor_rows_packed(FILE *fp, const ds4_gpu_tensor *tensor, uint64_t offset, uint64_t rows,
                                     bool f16, const ds4_kvpack_seg *segs, int nsegs,
                                     uint8_t *buf, size_t cap, char *err, size_t errlen);
int payload_read_tensor_rows_packed(FILE *fp, ds4_gpu_tensor *tensor, uint64_t offset, uint64_t rows,
                                    bool f16, const ds4_kvpack_seg *segs, int nsegs,
                                    uint8_t *buf, size_t cap, uint64_t *remaining, char *err, size_t errlen);

static int check_kvpack_v4(void) {
    enum { ROWS = 4096, W = 512, ROT = 64 };
    const ds4_kvpack_seg segs[2] = {{DS4_KVPACK_E4M3_64_F16, W - ROT}, {DS4_KVPACK_F16, ROT}};
    const uint64_t n = (uint64_t)ROWS * W, pb = ds4_kvpack_segs_row_bytes(segs, 2);
    float *x = malloc(n * 4), *y = malloc(n * 4);
    __fp16 *h = malloc(n * 2), *h2 = malloc(n * 2);
    uint8_t *p = malloc((size_t)ROWS * pb);
    CHECK(x && y && h && h2 && p && pb == 7u * 65u + 128u);
    for (uint32_t r = 0; r < ROWS; r++) {
        const float sc = r % 7 == 0 ? 1.0e-9f : r % 7 == 1 ? 1.0e-5f : r % 7 == 2 ? 300.0f : r % 7 == 3 ? 1.0f :
                         r % 7 == 4 ? 0.02f : r % 7 == 5 ? 7.0f : 0.0f;
        for (uint32_t i = 0; i < W; i++) {
            float v = random_value() * sc * (i % 17 == 0 ? 3.0f : 1.0f);
            if (r % 11 == 0 && i % 5 == 0) v = -0.0f;
            x[(uint64_t)r * W + i] = v;
        }
    }
    ds4_gpu_tensor *t = upload(x, n * 4), *t16 = upload(NULL, n * 2), *back = upload(NULL, n * 2);
    CHECK(t && t16 && back);
    CHECK(ds4_gpu_begin_commands() && ds4_gpu_dsv4_fp8_kv_quantize_tensor(t, ROWS, W, ROT) &&
          ds4_gpu_tensor_copy_f32_to_f16(t16, 0, t, 0, n) && ds4_gpu_end_commands());
    CHECK(ds4_gpu_tensor_read(t16, 0, h, n * 2));
    for (uint64_t i = 0; i < n; i++) x[i] = (float)h[i];
    double t0 = monotonic_seconds();
    for (uint32_t r = 0; r < ROWS; r++) {
        uint8_t *pr = p + (uint64_t)r * pb;
        if (!ds4_kvpack_row(segs[0].format, x + (uint64_t)r * W, W - ROT, pr) ||
            !ds4_kvpack_row(segs[1].format, x + (uint64_t)r * W + W - ROT, ROT, pr + 7u * 65u)) {
            fprintf(stderr, "kvpack V4 KV: row %u of the quantizer's refused\n", r);
            return 0;
        }
    }
    const double pack_s = monotonic_seconds() - t0;
    uint8_t *p2 = malloc((size_t)ROWS * pb);
    CHECK(p2);
    t0 = monotonic_seconds();
    CHECK(ds4_kvpack_rows_segs(segs, 2, ROWS, x, p2, false));
    const double pack_mt_s = monotonic_seconds() - t0;
    CHECK(!memcmp(p, p2, (size_t)ROWS * pb));
    t0 = monotonic_seconds();
    CHECK(ds4_kvpack_rows_segs(segs, 2, ROWS, y, p2, true));
    const double unpack_s = monotonic_seconds() - t0;
    for (uint64_t i = 0; i < n; i++)
        if (memcmp(x + i, y + i, 4)) {
            fprintf(stderr, "kvpack V4 KV: value %llu unpacked %.9g, stored %.9g\n", (unsigned long long)i, y[i], x[i]);
            return 0;
        }
    size_t cap = 1u << 20;
    uint8_t *buf = malloc(cap), *stream = NULL;
    size_t stream_len = 0;
    CHECK(buf);
    FILE *fp = open_memstream((char **)&stream, &stream_len);
    char err[256] = "";
    CHECK(fp && payload_write_tensor_rows_packed(fp, t16, 0, ROWS, true, segs, 2, buf, cap, err, sizeof(err)) == 0);
    fclose(fp);
    CHECK(stream_len == (size_t)ROWS * pb);
    fp = fmemopen(stream, stream_len, "rb");
    uint64_t remaining = stream_len;
    CHECK(fp && payload_read_tensor_rows_packed(fp, back, 0, ROWS, true, segs, 2, buf, cap, &remaining, err,
                                                sizeof(err)) == 0 && remaining == 0);
    fclose(fp);
    CHECK(ds4_gpu_tensor_read(back, 0, h2, n * 2) && !memcmp(h, h2, n * 2));
    free(stream); free(buf);
    uint32_t refused = 0;
    for (uint32_t r = 0; r < 64; r++) {
        for (uint32_t i = 0; i < W; i++) y[i] = random_value() * 1.37f;
        refused += !ds4_kvpack_rows_segs(segs, 2, 1, y, p, false);
    }
    CHECK(refused == 64);
    fprintf(stderr, "kvpack V4 KV (E4M3 x 2^k blocks of 64 as F16, F16 tail): %llu values packed and unpacked bit for "
                    "bit, the F16 tensor through a record and back byte for byte (%u -> %llu bytes a row), 64 raw rows "
                    "refused; pack %.0f M values/s (%.0f on every core), unpack %.0f M values/s PASS\n",
            (unsigned long long)n, W * 4u, (unsigned long long)pb, n / pack_s / 1e6, n / pack_mt_s / 1e6,
            n / unpack_s / 1e6);
    ds4_gpu_tensor_free(t); ds4_gpu_tensor_free(t16); ds4_gpu_tensor_free(back);
    free(x); free(y); free(h); free(h2); free(p); free(p2);
    return 1;
}

static int check_kvpack(void) {
    static const int formats[3] = {DS4_GPU_ACT_FP8_E8M0, DS4_GPU_ACT_FP4_E8M0, DS4_GPU_ACT_FP4_E4M3};
    static const uint32_t widths[3] = {512, 128, 512};
    static const char *names[3] = {"FP8 E4M3 x 2^k (window)", "FP4 E2M1 x 2^k (index keys)", "FP4 E2M1 x E4M3 (latent)"};
    enum { ROWS = 4096 };
    for (int f = 0; f < 3; f++) {
        const uint32_t w = widths[f];
        const uint64_t n = (uint64_t)ROWS * w, pb = ds4_kvpack_row_bytes(formats[f], w);
        float *x = malloc(n * 4), *y = malloc(n * 4);
        uint8_t *p = malloc((size_t)ROWS * pb);
        CHECK(x && y && p && pb);
        for (uint32_t r = 0; r < ROWS; r++) {
            const float sc = r % 7 == 0 ? 1.0e-9f : r % 7 == 1 ? 1.0e-5f : r % 7 == 2 ? 300.0f : r % 7 == 3 ? 1.0f :
                             r % 7 == 4 ? 0.02f : r % 7 == 5 ? 7.0f : 0.0f;
            for (uint32_t i = 0; i < w; i++) {
                float v = random_value() * sc * (i % 17 == 0 ? 3.0f : 1.0f);
                if (r % 11 == 0 && i % 5 == 0) v = -0.0f;
                x[(uint64_t)r * w + i] = v;
            }
        }
        ds4_gpu_tensor *t = upload(x, n * 4);
        CHECK(t && ds4_gpu_core_quantize(t, w, ROWS, formats[f]) && ds4_gpu_synchronize() &&
              ds4_gpu_tensor_read(t, 0, x, n * 4));
        double t0 = monotonic_seconds();
        for (uint32_t r = 0; r < ROWS; r++)
            if (!ds4_kvpack_row(formats[f], x + (uint64_t)r * w, w, p + (uint64_t)r * pb)) {
                fprintf(stderr, "kvpack %s: row %u of the quantizer's refused\n", names[f], r);
                return 0;
            }
        const double pack_s = monotonic_seconds() - t0;
        t0 = monotonic_seconds();
        for (uint32_t r = 0; r < ROWS; r++) ds4_kvpack_unpack_row(formats[f], p + (uint64_t)r * pb, w, y + (uint64_t)r * w);
        const double unpack_s = monotonic_seconds() - t0;
        uint8_t *p2 = malloc((size_t)ROWS * pb);
        CHECK(p2);
        t0 = monotonic_seconds();
        CHECK(ds4_kvpack_rows(formats[f], w, ROWS, x, p2, false));
        const double pack_mt_s = monotonic_seconds() - t0;
        CHECK(!memcmp(p, p2, (size_t)ROWS * pb));
        free(p2);
        for (uint64_t i = 0; i < n; i++)
            if (memcmp(x + i, y + i, 4)) {
                fprintf(stderr, "kvpack %s: value %llu unpacked %.9g, stored %.9g\n", names[f],
                        (unsigned long long)i, y[i], x[i]);
                return 0;
            }
        uint32_t refused = 0;
        for (uint32_t r = 0; r < 64; r++) {
            for (uint32_t i = 0; i < w; i++) y[i] = random_value() * 1.37f;
            refused += !ds4_kvpack_row(formats[f], y, w, p);
        }
        CHECK(refused == 64);
        fprintf(stderr, "kvpack %s: %llu values packed and unpacked bit for bit (%u -> %llu bytes a row), 64 raw "
                        "rows refused; pack %.0f M values/s (%.0f on every core), unpack %.0f M values/s PASS\n", names[f],
                (unsigned long long)n, w * 4u, (unsigned long long)pb, n / pack_s / 1e6, n / pack_mt_s / 1e6,
                n / unpack_s / 1e6);
        ds4_gpu_tensor_free(t);
        free(x); free(y); free(p);
    }
    return 1;
}

static int check_comp_kv_packed(void) {
    enum { D = 512, H = 64, K = 512, C = 2048, ROW = DS4_GPU_FP4_E4M3_ROW512_BYTES, PACK_MAX = 2051,
           DST_MAX = 4093 };
    CHECK(ds4_kvpack_row_bytes(DS4_GPU_ACT_FP4_E4M3, D) == ROW);
    const uint32_t cap = DST_MAX + PACK_MAX + 3u;
    ds4_gpu_tensor *src = upload(NULL, (size_t)PACK_MAX * D * 4), *ref = upload(NULL, (size_t)PACK_MAX * D * 4);
    ds4_gpu_tensor *dst = upload(NULL, (size_t)cap * ROW);
    float *saved = malloc((size_t)PACK_MAX * D * 4), *back = malloc(D * 4);
    uint8_t host[ROW];
    CHECK(src && ref && dst && saved && back);
    float *sv = ds4_gpu_tensor_contents(src), *rv = ds4_gpu_tensor_contents(ref);
    uint8_t *dv = ds4_gpu_tensor_contents(dst);
    static const uint32_t pack_rows[] = {1, 2, 7, 8, 33, 2048, PACK_MAX};
    static const uint32_t dst_rows[] = {0, 5, DST_MAX};
    uint64_t packed_values = 0, host_differs = 0, host_blocks = 0;
    for (uint32_t round = 0; round < 6; round++) {
        for (size_t i = 0; i < (size_t)PACK_MAX * D; i++) {
            const size_t block = i / 16;
            float v = random_value();
            if (round == 1) v *= ldexpf(1.0f, -7 - (int)(block % 12));
            else if (round == 2) v = block % 3 == 0 ? 0.0f : block % 3 == 1 ? -0.0f : v * (i % 2 ? 1e-30f : 1.0f);
            else if (round == 3) v = (nearest(v, 1) + (i % 4 == 1 ? 0.25f : 0.0f)) * (0.125f + (float)(block % 9) * 0.0625f);
            else if (round == 4) v = ldexpf(v, 6 + (int)(block % 8));
            else v = ldexpf(v, (int)(block % 17) - 10) * (i % 7 == 3 ? -1.0f : 1.0f);
            sv[i] = v;
        }
        memcpy(saved, sv, (size_t)PACK_MAX * D * 4);
        for (size_t pi = 0; pi < sizeof(pack_rows) / sizeof(*pack_rows); pi++) {
            for (size_t di = 0; di < sizeof(dst_rows) / sizeof(*dst_rows); di++) {
                const uint32_t rows = pack_rows[pi], at = dst_rows[di];
                memset(dv, 0xa5, (size_t)cap * ROW);
                memcpy(rv, sv, (size_t)rows * D * 4);
                CHECK(ds4_gpu_core_quantize(ref, D, rows, DS4_GPU_ACT_FP4_E4M3));
                CHECK(ds4_gpu_core_quantize_pack(src, D, rows, DS4_GPU_ACT_FP4_E4M3, dst, at));
                CHECK(ds4_gpu_synchronize());
                CHECK(!memcmp(sv, saved, (size_t)PACK_MAX * D * 4));
                for (uint32_t r = 0; r < rows; r++) {
                    ds4_kvpack_unpack_row(DS4_GPU_ACT_FP4_E4M3, dv + (size_t)(at + r) * ROW, D, back);
                    for (uint32_t c = 0; c < D; c++) {
                        if (memcmp(&back[c], &rv[(size_t)r * D + c], 4)) {
                            fprintf(stderr, "packed latent round=%u rows=%u at=%u row=%u col=%u: %a (input %a) against %a\n",
                                    round, rows, at, r, c, back[c], sv[(size_t)r * D + c], rv[(size_t)r * D + c]);
                            CHECK(0);
                        }
                    }
                    CHECK(ds4_kvpack_row(DS4_GPU_ACT_FP4_E4M3, rv + (size_t)r * D, D, host));
                    for (uint32_t b = 0; b < D / 16; b++, host_blocks++)
                        host_differs += memcmp(host + b * 9, dv + (size_t)(at + r) * ROW + b * 9, 9) != 0;
                }
                for (size_t i = 0; i < (size_t)cap * ROW; i++)
                    if (i < (size_t)at * ROW || i >= (size_t)(at + rows) * ROW) CHECK(dv[i] == 0xa5);
                packed_values += (uint64_t)rows * D;
            }
        }
    }
    CHECK(!ds4_gpu_core_quantize_pack(src, 256, 1, DS4_GPU_ACT_FP4_E4M3, dst, 0));
    CHECK(!ds4_gpu_core_quantize_pack(src, D, 1, DS4_GPU_ACT_FP4_E4M3, dst, cap));
    fprintf(stderr, "V4.1 packed latent: %llu values the quantizer's bit for bit; the record packer chose other "
            "bytes for the same values in %llu of %llu blocks: PASS\n", (unsigned long long)packed_values,
            (unsigned long long)host_differs, (unsigned long long)host_blocks);
    ds4_gpu_tensor_free(src); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(dst); free(saved); free(back);

    float *sinks = NULL;
    CHECK(posix_memalign((void **)&sinks, getpagesize(), getpagesize()) == 0);
    for (int h = 0; h < H; h++) sinks[h] = random_value();
    CHECK(ds4_gpu_set_model_map(sinks, getpagesize()));
    ds4_gpu_tensor *ct = upload(NULL, (size_t)C * D * 4), *cp = upload(NULL, (size_t)C * ROW);
    CHECK(ct && cp);
    float *cv = ds4_gpu_tensor_contents(ct);
    for (uint32_t i = 0; i < C * D; i++) cv[i] = bf16(random_value() / 4);
    CHECK(ds4_gpu_core_quantize_pack(ct, D, C, DS4_GPU_ACT_FP4_E4M3, cp, 0) &&
          ds4_gpu_core_quantize(ct, D, C, DS4_GPU_ACT_FP4_E4M3) && ds4_gpu_synchronize());
    uint64_t compared = 0;
    {
        ds4_gpu_tensor *ids = upload(NULL, 512 * 4), *a = upload(NULL, (size_t)512 * D * 4), *b = upload(NULL, (size_t)512 * D * 4);
        CHECK(ids && a && b);
        int32_t *iv = ds4_gpu_tensor_contents(ids);
        static const uint32_t counts[] = {1, 37, 512};
        for (size_t ci = 0; ci < 3; ci++) {
            for (uint32_t k = 0; k < counts[ci]; k++) iv[k] = (int32_t)((k * 977u + ci * 13u) % C);
            CHECK(ds4_gpu_tensor_fill_f32(a, NAN, 512 * D) && ds4_gpu_tensor_fill_f32(b, NAN, 512 * D));
            CHECK(ds4_gpu_dsv41_gather_kv(a, ct, DS4_GPU_COMP_KV_F32, ids, C, counts[ci]) &&
                  ds4_gpu_dsv41_gather_kv(b, cp, DS4_GPU_COMP_KV_FP4_E4M3, ids, C, counts[ci]) &&
                  ds4_gpu_synchronize());
            CHECK(!memcmp(ds4_gpu_tensor_contents(a), ds4_gpu_tensor_contents(b), (size_t)512 * D * 4));
            compared += (uint64_t)counts[ci] * D;
        }
        CHECK(!ds4_gpu_dsv41_gather_kv(b, cp, DS4_GPU_COMP_KV_F16, ids, C, 1));
        ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b);
    }
    static const uint32_t sizes[] = {1, 31, 33, 129, 2048};
    for (unsigned si = 0; si < sizeof(sizes) / sizeof(*sizes); si++) {
        const uint32_t n = sizes[si], nr = n + 127, start = 3073, ratio = 1u + si % 2u;
        const size_t nq = (size_t)n * H * D;
        ds4_gpu_tensor *qt = upload(NULL, nq * 4), *rt = upload(NULL, (size_t)nr * D * 4);
        ds4_gpu_tensor *it = upload(NULL, (size_t)n * K * 4);
        ds4_gpu_tensor *a = upload(NULL, nq * 4), *b = upload(NULL, nq * 4);
        CHECK(qt && rt && it && a && b);
        float *qv = ds4_gpu_tensor_contents(qt), *rv2 = ds4_gpu_tensor_contents(rt);
        int32_t *iv = ds4_gpu_tensor_contents(it);
        for (size_t i = 0; i < nq; i++) qv[i] = bf16(random_value() / 4);
        for (uint32_t i = 0; i < nr * D; i++) rv2[i] = bf16(random_value() / 4);
        for (uint32_t t = 0; t < n; t++)
            for (uint32_t j = 0; j < K; j++)
                iv[t * K + j] = j % 29 ? (int32_t)((j * 127u + t * 17u) % C) : -1;
        for (int quality = 0; quality < 2; quality++) {
            ds4_gpu_set_quality(quality != 0);
            static const uint32_t cuts[][2] = {{0, H}, {24, 40}};
            for (unsigned cu = 0; cu < 2; cu++) {
                const uint32_t h0 = cuts[cu][0], hn = cuts[cu][1];
                CHECK(ds4_gpu_tensor_fill_f32(a, NAN, (uint32_t)nq) && ds4_gpu_tensor_fill_f32(b, NAN, (uint32_t)nq));
                CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(a, sinks, getpagesize(), h0 * 4, qt, rt,
                          ct, DS4_GPU_COMP_KV_F32, it, n, start, nr, nr, 0, C, K, 128, ratio, hn, D));
                CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(b, sinks, getpagesize(), h0 * 4, qt, rt,
                          cp, DS4_GPU_COMP_KV_FP4_E4M3, it, n, start, nr, nr, 0, C, K, 128, ratio, hn, D));
                CHECK(ds4_gpu_synchronize());
                if (memcmp(ds4_gpu_tensor_contents(a), ds4_gpu_tensor_contents(b), (size_t)n * hn * D * 4)) {
                    fprintf(stderr, "packed latent, indexed attention rows=%u heads=%u quality=%d: parted\n", n, hn, quality);
                    CHECK(0);
                }
                compared += (uint64_t)n * hn * D;
                const uint32_t n_comp = 37u + 120u * cu;
                if (n <= 129) {
                    CHECK(ds4_gpu_tensor_fill_f32(a, NAN, (uint32_t)nq) && ds4_gpu_tensor_fill_f32(b, NAN, (uint32_t)nq));
                    const uint32_t pos0 = n_comp * ratio + 5u;
                    CHECK(ds4_gpu_attention_decode_mixed_batch_heads_tensor(a, sinks, getpagesize(), h0 * 4, qt, rt,
                              ct, DS4_GPU_COMP_KV_F32, NULL, 0, n, pos0, n, nr, 0, n_comp, 128, ratio, hn, D));
                    CHECK(ds4_gpu_attention_decode_mixed_batch_heads_tensor(b, sinks, getpagesize(), h0 * 4, qt, rt,
                              cp, DS4_GPU_COMP_KV_FP4_E4M3, NULL, 0, n, pos0, n, nr, 0, n_comp, 128, ratio, hn, D));
                    CHECK(ds4_gpu_synchronize());
                    if (memcmp(ds4_gpu_tensor_contents(a), ds4_gpu_tensor_contents(b), (size_t)n * hn * D * 4)) {
                        fprintf(stderr, "packed latent, mixed attention rows=%u comp=%u heads=%u quality=%d: parted\n",
                                n, n_comp, hn, quality);
                        CHECK(0);
                    }
                    compared += (uint64_t)n * hn * D;
                }
            }
            ds4_gpu_set_quality(false);
        }
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(it);
        ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b);
    }
    fprintf(stderr, "V4.1 packed latent: %llu outputs bit for bit with the f32 rows' (the gather; the prefill's "
            "indexed and mixed attention, a machine's heads and a rank's, quality mode too): PASS\n",
            (unsigned long long)compared);
    {
        enum { N = 2048, NR = N + 127, KEYS = 1024, REPS = 9, CALLS = 4 };
        const size_t nq = (size_t)N * H * D;
        ds4_gpu_tensor *qt = upload(NULL, nq * 4), *rt = upload(NULL, (size_t)NR * D * 4);
        ds4_gpu_tensor *it = upload(NULL, (size_t)N * K * 4), *a = upload(NULL, nq * 4);
        ds4_gpu_tensor *lat = upload(NULL, (size_t)KEYS * D * 4), *key = upload(NULL, (size_t)KEYS * 128 * 4);
        ds4_gpu_tensor *lat32 = upload(NULL, (size_t)KEYS * D * 4), *key32 = upload(NULL, (size_t)KEYS * 128 * 4);
        ds4_gpu_tensor *latp = upload(NULL, (size_t)KEYS * ROW), *keyp = upload(NULL, (size_t)KEYS * DS4_GPU_FP4_E8M0_ROW128_BYTES);
        ds4_gpu_tensor *c16 = upload(NULL, (size_t)C * D * 2), *a16 = upload(NULL, nq * 4);
        ds4_gpu_tensor *csp = upload(NULL, (size_t)C * ROW), *asp = upload(NULL, nq * 4);
        CHECK(qt && rt && it && a && lat && key && lat32 && key32 && latp && keyp && c16 && a16 && csp && asp);
        {
            const uint8_t *pk = ds4_gpu_tensor_contents(cp);
            uint8_t *sp = ds4_gpu_tensor_contents(csp);
            for (uint32_t r = 0; r < C; r++)
                for (uint32_t b = 0; b < D / 16u; b++) {
                    sp[(size_t)r * ROW + 256u + b] = pk[(size_t)r * ROW + b * 9u];
                    memcpy(sp + (size_t)r * ROW + b * 8u, pk + (size_t)r * ROW + b * 9u + 1u, 8);
                }
        }
        float *qv = ds4_gpu_tensor_contents(qt), *rv2 = ds4_gpu_tensor_contents(rt);
        int32_t *iv = ds4_gpu_tensor_contents(it);
        for (size_t i = 0; i < nq; i++) qv[i] = bf16(random_value() / 4);
        for (uint32_t i = 0; i < NR * D; i++) rv2[i] = bf16(random_value() / 4);
        for (uint32_t t = 0; t < N; t++)
            for (uint32_t j = 0; j < K; j++) iv[t * K + j] = (int32_t)((j * 127u + t * 17u) % C);
        float *lv = ds4_gpu_tensor_contents(lat), *kv = ds4_gpu_tensor_contents(key);
        for (size_t i = 0; i < (size_t)KEYS * D; i++) lv[i] = random_value();
        for (size_t i = 0; i < (size_t)KEYS * 128; i++) kv[i] = random_value();
        CHECK(ds4_gpu_comp_rows_to_f16_tensor(c16, cp, DS4_GPU_COMP_KV_FP4_E4M3, C) &&
              ds4_gpu_attention_indexed_mixed_batch_heads_tensor(a, sinks, getpagesize(), 0, qt, rt, ct,
                  DS4_GPU_COMP_KV_F32, it, N, 3073, NR, NR, 0, C, K, 128, 2, H, D) &&
              ds4_gpu_attention_indexed_mixed_batch_heads_tensor(a16, sinks, getpagesize(), 0, qt, rt, c16,
                  DS4_GPU_COMP_KV_F16, it, N, 3073, NR, NR, 0, C, K, 128, 2, H, D) && ds4_gpu_synchronize());
        CHECK(!memcmp(ds4_gpu_tensor_contents(a), ds4_gpu_tensor_contents(a16), nq * 4));
        CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(asp, sinks, getpagesize(), 0, qt, rt, csp,
                  DS4_GPU_COMP_KV_FP4_E4M3_SPLIT, it, N, 3073, NR, NR, 0, C, K, 128, 2, H, D) && ds4_gpu_synchronize());
        CHECK(!memcmp(ds4_gpu_tensor_contents(a), ds4_gpu_tensor_contents(asp), nq * 4));
        double t_all[6][2][REPS];
        for (int rep = -1; rep < REPS; rep++) {
            for (int k = 0; k < 2; k++) {
                const int form = (rep & 1) ? 1 - k : k;
                for (int what = 0; what < (form ? 6 : 3); what++) {
                    CHECK(ds4_gpu_synchronize() && ds4_gpu_begin_commands());
                    const double begin = monotonic_seconds();
                    for (int c = 0; c < CALLS; c++) {
                        if (what == 0)
                            CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(a, sinks, getpagesize(), 0, qt, rt,
                                  form ? cp : ct, form ? DS4_GPU_COMP_KV_FP4_E4M3 : DS4_GPU_COMP_KV_F32, it, N, 3073,
                                  NR, NR, 0, C, K, 128, 2, H, D));
                        else if (what == 5)
                            CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(asp, sinks, getpagesize(), 0, qt, rt,
                                  csp, DS4_GPU_COMP_KV_FP4_E4M3_SPLIT, it, N, 3073, NR, NR, 0, C, K, 128, 2, H, D));
                        else if (what >= 3) {
                            CHECK(ds4_gpu_comp_rows_to_f16_tensor(c16, cp, DS4_GPU_COMP_KV_FP4_E4M3, C));
                            if (what == 3)
                                CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(a16, sinks, getpagesize(), 0, qt,
                                      rt, c16, DS4_GPU_COMP_KV_F16, it, N, 3073, NR, NR, 0, C, K, 128, 2, H, D));
                        } else if (form) {
                            CHECK(what == 1 ? ds4_gpu_core_quantize_pack(lat, D, KEYS, DS4_GPU_ACT_FP4_E4M3, latp, 0)
                                            : ds4_gpu_core_quantize_pack(key, 128, KEYS, DS4_GPU_ACT_FP4_E8M0, keyp, 0));
                        } else {
                            ds4_gpu_tensor *src = what == 1 ? lat : key, *dst = what == 1 ? lat32 : key32;
                            const uint32_t w = what == 1 ? D : 128;
                            CHECK(ds4_gpu_core_quantize(src, w, KEYS, what == 1 ? DS4_GPU_ACT_FP4_E4M3 : DS4_GPU_ACT_FP4_E8M0) &&
                                  ds4_gpu_tensor_copy(dst, 0, src, 0, (uint64_t)KEYS * w * 4));
                        }
                    }
                    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                    if (rep >= 0) t_all[what][form][rep] = (monotonic_seconds() - begin) * 1e6 / CALLS;
                }
            }
        }
        double us[6][2];
        for (int what = 0; what < 6; what++)
            for (int form = what >= 3 ? 1 : 0; form < 2; form++) {
                double *v = t_all[what][form];
                for (int i = 1; i < REPS; i++)
                    for (int j = i; j > 0 && v[j] < v[j - 1]; j--) { const double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
                us[what][form] = v[REPS / 2];
            }
        fprintf(stderr, "V4.1 prefill a chunk (%u rows, %u heads, %u of %u selected): indexed attention f32 %.1f / "
                "packed %.1f us; %u latent rows stored f32 %.1f / packed %.1f us; %u index keys f32 %.1f / packed %.1f us\n",
                N, H, K, C, us[0][0], us[0][1], KEYS, us[1][0], us[1][1], KEYS, us[2][0], us[2][1]);
        fprintf(stderr, "V4.1 prefill a chunk: the packed rows unpacked once to F16 (%u rows, %.1f us) and the attention "
                "over them %.1f us in all, its outputs the f32 rows' bit for bit\n", C, us[4][1], us[3][1]);
        fprintf(stderr, "V4.1 prefill a chunk: the split rows (codes, then scales) attended %.1f us, its outputs the "
                "f32 rows' bit for bit\n", us[5][1]);
        ds4_gpu_tensor *all[] = {qt, rt, it, a, lat, key, lat32, key32, latp, keyp, c16, a16, csp, asp};
        for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    }
    {
        enum { NMAX = 2048, SMALL = 64, PART = 2048, REPS = 5, CALLS = 2 };
        static const uint32_t caches[] = {16385, 32768, 65537}, chunks[] = {NMAX, SMALL};
        const size_t nq = (size_t)NMAX * H * D;
        ds4_gpu_tensor *qt = upload(NULL, nq * 4), *rt = upload(NULL, (size_t)(NMAX + 127) * D * 4);
        ds4_gpu_tensor *it = upload(NULL, (size_t)NMAX * K * 4);
        ds4_gpu_tensor *a32 = upload(NULL, nq * 4), *apk = upload(NULL, nq * 4), *a16 = upload(NULL, nq * 4);
        CHECK(qt && rt && it && a32 && apk && a16);
        float *qv = ds4_gpu_tensor_contents(qt), *rv2 = ds4_gpu_tensor_contents(rt);
        int32_t *iv = ds4_gpu_tensor_contents(it);
        for (size_t i = 0; i < nq; i++) qv[i] = bf16(random_value() / 4);
        for (uint32_t i = 0; i < (NMAX + 127) * D; i++) rv2[i] = bf16(random_value() / 4);
        for (unsigned ci = 0; ci < sizeof(caches) / sizeof(*caches); ci++) {
            const uint32_t rows = caches[ci];
            const size_t values = (size_t)rows * D;
            ds4_gpu_tensor *c32 = upload(NULL, values * 4), *cpk = upload(NULL, (size_t)rows * ROW);
            ds4_gpu_tensor *c16 = upload(NULL, values * 2);
            CHECK(c32 && cpk && c16);
            float *fv = ds4_gpu_tensor_contents(c32);
            for (size_t i = 0; i < values; i++) fv[i] = bf16(random_value() / 4);
            for (uint32_t first = 0; first < rows; first += PART) {
                const uint32_t part = rows - first < PART ? rows - first : PART;
                ds4_gpu_tensor *view = ds4_gpu_tensor_view(c32, (uint64_t)first * D * 4, (uint64_t)part * D * 4);
                CHECK(view && ds4_gpu_core_quantize_pack(view, D, part, DS4_GPU_ACT_FP4_E4M3, cpk, first) &&
                      ds4_gpu_core_quantize(view, D, part, DS4_GPU_ACT_FP4_E4M3));
                ds4_gpu_tensor_free(view);
            }
            CHECK(ds4_gpu_synchronize());
            memset(ds4_gpu_tensor_contents(c16), 0xa5, values * 2);
            CHECK(ds4_gpu_comp_rows_to_f16_tensor(c16, cpk, DS4_GPU_COMP_KV_FP4_E4M3, rows) && ds4_gpu_synchronize());
            const _Float16 *hv = ds4_gpu_tensor_contents(c16);
            for (size_t i = 0; i < values; i++) {
                const float unpacked = (float)hv[i];
                if (memcmp(&unpacked, &fv[i], 4)) {
                    fprintf(stderr, "packed latent unpacked to F16, %u cache rows, row=%zu col=%zu: %a against %a\n",
                            rows, i / D, i % D, unpacked, fv[i]);
                    CHECK(0);
                }
            }
            for (unsigned ni = 0; ni < sizeof(chunks) / sizeof(*chunks); ni++) {
                const uint32_t n = chunks[ni], nr = n + 127, start = 2u * rows - n;
                const size_t out = (size_t)n * H * D;
                for (uint32_t t = 0; t < n; t++)
                    for (uint32_t j = 0; j < K; j++)
                        iv[t * K + j] = (int32_t)(((uint64_t)j * 2654435761u + (uint64_t)t * 40503u) %
                                                  ((start + t + 1u) / 2u));
                CHECK(ds4_gpu_tensor_fill_f32(a32, NAN, (uint32_t)nq) && ds4_gpu_tensor_fill_f32(apk, NAN, (uint32_t)nq) &&
                      ds4_gpu_tensor_fill_f32(a16, NAN, (uint32_t)nq));
                CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(a32, sinks, getpagesize(), 0, qt, rt, c32,
                          DS4_GPU_COMP_KV_F32, it, n, start, nr, nr, 0, rows, K, 128, 2, H, D) &&
                      ds4_gpu_attention_indexed_mixed_batch_heads_tensor(apk, sinks, getpagesize(), 0, qt, rt, cpk,
                          DS4_GPU_COMP_KV_FP4_E4M3, it, n, start, nr, nr, 0, rows, K, 128, 2, H, D) &&
                      ds4_gpu_attention_indexed_mixed_batch_heads_tensor(a16, sinks, getpagesize(), 0, qt, rt, c16,
                          DS4_GPU_COMP_KV_F16, it, n, start, nr, nr, 0, rows, K, 128, 2, H, D) &&
                      ds4_gpu_synchronize());
                const float *av = ds4_gpu_tensor_contents(a32);
                size_t unwritten = 0;
                for (size_t i = 0; i < out; i++) unwritten += isnan(av[i]) != 0;
                if (unwritten || memcmp(av, ds4_gpu_tensor_contents(apk), out * 4) ||
                    memcmp(av, ds4_gpu_tensor_contents(a16), out * 4)) {
                    fprintf(stderr, "prefill a chunk over %u cache rows, %u rows: %zu outputs unwritten, the packed "
                            "rows' %s, the F16 rows' %s\n", rows, n, unwritten,
                            memcmp(av, ds4_gpu_tensor_contents(apk), out * 4) ? "parted" : "equal",
                            memcmp(av, ds4_gpu_tensor_contents(a16), out * 4) ? "parted" : "equal");
                    CHECK(0);
                }
                double t_all[3][REPS], us[3];
                for (int rep = -1; rep < REPS; rep++) {
                    for (int k = 0; k < 3; k++) {
                        const int what = (rep & 1) ? 2 - k : k;
                        CHECK(ds4_gpu_synchronize() && ds4_gpu_begin_commands());
                        const double begin = monotonic_seconds();
                        for (int c = 0; c < CALLS; c++) {
                            if (what == 0)
                                CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(apk, sinks, getpagesize(), 0, qt,
                                      rt, cpk, DS4_GPU_COMP_KV_FP4_E4M3, it, n, start, nr, nr, 0, rows, K, 128, 2, H, D));
                            else
                                CHECK(ds4_gpu_comp_rows_to_f16_tensor(c16, cpk, DS4_GPU_COMP_KV_FP4_E4M3, rows));
                            if (what == 2)
                                CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(a16, sinks, getpagesize(), 0, qt,
                                      rt, c16, DS4_GPU_COMP_KV_F16, it, n, start, nr, nr, 0, rows, K, 128, 2, H, D));
                        }
                        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                        if (rep >= 0) t_all[what][rep] = (monotonic_seconds() - begin) * 1e6 / CALLS;
                    }
                }
                for (int what = 0; what < 3; what++) {
                    double *v = t_all[what];
                    for (int i = 1; i < REPS; i++)
                        for (int j = i; j > 0 && v[j] < v[j - 1]; j--) { const double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
                    us[what] = v[REPS / 2];
                }
                fprintf(stderr, "V4.1 prefill a chunk over %u cache rows (%u rows, %u heads, %u selected): indexed "
                        "attention packed %.1f us; the packed rows unpacked once to F16 %.1f us (%.1f ns a cache row) "
                        "and the attention over them %.1f us in all (%.1f ns a chunk row under the packed read, the "
                        "unpack apart), its outputs the packed rows' and the f32 rows' bit for bit\n",
                        rows, n, (unsigned)H, (unsigned)K, us[0], us[1], us[1] * 1e3 / rows, us[2],
                        (us[0] - (us[2] - us[1])) * 1e3 / n);
            }
            ds4_gpu_tensor_free(c32); ds4_gpu_tensor_free(cpk); ds4_gpu_tensor_free(c16);
        }
        ds4_gpu_tensor *all[] = {qt, rt, it, a32, apk, a16};
        for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    }
    ds4_gpu_tensor_free(ct); ds4_gpu_tensor_free(cp);
    return 1;
}

static int check_index_keys_packed(void) {
    enum { HEADS = 32, DIM = 128, ROW = DS4_GPU_FP4_E8M0_ROW128_BYTES, PACK_MAX = 2051, DST_MAX = 4093,
           MAX_ROWS = 131077, TOK_MAX = 64 };
    CHECK(ds4_kvpack_row_bytes(DS4_GPU_ACT_FP4_E8M0, DIM) == ROW);
    const uint32_t cap = DST_MAX + PACK_MAX + 3u;
    ds4_gpu_tensor *src = upload(NULL, (size_t)PACK_MAX * DIM * 4), *ref = upload(NULL, (size_t)PACK_MAX * DIM * 4);
    ds4_gpu_tensor *dst = upload(NULL, (size_t)cap * ROW);
    float *saved = malloc((size_t)PACK_MAX * DIM * 4), back[DIM];
    uint8_t host[ROW];
    CHECK(src && ref && dst && saved);
    float *sv = ds4_gpu_tensor_contents(src), *rv = ds4_gpu_tensor_contents(ref);
    uint8_t *dv = ds4_gpu_tensor_contents(dst);
    static const uint32_t pack_rows[] = {1, 2, 7, 8, 33, 2048, PACK_MAX};
    static const uint32_t dst_rows[] = {0, 5, DST_MAX};
    uint64_t packed_values = 0, host_differs = 0, host_blocks = 0;
    for (uint32_t round = 0; round < 6; round++) {
        for (size_t i = 0; i < (size_t)PACK_MAX * DIM; i++) {
            const size_t block = i / 32;
            float v = random_value();
            if (round == 1) v = ldexpf(v, -126 - (int)(block % 24));
            else if (round == 2) v = block % 3 == 0 ? 0.0f : block % 3 == 1 ? -0.0f : v * (i % 2 ? 1e-38f : 1.0f);
            else if (round == 3) v = ldexpf(nearest(v, 1) + (i % 4 == 1 ? 0.25f : 0.0f), (int)(block % 9) - 4);
            else if (round == 4) v = ldexpf(v, 90 + (int)(block % 20));
            else v = ldexpf(v, (int)(block % 61) - 40) * (i % 7 == 3 ? -1.0f : 1.0f);
            sv[i] = v;
        }
        memcpy(saved, sv, (size_t)PACK_MAX * DIM * 4);
        for (size_t pi = 0; pi < sizeof(pack_rows) / sizeof(*pack_rows); pi++) {
            for (size_t di = 0; di < sizeof(dst_rows) / sizeof(*dst_rows); di++) {
                const uint32_t rows = pack_rows[pi], at = dst_rows[di];
                memset(dv, 0xa5, (size_t)cap * ROW);
                memcpy(rv, sv, (size_t)rows * DIM * 4);
                CHECK(ds4_gpu_core_quantize(ref, DIM, rows, DS4_GPU_ACT_FP4_E8M0));
                CHECK(ds4_gpu_core_quantize_pack(src, DIM, rows, DS4_GPU_ACT_FP4_E8M0, dst, at));
                CHECK(ds4_gpu_synchronize());
                CHECK(!memcmp(sv, saved, (size_t)PACK_MAX * DIM * 4));
                for (uint32_t r = 0; r < rows; r++) {
                    ds4_kvpack_unpack_row(DS4_GPU_ACT_FP4_E8M0, dv + (size_t)(at + r) * ROW, DIM, back);
                    for (uint32_t c = 0; c < DIM; c++) {
                        if (memcmp(&back[c], &rv[(size_t)r * DIM + c], 4)) {
                            fprintf(stderr, "packed keys round=%u rows=%u at=%u row=%u col=%u: %a (input %a) against %a\n",
                                    round, rows, at, r, c, back[c], sv[(size_t)r * DIM + c], rv[(size_t)r * DIM + c]);
                            CHECK(0);
                        }
                    }
                    CHECK(ds4_kvpack_row(DS4_GPU_ACT_FP4_E8M0, rv + (size_t)r * DIM, DIM, host));
                    for (uint32_t b = 0; b < DIM / 32; b++, host_blocks++)
                        host_differs += memcmp(host + b * 17, dv + (size_t)(at + r) * ROW + b * 17, 17) != 0;
                }
                for (size_t i = 0; i < (size_t)cap * ROW; i++)
                    if (i < (size_t)at * ROW || i >= (size_t)(at + rows) * ROW) CHECK(dv[i] == 0xa5);
                packed_values += (uint64_t)rows * DIM;
            }
        }
    }
    CHECK(!ds4_gpu_core_quantize_pack(src, 64, 1, DS4_GPU_ACT_FP4_E8M0, dst, 0));
    CHECK(!ds4_gpu_core_quantize_pack(src, DIM, 1, DS4_GPU_ACT_FP8_E8M0, dst, 0));
    CHECK(!ds4_gpu_core_quantize_pack(src, DIM, 1, DS4_GPU_ACT_FP4_E8M0, dst, cap));
    fprintf(stderr, "V4.1 packed index keys: %llu values the quantizer's bit for bit; the record packer chose "
            "other bytes for the same values in %llu of %llu blocks: PASS\n", (unsigned long long)packed_values,
            (unsigned long long)host_differs, (unsigned long long)host_blocks);
    ds4_gpu_tensor_free(src); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(dst); free(saved);

    const uint32_t blocks = (MAX_ROWS + 7u) / 8u;
    ds4_gpu_tensor *raw = upload(NULL, (size_t)MAX_ROWS * DIM * 4), *k32 = upload(NULL, (size_t)MAX_ROWS * DIM * 4);
    ds4_gpu_tensor *k4 = upload(NULL, (size_t)MAX_ROWS * ROW);
    ds4_gpu_tensor *qt = upload(NULL, (size_t)TOK_MAX * HEADS * DIM * 4), *wt = upload(NULL, (size_t)TOK_MAX * HEADS * 4);
    ds4_gpu_tensor *mask = upload(NULL, (size_t)blocks * 4);
    const size_t score_floats = (size_t)MAX_ROWS * TOK_MAX + 1;
    ds4_gpu_tensor *a = upload(NULL, score_floats * 4), *b = upload(NULL, score_floats * 4);
    CHECK(raw && k32 && k4 && qt && wt && mask && a && b);
    float *kv = ds4_gpu_tensor_contents(raw), *qv = ds4_gpu_tensor_contents(qt), *wv = ds4_gpu_tensor_contents(wt);
    float *mv = ds4_gpu_tensor_contents(mask), *av = ds4_gpu_tensor_contents(a), *bv = ds4_gpu_tensor_contents(b);
    for (size_t i = 0; i < (size_t)MAX_ROWS * DIM; i++) kv[i] = ldexpf(random_value(), (int)(i / 32 % 7) - 4);
    CHECK(ds4_gpu_core_quantize_pack(raw, DIM, MAX_ROWS, DS4_GPU_ACT_FP4_E8M0, k4, 0));
    memcpy(ds4_gpu_tensor_contents(k32), kv, (size_t)MAX_ROWS * DIM * 4);
    CHECK(ds4_gpu_core_quantize(k32, DIM, MAX_ROWS, DS4_GPU_ACT_FP4_E8M0));
    for (size_t i = 0; i < (size_t)TOK_MAX * HEADS * DIM; i++) qv[i] = random_value();
    CHECK(ds4_gpu_core_quantize(qt, DIM, TOK_MAX * HEADS, DS4_GPU_ACT_FP4_E8M0));
    for (size_t i = 0; i < (size_t)TOK_MAX * HEADS; i++) wv[i] = bf16(random_value() * 0.125f);
    for (uint32_t i = 0; i < blocks; i++) mv[i] = (random_value() > 2.8f || i % 97 == 0) ? 0.0f : -INFINITY;
    CHECK(ds4_gpu_synchronize());
    static const uint32_t counts[] = {1, 2, 7, 8, 9, 513, 1025, 2049, 6145, 65537, MAX_ROWS};
    uint64_t compared = 0;
#define SAME_SCORES(n, what) do { \
        CHECK(ds4_gpu_synchronize()); \
        CHECK(av[n] == 12345.0f && bv[n] == 12345.0f); \
        for (size_t i_ = 0; i_ < (size_t)(n); i_++) if (memcmp(&av[i_], &bv[i_], 4)) { \
            fprintf(stderr, "packed keys, %s: score %zu %.9g against the f32 keys' %.9g\n", what, i_, bv[i_], av[i_]); \
            CHECK(0); } \
        compared += (n); } while (0)
#define POISON(n) do { for (size_t i_ = 0; i_ < (size_t)(n); i_++) av[i_] = bv[i_] = NAN; \
        av[n] = bv[n] = 12345.0f; } while (0)
    for (size_t ci = 0; ci < sizeof(counts) / sizeof(*counts); ci++) {
        const uint32_t n = counts[ci];
        for (int path = 0; path < 2; path++) {
            if (path == 0) setenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE", "1", 1);
            else setenv("DS4_METAL_INDEXER_ROWS_MIN", "0", 1);
            POISON(n);
            CHECK(ds4_gpu_core_indexer_score_one_tensor(a, qt, wt, k32, n, HEADS, DIM, 1.0f / 64.0f,
                                                        DS4_GPU_INDEX_KEYS_F32));
            CHECK(ds4_gpu_core_indexer_score_one_tensor(b, qt, wt, k4, n, HEADS, DIM, 1.0f / 64.0f,
                                                        DS4_GPU_INDEX_KEYS_FP4_E8M0));
            SAME_SCORES(n, path ? "decode, four rows" : "decode, direct");
            if (path == 1) {
                POISON(n);
                CHECK(ds4_gpu_core_indexer_score_one_masked_tensor(a, qt, wt, k32, n, HEADS, DIM, 1.0f / 64.0f,
                                                                   DS4_GPU_INDEX_KEYS_F32, mask, 8));
                CHECK(ds4_gpu_core_indexer_score_one_masked_tensor(b, qt, wt, k4, n, HEADS, DIM, 1.0f / 64.0f,
                                                                   DS4_GPU_INDEX_KEYS_FP4_E8M0, mask, 8));
                SAME_SCORES(n, "decode, masked");
            }
            unsetenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE");
            unsetenv("DS4_METAL_INDEXER_ROWS_MIN");
        }
        static const uint32_t tokens[] = {1, 3, 7, 8, 32, 33, TOK_MAX};
        for (size_t ti = 0; ti < sizeof(tokens) / sizeof(*tokens); ti++) {
            const uint32_t t = tokens[ti];
            for (int form = 0; form < 4; form++) {
                const bool f32_tiles = form >= 1, quality = form == 2;
                const uint32_t group = form == 3 ? 2u : 1u;
                if ((uint64_t)n * group < t) continue;
                const uint32_t pos0 = n * group - t;
                ds4_gpu_set_quality(quality);
                POISON((size_t)n * t);
                CHECK(ds4_gpu_core_indexer_scores_batch_grouped_tensor(a, qt, wt, k32, n, t, pos0, group, HEADS, DIM,
                                                                       1.0f / 64.0f, DS4_GPU_INDEX_KEYS_F32, f32_tiles));
                CHECK(ds4_gpu_core_indexer_scores_batch_grouped_tensor(b, qt, wt, k4, n, t, pos0, group, HEADS, DIM,
                                                                       1.0f / 64.0f, DS4_GPU_INDEX_KEYS_FP4_E8M0,
                                                                       f32_tiles));
                SAME_SCORES((size_t)n * t, form == 3 ? "a batch at ratio 2" : quality ? "a batch, quality mode" :
                            f32_tiles ? (t < 8 ? "a batch, scalar" : "a batch, f32 tiles") :
                            t < 8 ? "a batch, rows" : t <= 32 ? "a batch, F16 tiles" : "a batch, tensor units");
                ds4_gpu_set_quality(false);
            }
        }
    }
#undef SAME_SCORES
#undef POISON
    CHECK(!ds4_gpu_core_indexer_score_one_tensor(b, qt, wt, k4, 1, HEADS, 64, 1.0f / 64.0f,
                                                 DS4_GPU_INDEX_KEYS_FP4_E8M0));
    CHECK(!ds4_gpu_core_indexer_score_one_tensor(b, qt, wt, k4, MAX_ROWS + 1, HEADS, DIM, 1.0f / 64.0f,
                                                 DS4_GPU_INDEX_KEYS_FP4_E8M0));
    CHECK(!ds4_gpu_core_indexer_score_one_tensor(b, qt, wt, k4, 1, HEADS, DIM, 1.0f / 64.0f, 3));
    fprintf(stderr, "V4.1 packed index keys: %llu scores bit for bit with the f32 keys' (decode direct, four rows "
            "and masked; batches by rows, F16 and f32 tiles, tensor units, scalar, ratio 2): PASS\n", (unsigned long long)compared);
    static const uint32_t timed[] = {2049, 32769, 65537, MAX_ROWS};
    for (size_t ti = 0; ti < sizeof(timed) / sizeof(*timed); ti++) {
        double us[2][2];
        for (int packed = 0; packed < 2; packed++) {
            for (int path = 0; path < 2; path++) {
                if (path == 0) setenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE", "1", 1);
                else setenv("DS4_METAL_INDEXER_ROWS_MIN", "0", 1);
                double best = 1e30;
                for (int rep = 0; rep < 7; rep++) {
                    const double begin = monotonic_seconds();
                    CHECK(ds4_gpu_begin_commands());
                    for (int call = 0; call < 20; call++)
                        CHECK(ds4_gpu_core_indexer_score_one_tensor(b, qt, wt, packed ? k4 : k32, timed[ti], HEADS,
                                  DIM, 1.0f / 64.0f, packed ? DS4_GPU_INDEX_KEYS_FP4_E8M0 : DS4_GPU_INDEX_KEYS_F32));
                    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                    const double t = (monotonic_seconds() - begin) * 1e6 / 20;
                    if (t < best) best = t;
                }
                us[packed][path] = best;
                unsetenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE");
                unsetenv("DS4_METAL_INDEXER_ROWS_MIN");
            }
        }
        fprintf(stderr, "V4.1 decode index scores rows=%u: direct f32 %.1f / packed %.1f us, four rows f32 %.1f / "
                "packed %.1f us a call\n", timed[ti], us[0][0], us[1][0], us[0][1], us[1][1]);
    }
    ds4_gpu_tensor_free(raw); ds4_gpu_tensor_free(k32); ds4_gpu_tensor_free(k4); ds4_gpu_tensor_free(qt);
    ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(mask); ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b);
    return 1;
}

static int check_seam_v4(void) {
    enum { EMBD = 4096, HC = 4, N = EMBD * HC, MIX = 24 };
    const float eps = 1.0e-6f, hc_eps = 1.0e-6f;
    const uint32_t iters = 20;
    const uint64_t fn_b = (uint64_t)N * MIX * 2, scale_off = fn_b, base_off = fn_b + 64, norm_off = fn_b + 256;
    uint64_t bytes = norm_off + EMBD * 4;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    for (uint64_t i = 0; i < (uint64_t)N * MIX; i++) {
        _Float16 h = (_Float16)(random_value() * 0.02f);
        memcpy((uint16_t *)model + i, &h, 2);
    }
    float *scale = (float *)((char *)model + scale_off), *base = (float *)((char *)model + base_off);
    float *normw = (float *)((char *)model + norm_off);
    scale[0] = 0.75f; scale[1] = 0.5f; scale[2] = 0.33f;
    for (int i = 0; i < MIX; i++) base[i] = random_value() * 0.25f;
    for (int i = 0; i < EMBD; i++) normw[i] = 0.8f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *h = malloc((size_t)N * 4), *blk = malloc(EMBD * 4), *add = malloc(EMBD * 4), pc[20];
    CHECK(h && blk && add);
    ds4_gpu_tensor *cur = upload(NULL, (uint64_t)N * 4), *prev = upload(NULL, (uint64_t)N * 4);
    ds4_gpu_tensor *block = upload(NULL, EMBD * 4), *badd = upload(NULL, EMBD * 4);
    ds4_gpu_tensor *post = upload(NULL, 4 * 4), *comb = upload(NULL, 16 * 4);
    ds4_gpu_tensor *t[2][5];
    const uint64_t tb[5] = {(uint64_t)N * 4, 32 * 4, 32 * 4, EMBD * 4, EMBD * 4};
    for (int f = 0; f < 2; f++) for (int k = 0; k < 5; k++) { t[f][k] = upload(NULL, tb[k]); CHECK(t[f][k]); }
    CHECK(cur && prev && block && badd && post && comb);
    uint64_t compared = 0;
    for (int round = 0; round < 20; round++) {
        const bool expand = round & 1;
        for (int i = 0; i < N; i++) h[i] = random_value() * (round % 3 ? 1.0f : 4.0f);
        CHECK(ds4_gpu_tensor_write(expand ? prev : cur, 0, h, (uint64_t)N * 4));
        for (int i = 0; i < EMBD; i++) { blk[i] = random_value(); add[i] = random_value() * 0.5f; }
        for (int i = 0; i < 4; i++) pc[i] = 1.0f + random_value() * 0.5f;
        for (int i = 4; i < 20; i++) pc[i] = 0.25f + random_value() * 0.1f;
        CHECK(ds4_gpu_tensor_write(block, 0, blk, EMBD * 4) && ds4_gpu_tensor_write(badd, 0, add, EMBD * 4) &&
              ds4_gpu_tensor_write(post, 0, pc, 16) && ds4_gpu_tensor_write(comb, 0, pc + 4, 64));
        for (int f = 0; f < 2; f++) for (int k = 0; k < 5; k++) CHECK(ds4_gpu_tensor_fill_f32(t[f][k], NAN, tb[k] / 4));
        CHECK(ds4_gpu_begin_commands());
        ds4_gpu_tensor *s0 = expand ? t[0][0] : cur, *s1 = expand ? t[1][0] : cur;
        if (expand) CHECK(ds4_gpu_hc_expand_add_tensor(s0, block, badd, prev, post, comb, EMBD, HC));
        CHECK(ds4_gpu_hc_rms_norm_mix_f16_tensor(t[0][1], s0, model, bytes, 0, N, MIX, eps));
        CHECK(ds4_gpu_hc_split_weighted_sum_norm_tensor(t[0][3], t[0][4], t[0][2], t[0][1], s0, model, bytes,
              scale_off, base_off, norm_off, EMBD, HC, iters, hc_eps, eps));
        if (expand)
            CHECK(ds4_gpu_hc_expand_add_rms_norm_mix_split_norm_f16_tensor(t[1][1], t[1][3], t[1][4], t[1][2], s1,
                  block, badd, prev, post, comb, model, bytes, 0, scale_off, base_off, norm_off, N, MIX, EMBD, HC,
                  iters, eps, hc_eps, eps) == 1);
        else
            CHECK(ds4_gpu_hc_rms_norm_mix_split_norm_f16_tensor(t[1][1], t[1][3], t[1][4], t[1][2], s1, model, bytes,
                  0, scale_off, base_off, norm_off, N, MIX, EMBD, HC, iters, eps, hc_eps, eps) == 1);
        CHECK(ds4_gpu_end_commands());
        static const char *names[] = {"stream", "mix", "split", "collapse", "norm"};
        for (int k = expand ? 0 : 1; k < 5; k++) {
            const uint32_t n = k == 1 || k == 2 ? MIX : (uint32_t)(tb[k] / 4);
            float *x = malloc(n * 4), *y = malloc(n * 4);
            CHECK(x && y && ds4_gpu_tensor_read(t[0][k], 0, x, n * 4) && ds4_gpu_tensor_read(t[1][k], 0, y, n * 4));
            for (uint32_t i = 0; i < n; i++) {
                if (memcmp(x + i, y + i, 4)) {
                    fprintf(stderr, "V4 %s round %d %s %u: fused %.9g, separate %.9g\n",
                            expand ? "expand + seam" : "seam", round, names[k], i, y[i], x[i]);
                    return 0;
                }
            }
            compared += n;
            free(x); free(y);
        }
    }
    fprintf(stderr, "DeepSeek V4's fused seam and fused expand + seam: %llu values bit for bit with its separate "
                    "dispatches PASS\n", (unsigned long long)compared);
    for (int f = 0; f < 2; f++) for (int k = 0; k < 5; k++) ds4_gpu_tensor_free(t[f][k]);
    ds4_gpu_tensor *all[] = {cur, prev, block, badd, post, comb};
    for (unsigned i = 0; i < 6; i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(blk); free(add); free(model);
    return 1;
}

static int check_expand_seam(void) {
    enum { EMBD = 5120, HC = 4, N = EMBD * HC, MIX = 24 };
    const float eps = 1.0e-6f, hc_eps = 1.0e-6f;
    const uint32_t iters = 20;
    const uint64_t fn_b = (uint64_t)N * MIX * 2, scale_off = fn_b, base_off = fn_b + 64, norm_off = fn_b + 256;
    uint64_t bytes = norm_off + EMBD * 4;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    for (uint64_t i = 0; i < (uint64_t)N * MIX; i++) {
        _Float16 h = (_Float16)(random_value() * 0.02f);
        memcpy((uint16_t *)model + i, &h, 2);
    }
    float *scale = (float *)((char *)model + scale_off), *base = (float *)((char *)model + base_off);
    float *normw = (float *)((char *)model + norm_off);
    scale[0] = 0.75f; scale[1] = 0.5f; scale[2] = 0.33f;
    for (int i = 0; i < MIX; i++) base[i] = random_value() * 0.25f;
    for (int i = 0; i < EMBD; i++) normw[i] = 0.8f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *h = malloc((size_t)N * 4), *blk = malloc(EMBD * 4), *add = malloc(EMBD * 4);
    float sp[32] = {0}, pre[HC];
    CHECK(h && blk && add);
    ds4_gpu_tensor *resp = upload(NULL, (uint64_t)N * 4), *block = upload(NULL, EMBD * 4), *badd = upload(NULL, EMBD * 4);
    ds4_gpu_tensor *split_prev = upload(NULL, 32 * 4), *pre_prev = upload(NULL, HC * 4);
    ds4_gpu_tensor *t[2][5];
    const uint64_t tb[5] = {(uint64_t)N * 4, 32 * 4, 32 * 4, EMBD * 4, EMBD * 4};
    for (int f = 0; f < 2; f++) for (int k = 0; k < 5; k++) { t[f][k] = upload(NULL, tb[k]); CHECK(t[f][k]); }
    CHECK(resp && block && badd && split_prev && pre_prev);
    uint64_t compared = 0, parted_stream = 0;
    const char *count_env = getenv("DS4_TEST_EXPAND_COUNT");
    const int count_rounds = count_env ? atoi(count_env) : 0;
    for (int round = 0; round < (count_rounds > 0 ? count_rounds : 40); round++) {
        const float sc = round % 3 == 0 ? 1.0f : round % 3 == 1 ? 6.0f : 0.05f;
        for (int i = 0; i < N; i++) h[i] = bf16(random_value() * sc);
        for (int i = 0; i < EMBD; i++) { blk[i] = bf16(random_value() * sc); add[i] = random_value() * sc; }
        for (int i = 0; i < 4; i++) sp[i] = 0.2f + random_value() * 0.1f;
        for (int i = 4; i < 8; i++) sp[i] = 1.0f + random_value() * 0.5f;
        for (int i = 8; i < 24; i++) sp[i] = 0.25f + random_value() * 0.1f;
        for (int i = 0; i < HC; i++) pre[i] = 0.25f + random_value() * 0.2f;
        CHECK(ds4_gpu_tensor_write(resp, 0, h, (uint64_t)N * 4) && ds4_gpu_tensor_write(block, 0, blk, EMBD * 4) &&
              ds4_gpu_tensor_write(badd, 0, add, EMBD * 4) && ds4_gpu_tensor_write(split_prev, 0, sp, sizeof(sp)) &&
              ds4_gpu_tensor_write(pre_prev, 0, pre, sizeof(pre)));
        for (int f = 0; f < 2; f++) for (int k = 0; k < 5; k++)
            CHECK(ds4_gpu_tensor_fill_f32(t[f][k], NAN, tb[k] / 4));
        const ds4_gpu_tensor *a = round & 1 ? badd : NULL;
        CHECK(ds4_gpu_begin_commands());
        ds4_gpu_core_store_bf16_begin();
        CHECK(a ? ds4_gpu_hc_expand_add_split_tensor(t[0][0], block, a, resp, split_prev, EMBD, HC)
                : ds4_gpu_hc_expand_split_tensor(t[0][0], block, resp, split_prev, EMBD, HC));
        CHECK(ds4_gpu_core_store_bf16_end());
        CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(t[0][1], t[0][3], t[0][4], t[0][2], t[0][0], pre_prev, model,
              bytes, 0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps) == 1);
        for (int rep = 0; rep < 2; rep++)
            CHECK(ds4_gpu_hc_expand_seam_prev_pre_rbf16_tensor(t[1][1], t[1][3], t[1][4], t[1][2], t[1][0], block, a,
                  resp, split_prev, pre_prev, model, bytes, 0, scale_off, base_off, norm_off, EMBD, HC, iters,
                  eps, hc_eps, eps) == 1);
        CHECK(ds4_gpu_end_commands());
        static const char *names[] = {"stream", "mix", "split", "collapse", "norm"};
        for (int k = 0; k < 5; k++) {
            const uint32_t n = k == 1 || k == 2 ? MIX : (uint32_t)(tb[k] / 4);
            float *x = malloc(n * 4), *y = malloc(n * 4);
            CHECK(x && y && ds4_gpu_tensor_read(t[0][k], 0, x, n * 4) && ds4_gpu_tensor_read(t[1][k], 0, y, n * 4));
            for (uint32_t i = 0; i < n; i++) {
                if (memcmp(x + i, y + i, 4)) {
                    if (count_rounds > 0 && k == 0) { parted_stream++; continue; }
                    if (count_rounds > 0) continue;
                    fprintf(stderr, "expand + seam round %d (%s add) %s %u: one dispatch %.9g, two %.9g\n",
                            round, a ? "with" : "no", names[k], i, y[i], x[i]);
                    return 0;
                }
            }
            compared += n;
            free(x); free(y);
        }
    }
    if (count_rounds > 0) {
        fprintf(stderr, "expand + seam, %d rounds: %llu of %llu stream values parted\n", count_rounds,
                (unsigned long long)parted_stream, (unsigned long long)count_rounds * (uint64_t)N);
        return parted_stream == 0;
    }
    double t_all[2][9];
    for (int rep = -3; rep < 9; rep++) {
        for (int path = 0; path < 2; path++) {
            const double begin = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int call = 0; call < 40; call++) {
                if (path == 0) {
                    ds4_gpu_core_store_bf16_begin();
                    CHECK(ds4_gpu_hc_expand_add_split_tensor(t[0][0], block, badd, resp, split_prev, EMBD, HC));
                    CHECK(ds4_gpu_core_store_bf16_end());
                    CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(t[0][1], t[0][3], t[0][4], t[0][2], t[0][0], pre_prev,
                          model, bytes, 0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps) == 1);
                } else {
                    CHECK(ds4_gpu_hc_expand_seam_prev_pre_rbf16_tensor(t[1][1], t[1][3], t[1][4], t[1][2], t[1][0],
                          block, badd, resp, split_prev, pre_prev, model, bytes, 0, scale_off, base_off, norm_off,
                          EMBD, HC, iters, eps, hc_eps, eps) == 1);
                }
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            if (rep >= 0) t_all[path][rep] = (monotonic_seconds() - begin) * 1e6 / 40;
        }
    }
    for (int path = 0; path < 2; path++)
        for (int i = 1; i < 9; i++)
            for (int j = i; j > 0 && t_all[path][j] < t_all[path][j - 1]; j--) {
                const double tt = t_all[path][j]; t_all[path][j] = t_all[path][j - 1]; t_all[path][j - 1] = tt;
            }
    fprintf(stderr, "V4.1 expand + seam in one dispatch: %llu values bit for bit with the expand and the seam; "
                    "%.1f -> %.1f us PASS\n", (unsigned long long)compared, t_all[0][4], t_all[1][4]);
    for (int f = 0; f < 2; f++) for (int k = 0; k < 5; k++) ds4_gpu_tensor_free(t[f][k]);
    ds4_gpu_tensor_free(resp); ds4_gpu_tensor_free(block); ds4_gpu_tensor_free(badd);
    ds4_gpu_tensor_free(split_prev); ds4_gpu_tensor_free(pre_prev);
    free(h); free(blk); free(add); free(model);
    return 1;
}

static int check_seam_overlap(void) {
    enum { EMBD = 5120, HC = 4, N = EMBD * HC, MIX = 24, QOUT = 1024 };
    const float eps = 1.0e-6f, hc_eps = 1.0e-6f;
    const uint32_t iters = 20;
    const uint64_t fn_b = (uint64_t)N * MIX * 2, scale_off = fn_b, base_off = fn_b + 64, norm_off = fn_b + 256;
    const uint64_t q_off = (norm_off + EMBD * 4 + 4095) / 4096 * 4096;
    uint64_t bytes = q_off + (uint64_t)EMBD * QOUT * 2;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    for (uint64_t i = 0; i < (uint64_t)N * MIX; i++) {
        _Float16 h = (_Float16)(random_value() * 0.02f);
        memcpy((uint16_t *)model + i, &h, 2);
    }
    for (uint64_t i = 0; i < (uint64_t)EMBD * QOUT; i++) {
        _Float16 h = (_Float16)(random_value() * 0.02f);
        memcpy((uint16_t *)((char *)model + q_off) + i, &h, 2);
    }
    float *scale = (float *)((char *)model + scale_off), *base = (float *)((char *)model + base_off);
    float *normw = (float *)((char *)model + norm_off);
    scale[0] = 0.75f; scale[1] = 0.5f; scale[2] = 0.33f;
    for (int i = 0; i < MIX; i++) base[i] = random_value() * 0.25f;
    for (int i = 0; i < EMBD; i++) normw[i] = 0.8f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *h = malloc((size_t)N * 4);
    CHECK(h);
    for (int i = 0; i < N; i++) h[i] = random_value() * 0.9f;
    float pre[HC] = { 0.31f, 0.27f, 0.22f, 0.19f };
    ds4_gpu_tensor *res = upload(h, (uint64_t)N * 4), *pre_prev = upload(pre, sizeof(pre));
    ds4_gpu_tensor *mix = upload(NULL, 32 * 4), *split = upload(NULL, 32 * 4);
    ds4_gpu_tensor *x = upload(NULL, EMBD * 4), *nrm = upload(NULL, EMBD * 4), *q = upload(NULL, QOUT * 4);
    ds4_gpu_tensor *mix2 = upload(NULL, 32 * 4), *split2 = upload(NULL, 32 * 4);
    ds4_gpu_tensor *x2 = upload(NULL, EMBD * 4), *nrm2 = upload(NULL, EMBD * 4);
    CHECK(res && pre_prev && mix && split && x && nrm && q && mix2 && split2 && x2 && nrm2);
    static const char *names[] = {"serial", "barriers", "collapse", "joined", "unjoined", "collapse-s",
                                  "chain-s", "chain-b", "toggle"};
    enum { PATHS = 9, REPS = 9 };
    double t_all[PATHS][REPS];
    for (int rep = -3; rep < REPS; rep++) {
        for (int path = 0; path < PATHS; path++) {
            ds4_gpu_set_verify_concurrent(path != 0 && path != 5 && path != 6 && path != 8);
            const double begin = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int call = 0; call < 40; call++) {
                if (path == 6 || path == 7) {
                    for (int d = 0; d < 4; d++)
                        CHECK(ds4_gpu_hc_weighted_sum_tensor(x, res, pre_prev, EMBD, HC) &&
                              ds4_gpu_core_quantize(x, EMBD, 1, DS4_GPU_ACT_BF16) &&
                              ds4_gpu_rms_norm_weight_tensor(nrm, x, model, bytes, norm_off, EMBD, eps) &&
                              ds4_gpu_core_quantize(nrm, EMBD, 1, DS4_GPU_ACT_BF16));
                } else if (path == 8) {
                    CHECK(ds4_gpu_hc_weighted_sum_tensor(x, res, pre_prev, EMBD, HC));
                    ds4_gpu_set_verify_concurrent(1);
                    CHECK(ds4_gpu_matmul_f16_tensor(q, model, bytes, q_off, EMBD, QOUT, x, 1));
                    ds4_gpu_verify_join(1);
                    CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(mix2, x2, nrm2, split2, res, pre_prev, model,
                          bytes, 0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps) == 1);
                    ds4_gpu_verify_join(0);
                    ds4_gpu_set_verify_concurrent(0);
                } else if (path <= 1) {
                    CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(mix, x, nrm, split, res, pre_prev, model, bytes,
                          0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps) == 1);
                    CHECK(ds4_gpu_matmul_f16_tensor(q, model, bytes, q_off, EMBD, QOUT, nrm, 1));
                } else {
                    CHECK(ds4_gpu_hc_weighted_sum_tensor(x, res, pre_prev, EMBD, HC));
                    CHECK(ds4_gpu_matmul_f16_tensor(q, model, bytes, q_off, EMBD, QOUT, x, 1));
                    if (path >= 3 && path <= 4) {
                        if (path == 3) ds4_gpu_verify_join(1);
                        CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(mix2, x2, nrm2, split2, res, pre_prev, model,
                              bytes, 0, scale_off, base_off, norm_off, EMBD, HC, iters, eps, hc_eps, eps) == 1);
                        ds4_gpu_verify_join(0);
                    }
                }
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            if (rep >= 0) t_all[path][rep] = (monotonic_seconds() - begin) * 1e6 / 40;
        }
    }
    ds4_gpu_set_verify_concurrent(0);
    fprintf(stderr, "V4.1 seam overlap, us a seam and its next projection (medians of %d):", REPS);
    for (int path = 0; path < PATHS; path++) {
        double *v = t_all[path];
        for (int i = 1; i < REPS; i++)
            for (int j = i; j > 0 && v[j] < v[j - 1]; j--) { const double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
        fprintf(stderr, " %s %.1f%s", names[path], v[REPS / 2], path + 1 < PATHS ? "," : "\n");
    }
    ds4_gpu_tensor *all[] = {res, pre_prev, mix, split, x, nrm, q, mix2, split2, x2, nrm2};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(model);
    return 1;
}

static int check_rope_front(void) {
    enum { HEADS = 64, D = 512, WIN = 128 };
    float *hq = malloc((size_t)HEADS * D * 4), *hk = malloc(D * 4);
    float *a = malloc((size_t)WIN * D * 4), *b = malloc((size_t)WIN * D * 4);
    CHECK(hq && hk && a && b);
    ds4_gpu_tensor *q_r = upload(NULL, (uint64_t)HEADS * D * 4), *q_f = upload(NULL, (uint64_t)HEADS * D * 4);
    ds4_gpu_tensor *k_r = upload(NULL, D * 4), *k_f = upload(NULL, D * 4);
    ds4_gpu_tensor *w_r = upload(NULL, (uint64_t)WIN * D * 4), *w_f = upload(NULL, (uint64_t)WIN * D * 4);
    CHECK(q_r && q_f && k_r && k_f && w_r && w_f);
    static const uint32_t positions[] = {0, 3, 1234, 98765, 262143};
    unsigned cases = 0;
    for (unsigned pi = 0; pi < sizeof(positions) / sizeof(*positions); pi++) {
        for (int compressed = 0; compressed < 2; compressed++) {
            const uint32_t pos = positions[pi];
            for (int i = 0; i < HEADS * D; i++) hq[i] = random_value() * 0.5f + random_value() * 1.0e-3f;
            for (int i = 0; i < D; i++) hk[i] = random_value() * (i < 64 ? 0.01f : 2.0f);
            CHECK(ds4_gpu_tensor_write(q_r, 0, hq, (uint64_t)HEADS * D * 4) &&
                  ds4_gpu_tensor_write(q_f, 0, hq, (uint64_t)HEADS * D * 4) &&
                  ds4_gpu_tensor_write(k_r, 0, hk, D * 4) && ds4_gpu_tensor_write(k_f, 0, hk, D * 4) &&
                  ds4_gpu_tensor_fill_f32(w_r, NAN, WIN * D) && ds4_gpu_tensor_fill_f32(w_f, NAN, WIN * D));
            const uint64_t slot = (uint64_t)(pos % WIN) * D * 4;
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_dsv41_rope(q_r, D, HEADS, 1, pos, compressed, false) &&
                  ds4_gpu_dsv41_rope(k_r, D, 1, 1, pos, compressed, false) &&
                  ds4_gpu_core_quantize(k_r, D, 1, DS4_GPU_ACT_FP8_E8M0) &&
                  ds4_gpu_tensor_copy(w_r, slot, k_r, 0, D * 4));
            CHECK(ds4_gpu_dsv41_rope_qkv_fp8_store(q_f, HEADS, k_f, w_f, slot, D, pos, compressed) == 1);
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(q_r, 0, a, (uint64_t)HEADS * D * 4) && ds4_gpu_tensor_read(q_f, 0, b, (uint64_t)HEADS * D * 4));
            CHECK(!memcmp(a, b, (size_t)HEADS * D * 4));
            CHECK(ds4_gpu_tensor_read(k_r, 0, a, D * 4) && ds4_gpu_tensor_read(k_f, 0, b, D * 4));
            CHECK(!memcmp(a, b, D * 4));
            CHECK(ds4_gpu_tensor_read(w_r, 0, a, (uint64_t)WIN * D * 4) && ds4_gpu_tensor_read(w_f, 0, b, (uint64_t)WIN * D * 4));
            for (int i = 0; i < WIN * D; i++) {
                if (memcmp(a + i, b + i, 4)) {
                    uint32_t x, y; memcpy(&x, a + i, 4); memcpy(&y, b + i, 4);
                    fprintf(stderr, "window pos %u compressed %d index %d (slot %u): separate 0x%08x fused 0x%08x\n",
                            pos, compressed, i, (unsigned)(pos % WIN), x, y);
                    return 0;
                }
            }
            CHECK(ds4_gpu_tensor_write(q_r, 0, hq, (uint64_t)HEADS * D * 4) &&
                  ds4_gpu_tensor_write(q_f, 0, hq, (uint64_t)HEADS * D * 4));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_core_quantize(q_r, HEADS * D, 1, DS4_GPU_ACT_BF16) &&
                  ds4_gpu_dsv41_rope(q_r, D, HEADS, 1, pos, compressed, true));
            CHECK(ds4_gpu_dsv41_heads_round_unrope(q_f, D, HEADS, pos, compressed) == 1);
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(q_r, 0, a, (uint64_t)HEADS * D * 4) && ds4_gpu_tensor_read(q_f, 0, b, (uint64_t)HEADS * D * 4));
            for (int i = 0; i < HEADS * D; i++) {
                if (memcmp(a + i, b + i, 4)) {
                    fprintf(stderr, "heads round/unrope pos %u compressed %d index %d: %.9g vs %.9g\n",
                            pos, compressed, i, b[i], a[i]);
                    return 0;
                }
            }
            cases++;
        }
    }
    unsigned stressed = 0;
    for (uint32_t k = 0; k < 2450; k++) {
        const uint32_t pos = 7u + k * 401u;
        const int compressed = (int)(k & 1u);
        for (int i = 0; i < HEADS * D; i++) hq[i] = random_value() * 4.0f;
        CHECK(ds4_gpu_tensor_write(q_r, 0, hq, (uint64_t)HEADS * D * 4) &&
              ds4_gpu_tensor_write(q_f, 0, hq, (uint64_t)HEADS * D * 4) &&
              ds4_gpu_tensor_write(k_r, 0, hq, D * 4) && ds4_gpu_tensor_write(k_f, 0, hq, D * 4));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_core_quantize(q_r, HEADS * D, 1, DS4_GPU_ACT_BF16) &&
              ds4_gpu_dsv41_rope(q_r, D, HEADS, 1, pos, compressed, true));
        CHECK(ds4_gpu_dsv41_heads_round_unrope(q_f, D, HEADS, pos, compressed) == 1);
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(q_r, 0, a, (uint64_t)HEADS * D * 4) && ds4_gpu_tensor_read(q_f, 0, b, (uint64_t)HEADS * D * 4));
        for (int i = 0; i < HEADS * D; i++) {
            if (memcmp(a + i, b + i, 4)) {
                fprintf(stderr, "heads round/unrope (stress) pos %u compressed %d index %d: fused %.9g separate %.9g\n",
                        pos, compressed, i, b[i], a[i]);
                return 0;
            }
        }
        CHECK(ds4_gpu_tensor_write(q_r, 0, hq, (uint64_t)HEADS * D * 4) &&
              ds4_gpu_tensor_write(q_f, 0, hq, (uint64_t)HEADS * D * 4));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_dsv41_rope(q_r, D, HEADS, 1, pos, compressed, false) &&
              ds4_gpu_dsv41_rope(k_r, D, 1, 1, pos, compressed, false) &&
              ds4_gpu_core_quantize(k_r, D, 1, DS4_GPU_ACT_FP8_E8M0) &&
              ds4_gpu_tensor_copy(w_r, (uint64_t)(pos % WIN) * D * 4, k_r, 0, D * 4));
        CHECK(ds4_gpu_dsv41_rope_qkv_fp8_store(q_f, HEADS, k_f, w_f, (uint64_t)(pos % WIN) * D * 4, D, pos, compressed) == 1);
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(q_r, 0, a, (uint64_t)HEADS * D * 4) && ds4_gpu_tensor_read(q_f, 0, b, (uint64_t)HEADS * D * 4));
        if (memcmp(a, b, (size_t)HEADS * D * 4)) {
            for (int i = 0; i < HEADS * D; i++)
                if (memcmp(a + i, b + i, 4)) {
                    fprintf(stderr, "front query rope (stress) pos %u compressed %d index %d: fused %.9g separate %.9g\n",
                            pos, compressed, i, b[i], a[i]);
                    return 0;
                }
        }
        CHECK(ds4_gpu_tensor_read(k_r, 0, a, D * 4) && ds4_gpu_tensor_read(k_f, 0, b, D * 4));
        CHECK(!memcmp(a, b, D * 4));
        stressed++;
    }
    ds4_gpu_tensor *all[] = {q_r, q_f, k_r, k_f, w_r, w_f};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(hq); free(hk); free(a); free(b);
    fprintf(stderr, "V4.1 attention front (ropes, KV FP8, window) and back (BF16, inverse rope): exact, %u cases "
                    "and %u stressed positions\n", cases, stressed);
    return 1;
}

static int check_router_seam_fold(void) {
    enum { EMBD = 5120, NE = 384, FF = 2304, HC = 4, N = EMBD * HC, MIX = 24 };
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const float eps = 1.0e-6f, hc_eps = 1.0e-6f;
    const uint32_t iters = 20;
    const uint64_t router_b = (uint64_t)NE * EMBD * 4, q8_b = (uint64_t)EMBD / 32 * FF * sizeof(q8_block);
    const uint64_t off_router = 0, off_gate = router_b, off_up = router_b + q8_b, off_bias = router_b + 2 * q8_b;
    const uint64_t off_fn = (off_bias + NE * 4 + 4095) / 4096 * 4096, fn_b = (uint64_t)N * MIX * 2;
    const uint64_t off_scale = off_fn + fn_b, off_base = off_scale + 64, off_norm = off_scale + 256;
    uint64_t bytes = off_norm + EMBD * 4;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    float *rw = model;
    for (uint64_t i = 0; i < (uint64_t)NE * EMBD; i++) rw[i] = bf16(random_value() * 0.01f);
    q8_block *w = (q8_block *)((char *)model + off_gate);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    for (uint64_t i = 0; i < 2 * q8_b / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    float *bias = (float *)((char *)model + off_bias);
    for (int e = 0; e < NE; e++) bias[e] = (e % 5) * 0.0625f - 0.125f;
    uint16_t *fn = (uint16_t *)((char *)model + off_fn);
    for (uint64_t i = 0; i < (uint64_t)N * MIX; i++) {
        _Float16 hh = (_Float16)(random_value() * 0.02f);
        memcpy(fn + i, &hh, 2);
    }
    float *scale = (float *)((char *)model + off_scale), *base = (float *)((char *)model + off_base);
    float *normw = (float *)((char *)model + off_norm);
    scale[0] = 0.75f; scale[1] = 0.5f; scale[2] = 0.33f;
    for (int i = 0; i < MIX; i++) base[i] = random_value() * 0.25f;
    for (int i = 0; i < EMBD; i++) normw[i] = 0.8f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    uint16_t *h16 = malloc((size_t)NE * EMBD * 2);
    CHECK(h16 && ds4_gpu_bf16w_pack_f32(h16, rw, (uint64_t)NE * EMBD));
    ds4_gpu_tensor *w16 = upload(h16, (size_t)NE * EMBD * 2);
    float *hx = malloc(EMBD * 4), *hs = malloc((size_t)N * 4);
    CHECK(hx && hs);
    ds4_gpu_tensor *x = upload(NULL, EMBD * 4), *stream = upload(NULL, (uint64_t)N * 4);
    float pre[HC] = { 0.31f, 0.27f, 0.22f, 0.19f };
    ds4_gpu_tensor *pre_prev = upload(pre, sizeof(pre));
    ds4_gpu_tensor *lg[2] = {upload(NULL, 512 * 4), upload(NULL, 512 * 4)};
    ds4_gpu_tensor *pr[2] = {upload(NULL, 512 * 4), upload(NULL, 512 * 4)};
    ds4_gpu_tensor *id[2] = {upload(NULL, 8 * 4), upload(NULL, 8 * 4)};
    ds4_gpu_tensor *wt[2] = {upload(NULL, 8 * 4), upload(NULL, 8 * 4)};
    ds4_gpu_tensor *md[2] = {upload(NULL, FF * 4), upload(NULL, FF * 4)};
    ds4_gpu_tensor *mx[2] = {upload(NULL, 32 * 4), upload(NULL, 32 * 4)};
    ds4_gpu_tensor *sp[2] = {upload(NULL, 32 * 4), upload(NULL, 32 * 4)};
    ds4_gpu_tensor *xo = upload(NULL, EMBD * 4), *no = upload(NULL, EMBD * 4);
    CHECK(w16 && x && stream && pre_prev && xo && no);
    for (int i = 0; i < 2; i++) CHECK(lg[i] && pr[i] && id[i] && wt[i] && md[i] && mx[i] && sp[i]);
    unsigned cases = 0;
    const int rounds = seam_rounds() > 16 ? seam_rounds() : 16;
    for (int round = 0; round < rounds; round++) {
        if (round >= 16) seam_draw(fn, (uint64_t)N * MIX, scale, base, MIX, round);
        const bool with_bias = round & 1, w16_router = (round >> 1) & 1;
        const float amp = (round >> 2) == 0 ? 0.5f : (round >> 2) == 1 ? 3.0f : (round >> 2) == 2 ? 0.02f : 1.0f;
        for (int i = 0; i < EMBD; i++) hx[i] = random_value() * amp;
        for (int i = 0; i < N; i++) hs[i] = random_value() * amp * 0.9f;
        CHECK(ds4_gpu_tensor_write(x, 0, hx, EMBD * 4) && ds4_gpu_tensor_write(stream, 0, hs, (uint64_t)N * 4));
        for (int arm = 0; arm < 2; arm++)
            CHECK(ds4_gpu_tensor_fill_f32(lg[arm], NAN, 512) && ds4_gpu_tensor_fill_f32(pr[arm], NAN, 512) &&
                  ds4_gpu_tensor_fill_f32(wt[arm], NAN, 8) && ds4_gpu_tensor_fill_f32(md[arm], NAN, FF) &&
                  ds4_gpu_tensor_fill_f32(mx[arm], NAN, 32) && ds4_gpu_tensor_fill_f32(sp[arm], NAN, 32));
        const ds4_gpu_seam_mix seam = {
            .mix = mx[1], .split = sp[1], .residual_hc = stream, .mix_weight_offset = off_fn,
            .scale_offset = off_scale, .base_offset = off_base, .n_embd = EMBD, .n_hc = HC,
            .sinkhorn_iters = iters, .eps = eps, .hc_eps = hc_eps,
        };
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mx[0], xo, no, sp[0], stream, pre_prev, model, bytes,
              off_fn, off_scale, off_base, off_norm, EMBD, HC, iters, eps, hc_eps, eps, 2) == 1);
        if (w16_router) {
            CHECK(ds4_gpu_router_bf16w_shared_mid_select_rbf16_tensor(w16, id[0], wt[0], pr[0], lg[0], md[0], model,
                  bytes, off_bias, with_bias, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f) == 1);
            CHECK(ds4_gpu_router_bf16w_shared_mid_select_rbf16_seam_mix_tensor(w16, id[1], wt[1], pr[1], lg[1], md[1],
                  model, bytes, off_bias, with_bias, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f, &seam) == 1);
        } else {
            CHECK(ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(id[0], wt[0], pr[0], lg[0], md[0], model, bytes,
                  off_router, off_bias, with_bias, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f) == 1);
            CHECK(ds4_gpu_router_f32_shared_mid_select_rbf16_seam_mix_tensor(id[1], wt[1], pr[1], lg[1], md[1], model,
                  bytes, off_router, off_bias, with_bias, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f, &seam) == 1);
        }
        CHECK(ds4_gpu_end_commands());
        struct { const char *name; ds4_gpu_tensor **t; uint32_t n; } cmp[] = {
            {"logits", lg, NE}, {"probs", pr, NE}, {"ids", id, 6}, {"weights", wt, 6}, {"mid", md, FF},
            {"mix", mx, MIX}, {"split", sp, MIX}};
        for (unsigned c = 0; c < 7; c++) {
            float a[FF], b[FF];
            CHECK(ds4_gpu_tensor_read(cmp[c].t[0], 0, a, cmp[c].n * 4) && ds4_gpu_tensor_read(cmp[c].t[1], 0, b, cmp[c].n * 4));
            for (uint32_t i = 0; i < cmp[c].n; i++) {
                if (memcmp(a + i, b + i, 4)) {
                    fprintf(stderr, "router seam fold round %d (%s router%s) %s index %u: folded %.9g, plain %.9g\n",
                            round, w16_router ? "bf16w" : "f32", with_bias ? ", bias" : "", cmp[c].name, i, b[i], a[i]);
                    return 0;
                }
            }
        }
        cases++;
    }
    double t_all[6][9];
    const ds4_gpu_seam_mix seam_t = {
        .mix = mx[1], .split = sp[1], .residual_hc = stream, .mix_weight_offset = off_fn,
        .scale_offset = off_scale, .base_offset = off_base, .n_embd = EMBD, .n_hc = HC,
        .sinkhorn_iters = iters, .eps = eps, .hc_eps = hc_eps,
    };
    for (int rep = -3; rep < 9; rep++) {
        for (int path = 0; path < 6; path++) {
            const double begin = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int call = 0; call < 40; call++) {
                if (path == 0 || path == 4)
                    CHECK(ds4_gpu_hc_seam_prev_pre_rbf16_tensor(mx[0], xo, no, sp[0], stream, pre_prev, model, bytes,
                          off_fn, off_scale, off_base, off_norm, EMBD, HC, iters, eps, hc_eps, eps) == 1);
                if (path == 1 || path == 5)
                    CHECK(ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mx[0], xo, no, sp[0], stream, pre_prev, model,
                          bytes, off_fn, off_scale, off_base, off_norm, EMBD, HC, iters, eps, hc_eps, eps, 1) == 1);
                if (path == 0 || path == 2)
                    CHECK(ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(id[0], wt[0], pr[0], lg[0], md[0], model,
                          bytes, off_router, off_bias, true, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f) == 1);
                if (path == 1 || path == 3)
                    CHECK(ds4_gpu_router_f32_shared_mid_select_rbf16_seam_mix_tensor(id[1], wt[1], pr[1], lg[1], md[1],
                          model, bytes, off_router, off_bias, true, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f,
                          &seam_t) == 1);
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            if (rep >= 0) t_all[path][rep] = (monotonic_seconds() - begin) * 1e6 / 40;
        }
    }
    double us[6];
    for (int path = 0; path < 6; path++) {
        double *v = t_all[path];
        for (int i = 1; i < 9; i++)
            for (int j = i; j > 0 && v[j] < v[j - 1]; j--) { const double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
        us[path] = v[4];
    }
    ds4_gpu_tensor *all[] = {w16, x, stream, pre_prev, xo, no, lg[0], lg[1], pr[0], pr[1], id[0], id[1], wt[0], wt[1],
                             md[0], md[1], mx[0], mx[1], sp[0], sp[1]};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h16); free(hx); free(hs); free(model);
    fprintf(stderr, "V4.1 FFN seam's mix in the router and shared mid's dispatch (both router forms, bias and none, 4 "
                    "streams): exact, %u cases; the seam and the router %.1f us, half 1 and the folded router %.1f us; "
                    "alone: the router %.1f, folded %.1f, the seam %.1f, half 1 %.1f us a call; on the critical path the "
                    "fold saves %.1f us\n", cases, us[0], us[1], us[2], us[3], us[4], us[5],
            (us[4] - us[5]) - (us[3] - us[2]));
    return 1;
}

static int check_router_shared_fused(void) {
    enum { EMBD = 5120, NE = 384, FF = 2304 };
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint64_t router_b = (uint64_t)NE * EMBD * 4, q8_b = (uint64_t)EMBD / 32 * FF * sizeof(q8_block);
    const uint64_t off_router = 0, off_gate = router_b, off_up = router_b + q8_b, off_bias = router_b + 2 * q8_b;
    uint64_t bytes = off_bias + NE * 4;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    float *rw = model;
    for (uint64_t i = 0; i < (uint64_t)NE * EMBD; i++) rw[i] = random_value() * 0.01f;
    q8_block *w = (q8_block *)((char *)model + off_gate);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    for (uint64_t i = 0; i < 2 * q8_b / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    float *bias = (float *)((char *)model + off_bias);
    for (int e = 0; e < NE; e++) bias[e] = (e % 5) * 0.0625f - 0.125f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    float *hx = malloc(EMBD * 4);
    CHECK(hx);
    ds4_gpu_tensor *x = upload(NULL, EMBD * 4);
    ds4_gpu_tensor *lg[2] = {upload(NULL, 512 * 4), upload(NULL, 512 * 4)};
    ds4_gpu_tensor *pr[2] = {upload(NULL, 512 * 4), upload(NULL, 512 * 4)};
    ds4_gpu_tensor *id[2] = {upload(NULL, 8 * 4), upload(NULL, 8 * 4)};
    ds4_gpu_tensor *wt[2] = {upload(NULL, 8 * 4), upload(NULL, 8 * 4)};
    ds4_gpu_tensor *md[2] = {upload(NULL, FF * 4), upload(NULL, FF * 4)};
    CHECK(x && lg[0] && lg[1] && pr[0] && pr[1] && id[0] && id[1] && wt[0] && wt[1] && md[0] && md[1]);
    unsigned cases = 0;
    for (int round = 0; round < 6; round++) {
        const bool with_bias = round & 1;
        for (int i = 0; i < EMBD; i++) hx[i] = random_value() * (round < 2 ? 0.5f : round < 4 ? 3.0f : 0.02f);
        CHECK(ds4_gpu_tensor_write(x, 0, hx, EMBD * 4));
        for (int arm = 0; arm < 2; arm++) {
            CHECK(ds4_gpu_tensor_fill_f32(lg[arm], NAN, 512) && ds4_gpu_tensor_fill_f32(pr[arm], NAN, 512) &&
                  ds4_gpu_tensor_fill_f32(wt[arm], NAN, 8) && ds4_gpu_tensor_fill_f32(md[arm], NAN, FF));
        }
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_matmul_f32_tensor(lg[0], model, bytes, off_router, EMBD, NE, x, 1) &&
              ds4_gpu_router_select_tensor(id[0], wt[0], pr[0], model, bytes, off_bias, 0, 0, 0, NE, 6, 1.5f,
                                           0, 0, with_bias, false, lg[0]) &&
              ds4_gpu_shared_mid_swiglu_q8_0_rbf16_tensor(md[0], model, bytes, off_gate, off_up, EMBD, FF, x, 10.0f));
        CHECK(ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(id[1], wt[1], pr[1], lg[1], md[1], model, bytes,
              off_router, off_bias, with_bias, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f) == 1);
        CHECK(ds4_gpu_end_commands());
        struct { const char *name; ds4_gpu_tensor **t; uint32_t n; } cmp[] = {
            {"logits", lg, NE}, {"probs", pr, NE}, {"ids", id, 6}, {"weights", wt, 6}, {"mid", md, FF}};
        for (unsigned c = 0; c < 5; c++) {
            float a[FF], b[FF];
            CHECK(ds4_gpu_tensor_read(cmp[c].t[0], 0, a, cmp[c].n * 4) && ds4_gpu_tensor_read(cmp[c].t[1], 0, b, cmp[c].n * 4));
            for (uint32_t i = 0; i < cmp[c].n; i++) {
                if (memcmp(a + i, b + i, 4)) {
                    fprintf(stderr, "router+shared round %d %s index %u: fused %.9g, separate %.9g\n",
                            round, cmp[c].name, i, b[i], a[i]);
                    return 0;
                }
            }
        }
        cases++;
    }
    {
        enum { V4E = 4096, V4N = 256, V4F = 2048 };
        const uint64_t rb = (uint64_t)V4N * V4E * 2, qb = (uint64_t)V4E / 32 * V4F * sizeof(q8_block);
        uint64_t vb = rb + 2 * qb;
        vb = (vb + getpagesize() - 1) / getpagesize() * getpagesize();
        void *vm = NULL;
        CHECK(posix_memalign(&vm, getpagesize(), vb) == 0);
        for (uint64_t i = 0; i < (uint64_t)V4N * V4E; i++) {
            _Float16 hh = (_Float16)(random_value() * 0.02f);
            memcpy((uint16_t *)vm + i, &hh, 2);
        }
        q8_block *vw = (q8_block *)((char *)vm + rb);
        for (uint64_t i = 0; i < 2 * qb / sizeof(q8_block); i++) {
            vw[i].d = scales[i % 4];
            for (int j = 0; j < 32; j++) vw[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
        }
        CHECK(ds4_gpu_set_model_map(vm, vb));
        ds4_gpu_tensor *vx = upload(hx, V4E * 4);
        ds4_gpu_tensor *t[10];
        for (int i = 0; i < 10; i++) { t[i] = upload(NULL, (i < 2 ? V4N : V4F) * 4); CHECK(t[i]); }
        CHECK(vx && ds4_gpu_begin_commands());
        CHECK(ds4_gpu_matmul_f16_tensor(t[0], vm, vb, 0, V4E, V4N, vx, 1) &&
              ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(t[2], t[3], t[4], vm, vb, rb, rb + qb, V4E, V4F, vx, 10.0f));
        CHECK(ds4_gpu_router_shared_gate_up_q8_0_tensor(t[1], t[5], t[6], t[7], vm, vb, 0, rb, rb + qb,
              V4E, V4N, V4F, vx, 10.0f, false) == 1);
        CHECK(ds4_gpu_end_commands());
        const int pairs[4][3] = {{0, 1, V4N}, {2, 5, V4F}, {3, 6, V4F}, {4, 7, V4F}};
        for (int c = 0; c < 4; c++) {
            float a2[V4F], b2[V4F];
            CHECK(ds4_gpu_tensor_read(t[pairs[c][0]], 0, a2, pairs[c][2] * 4) &&
                  ds4_gpu_tensor_read(t[pairs[c][1]], 0, b2, pairs[c][2] * 4));
            CHECK(!memcmp(a2, b2, (size_t)pairs[c][2] * 4));
        }
        for (int i = 0; i < 10; i++) ds4_gpu_tensor_free(t[i]);
        ds4_gpu_tensor_free(vx);
        free(vm);
        fprintf(stderr, "V4's router + shared gate/up in one dispatch (its shared cohorts factored): exact\n");
    }
    ds4_gpu_tensor *all[] = {x, lg[0], lg[1], pr[0], pr[1], id[0], id[1], wt[0], wt[1], md[0], md[1]};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(hx); free(model);
    fprintf(stderr, "V4.1 router + shared mid in one dispatch (%u cases): exact\n", cases);
    return 1;
}

static int check_index_decode(void) {
    enum { MAX_ROWS = 131077, HEADS = 32, DIM = 128 };
    setenv("DS4_METAL_INDEXER_ROWS_MIN", "0", 1);
    static const uint32_t counts[] = {1, 2, 3, 4, 5, 7, 8, 9, 1023, 1024, 1025, 4097, 65537, MAX_ROWS};
    const uint32_t blocks = (MAX_ROWS + 7u) / 8u;
    ds4_gpu_tensor *cache32 = upload(NULL, (size_t)MAX_ROWS * DIM * 4), *qt = upload(NULL, HEADS * DIM * 4);
    ds4_gpu_tensor *cache16 = upload(NULL, (size_t)MAX_ROWS * DIM * 2);
    _Float16 *k16 = malloc((size_t)MAX_ROWS * DIM * 2);
    ds4_gpu_tensor *wt = upload(NULL, HEADS * 4), *mask = upload(NULL, (size_t)blocks * 4);
    ds4_gpu_tensor *ref = upload(NULL, ((size_t)MAX_ROWS + 1) * 4), *got = upload(NULL, ((size_t)MAX_ROWS + 1) * 4);
    float *k = malloc((size_t)MAX_ROWS * DIM * 4), *m = malloc((size_t)blocks * 4);
    CHECK(cache32 && cache16 && k16 && qt && wt && mask && ref && got && k && m);
    float *r = ds4_gpu_tensor_contents(ref), *g = ds4_gpu_tensor_contents(got);
    uint64_t compared = 0, masked_rows = 0;
    for (uint32_t round = 0; round < 80; round++) {
        const int coarse = round & 1;
        const bool f16 = (round & 2) != 0;
        const float scale = round % 3 == 2 ? 0.0883883f : 1.0f / 64.0f;
        if (round % 10 == 0) {
            for (size_t i = 0; i < (size_t)MAX_ROWS * DIM; i++) {
                k[i] = coarse ? nearest(random_value(), 1) * ldexpf(1, (int)(i / 32 % 5) - 3) : random_value() * 0.25f;
                k16[i] = (_Float16)k[i];
            }
            CHECK(ds4_gpu_tensor_write(cache32, 0, k, (size_t)MAX_ROWS * DIM * 4));
            CHECK(ds4_gpu_tensor_write(cache16, 0, k16, (size_t)MAX_ROWS * DIM * 2));
        }
        ds4_gpu_tensor *cache = f16 ? cache16 : cache32;
        float q[HEADS * DIM], w[HEADS];
        for (int i = 0; i < HEADS * DIM; i++) q[i] = coarse ? nearest(random_value(), 1) * 0.5f : random_value();
        for (int i = 0; i < HEADS; i++) w[i] = random_value() * 0.125f;
        for (uint32_t b = 0; b < blocks; b++) m[b] = (random_value() > 2.8f || b % 97 == 0) ? 0.0f : -INFINITY;
        CHECK(ds4_gpu_tensor_write(qt, 0, q, sizeof(q)) && ds4_gpu_tensor_write(wt, 0, w, sizeof(w)) &&
              ds4_gpu_tensor_write(mask, 0, m, (size_t)blocks * 4));
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(*counts); ci++) {
            const uint32_t n = counts[ci];
            if (n < 4097 && round >= 4) continue;
            for (int masked = 0; masked < 2; masked++) {
                for (uint32_t i = 0; i < n; i++) r[i] = g[i] = NAN;
                r[n] = g[n] = 12345.0f;
                setenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE", "1", 1);
                CHECK(ds4_gpu_core_indexer_score_one_tensor(ref, qt, wt, cache, n, HEADS, DIM, scale, f16));
                if (masked) CHECK(ds4_gpu_dsv41_candidate_filter(ref, mask, n, 1, n - 1u, 1));
                unsetenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE");
                CHECK(masked ? ds4_gpu_core_indexer_score_one_masked_tensor(got, qt, wt, cache, n, HEADS, DIM,
                                   scale, f16, mask, 8) :
                               ds4_gpu_core_indexer_score_one_tensor(got, qt, wt, cache, n, HEADS, DIM, scale, f16));
                CHECK(ds4_gpu_synchronize());
                CHECK(r[n] == 12345.0f && g[n] == 12345.0f);
                for (uint32_t i = 0; i < n; i++) {
                    if (memcmp(&r[i], &g[i], 4)) {
                        fprintf(stderr, "index decode masked=%d f16=%d rows=%u row=%u: %.9g vs %.9g\n", masked, f16, n, i, r[i], g[i]);
                        CHECK(0);
                    }
                    CHECK(masked ? (m[i / 8] == 0.0f) == isfinite(g[i]) : isfinite(g[i]));
                    masked_rows += masked && !isfinite(g[i]);
                }
                compared += n;
            }
        }
    }
    fprintf(stderr, "V4.1 decode index scores: %llu scores bit for bit (%llu dropped by the mask) PASS\n",
            (unsigned long long)compared, (unsigned long long)masked_rows);
    static const uint32_t timed[] = {65537, MAX_ROWS};
    for (size_t ti = 0; ti < 2; ti++) {
        double us[3];
        for (int path = 0; path < 3; path++) {
            if (path == 0) setenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE", "1", 1);
            double best = 1e30;
            for (int rep = 0; rep < 5; rep++) {
                const double begin = monotonic_seconds();
                CHECK(ds4_gpu_begin_commands());
                for (int call = 0; call < 20; call++) {
                    CHECK(path == 2 ? ds4_gpu_core_indexer_score_one_masked_tensor(got, qt, wt, cache32, timed[ti],
                                          HEADS, DIM, 1.0f / 64.0f, false, mask, 8) :
                                      ds4_gpu_core_indexer_score_one_tensor(got, qt, wt, cache32, timed[ti],
                                          HEADS, DIM, 1.0f / 64.0f, false));
                }
                CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                const double t = (monotonic_seconds() - begin) * 1e6 / 20;
                if (t < best) best = t;
            }
            us[path] = best;
            unsetenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE");
        }
        fprintf(stderr, "V4.1 decode index scores rows=%u: direct %.1f us, rows %.1f us, masked %.1f us a call\n",
                timed[ti], us[0], us[1], us[2]);
    }
    static const uint32_t small_rows[] = {513, 1025, 2049, 3073, 4097, 5121, 6145, 8193, 16385, 32769};
    for (int f16 = 0; f16 < 2; f16++) {
        for (size_t ti = 0; ti < sizeof(small_rows) / sizeof(*small_rows); ti++) {
            double us[3];
            for (int path = 0; path < 3; path++) {
                if (path == 0) setenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE", "1", 1);
                double best = 1e30;
                for (int rep = 0; rep < 7; rep++) {
                    const double begin = monotonic_seconds();
                    if (path == 2) unsetenv("DS4_METAL_INDEXER_ROWS_MIN");
                    CHECK(ds4_gpu_begin_commands());
                    for (int call = 0; call < 40; call++)
                        CHECK(ds4_gpu_core_indexer_score_one_tensor(got, qt, wt, f16 ? cache16 : cache32,
                                  small_rows[ti], HEADS, DIM, 1.0f / 64.0f, f16 != 0));
                    if (path == 2) setenv("DS4_METAL_INDEXER_ROWS_MIN", "0", 1);
                    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                    const double t = (monotonic_seconds() - begin) * 1e6 / 40;
                    if (t < best) best = t;
                }
                us[path] = best;
                unsetenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE");
            }
            fprintf(stderr, "index scores %s cache, rows=%u: direct %.1f us, rows4 %.1f us, default %.1f us a call\n",
                    f16 ? "F16 (GLM-5.3)" : "F32 (V4.1)", small_rows[ti], us[0], us[1], us[2]);
        }
    }
    unsetenv("DS4_METAL_INDEXER_ROWS_MIN");
    ds4_gpu_tensor_free(cache32); ds4_gpu_tensor_free(cache16); ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(mask); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(got); free(k); free(k16); free(m);
    return 1;
}

static float subnormal_value(uint32_t hash, bool negative) {
    const uint32_t bits = (negative ? 0x80000000u : 0u) | (1u + hash % 0x7fffffu);
    float value;
    memcpy(&value, &bits, 4);
    return value;
}

static int check_topk_select(void) {
    setenv("DS4_METAL_TOPK_SELECT_MIN", "0", 1);
    static const uint32_t widths[] = {1025, 1500, 2048, 4097, 16385, 65537, 131077, 1048577};
    static const uint32_t ks[] = {1, 2, 31, 512, 1000, 1024};
    enum { ROWS = 3, PATTERNS = 12 };
    const uint32_t max_width = 1048577;
    ds4_gpu_tensor *scores = upload(NULL, (size_t)max_width * ROWS * 4);
    ds4_gpu_tensor *a = upload(NULL, (1024 * ROWS + 1) * 4), *b = upload(NULL, (1024 * ROWS + 1) * 4);
    ds4_gpu_tensor *c = upload(NULL, (1024 * ROWS + 1) * 4);
    CHECK(scores && a && b && c);
    float *s = ds4_gpu_tensor_contents(scores);
    int32_t *ia = ds4_gpu_tensor_contents(a), *ib = ds4_gpu_tensor_contents(b), *ic = ds4_gpu_tensor_contents(c);
    uint64_t cases = 0;
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
        const uint32_t width = widths[wi];
        for (uint32_t pattern = 0; pattern < PATTERNS; pattern++) {
            if (width == max_width && pattern % 3 != 0) continue;
            for (uint32_t t = 0; t < ROWS; t++) {
                const uint32_t chosen = 1u + t * 7u;
                for (uint32_t i = 0; i < width; i++) {
                    const float v = random_value();
                    const uint32_t hash = (i + 1u) * 2654435761u ^ (t * 40503u);
                    s[(size_t)t * width + i] =
                        pattern == 0 ? v :
                        pattern == 1 ? (float)(i % 7) :
                        pattern == 2 ? ((i / 8u) % 8u == chosen % 8u ? v : -INFINITY) :
                        pattern == 3 ? (float)i * 0.001f :
                        pattern == 4 ? -(float)i * 0.001f :
                        pattern == 5 ? 1.0f :
                        pattern == 6 ? (i % 97 == 0 ? fabsf(v) + 1.0f : (i & 1 ? -0.0f : 0.0f)) :
                        pattern == 7 ? nearest(v, 1) :
                        pattern == 8 ? (i % 4099 == 0 ? INFINITY : i % 4091 == 0 ? -INFINITY : v) :
                        pattern == 9 ? (i % 1031 == 0 ? v : -INFINITY) :
                        pattern == 10 ? (i % 97 == 0 ? fabsf(v) + 1.0f : i % 3 == 0 ?
                                         subnormal_value(hash, hash & 1u) : (i & 1 ? -0.0f : 0.0f)) :
                                        (i % 89 == 0 ? fabsf(v) + 1.0f : i % 5 == 0 ? -(fabsf(v) + 1.0f) :
                                         subnormal_value(hash, false));
                }
            }
            for (size_t ki = 0; ki < sizeof(ks) / sizeof(*ks); ki++) {
                const uint32_t k = ks[ki];
                if (k > width) continue;
                for (uint32_t i = 0; i <= k * ROWS; i++) ia[i] = ib[i] = ic[i] = -7;
                setenv("DS4_METAL_DISABLE_TOPK_SELECT", "1", 1);
                CHECK(ds4_gpu_indexer_topk_tensor(a, scores, width, ROWS, k));
                setenv("DS4_METAL_DISABLE_TOPK_RANK", "1", 1);
                CHECK(ds4_gpu_indexer_topk_tensor(c, scores, width, ROWS, k));
                unsetenv("DS4_METAL_DISABLE_TOPK_RANK");
                unsetenv("DS4_METAL_DISABLE_TOPK_SELECT");
                CHECK(ds4_gpu_indexer_topk_tensor(b, scores, width, ROWS, k));
                CHECK(ds4_gpu_synchronize());
                CHECK(ia[k * ROWS] == -7 && ib[k * ROWS] == -7 && ic[k * ROWS] == -7);
                for (uint32_t i = 0; i < k * ROWS; i++) {
                    if (ib[i] != ia[i] || ib[i] != ic[i]) {
                        fprintf(stderr, "top-k selection width=%u k=%u pattern=%u place=%u: selection %d, rank %d, merges %d\n",
                                width, k, pattern, i, ib[i], ia[i], ic[i]);
                        CHECK(0);
                    }
                }
                cases++;
            }
        }
    }
    fprintf(stderr, "V4.1 top-k selection: %llu cases, the same indices in the same places as the rank kernel and the merges PASS\n",
            (unsigned long long)cases);
    static const uint32_t timed[] = {1875, 2049, 4097, 8209, 16385, 32769, 65537, 131077};
    for (size_t ti = 0; ti < sizeof(timed) / sizeof(*timed); ti++) {
        for (uint32_t pattern = 0; pattern < 2; pattern++) {
            const uint32_t width = timed[ti];
            for (uint32_t i = 0; i < width; i++)
                s[i] = pattern == 0 || (i / 8u) % 8u == 3u ? random_value() : -INFINITY;
            double us[2];
            for (int sel = 0; sel < 2; sel++) {
                if (!sel) setenv("DS4_METAL_DISABLE_TOPK_SELECT", "1", 1);
                double best = 1e30;
                for (int rep = 0; rep < 5; rep++) {
                    const double begin = monotonic_seconds();
                    CHECK(ds4_gpu_begin_commands());
                    for (int call = 0; call < 20; call++) CHECK(ds4_gpu_indexer_topk_tensor(a, scores, width, 1, 512));
                    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                    const double t = (monotonic_seconds() - begin) * 1e6 / 20;
                    if (t < best) best = t;
                }
                us[sel] = best;
                unsetenv("DS4_METAL_DISABLE_TOPK_SELECT");
            }
            fprintf(stderr, "V4.1 top-k of 512 width=%u %s: rank %.1f us, selection %.1f us a call\n",
                    width, pattern ? "one block in eight" : "random", us[0], us[1]);
        }
    }
    unsetenv("DS4_METAL_TOPK_SELECT_MIN");
    ds4_gpu_tensor_free(scores); ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b); ds4_gpu_tensor_free(c);
    return 1;
}

static int check_router_bf16w(void) {
    enum { EMBD = 5120, NE = 384, FF = 2304 };
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint64_t router_b = (uint64_t)NE * EMBD * 4, q8_b = (uint64_t)EMBD / 32 * FF * sizeof(q8_block);
    const uint64_t off_router = 0, off_gate = router_b, off_up = router_b + q8_b, off_bias = router_b + 2 * q8_b;
    uint64_t bytes = off_bias + NE * 4;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    float *rw = model;
    for (uint64_t i = 0; i < (uint64_t)NE * EMBD; i++) rw[i] = bf16(random_value() * 0.01f);
    q8_block *w = (q8_block *)((char *)model + off_gate);
    for (uint64_t i = 0; i < 2 * q8_b / sizeof(q8_block); i++) {
        w[i].d = 0x2000;
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    float *bias = (float *)((char *)model + off_bias);
    for (int e = 0; e < NE; e++) bias[e] = (e % 5) * 0.0625f - 0.125f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    uint16_t *h16 = malloc((size_t)NE * EMBD * 2);
    CHECK(h16 && ds4_gpu_bf16w_pack_f32(h16, rw, (uint64_t)NE * EMBD));
    ds4_gpu_tensor *w16 = upload(h16, (size_t)NE * EMBD * 2);
    float *hx = malloc(EMBD * 4);
    ds4_gpu_tensor *x = upload(NULL, EMBD * 4);
    ds4_gpu_tensor *lg[2] = {upload(NULL, 512 * 4), upload(NULL, 512 * 4)};
    ds4_gpu_tensor *pr[2] = {upload(NULL, 512 * 4), upload(NULL, 512 * 4)};
    ds4_gpu_tensor *id[2] = {upload(NULL, 8 * 4), upload(NULL, 8 * 4)};
    ds4_gpu_tensor *wt[2] = {upload(NULL, 8 * 4), upload(NULL, 8 * 4)};
    ds4_gpu_tensor *md[2] = {upload(NULL, FF * 4), upload(NULL, FF * 4)};
    CHECK(hx && w16 && x && lg[0] && lg[1] && pr[0] && pr[1] && id[0] && id[1] && wt[0] && wt[1] && md[0] && md[1]);
    for (int round = 0; round < 24; round++) {
        const bool with_bias = round & 1;
        for (int i = 0; i < EMBD; i++) hx[i] = random_value() * (round % 3 == 0 ? 0.5f : round % 3 == 1 ? 3.0f : 0.02f);
        CHECK(ds4_gpu_tensor_write(x, 0, hx, EMBD * 4));
        for (int path = 0; path < 2; path++) {
            for (int arm = 0; arm < 2; arm++)
                CHECK(ds4_gpu_tensor_fill_f32(lg[arm], NAN, 512) && ds4_gpu_tensor_fill_f32(pr[arm], NAN, 512) &&
                      ds4_gpu_tensor_fill_f32(wt[arm], NAN, 8) && ds4_gpu_tensor_fill_f32(md[arm], NAN, FF));
            CHECK(ds4_gpu_begin_commands());
            if (path == 0) {
                CHECK(ds4_gpu_matmul_f32_tensor(lg[0], model, bytes, off_router, EMBD, NE, x, 1) &&
                      ds4_gpu_matmul_bf16w_tensor(lg[1], w16, EMBD, NE, x));
            } else {
                CHECK(ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(id[0], wt[0], pr[0], lg[0], md[0], model, bytes,
                      off_router, off_bias, with_bias, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f) == 1);
                CHECK(ds4_gpu_router_bf16w_shared_mid_select_rbf16_tensor(w16, id[1], wt[1], pr[1], lg[1], md[1], model,
                      bytes, off_bias, with_bias, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f) == 1);
            }
            CHECK(ds4_gpu_end_commands());
            struct { const char *name; ds4_gpu_tensor **t; uint32_t n; } cmp[] = {
                {"logits", lg, NE}, {"probs", pr, NE}, {"ids", id, 6}, {"weights", wt, 6}, {"mid", md, FF}};
            for (unsigned c = 0; c < (path ? 5u : 1u); c++) {
                float a[FF], b[FF];
                CHECK(ds4_gpu_tensor_read(cmp[c].t[0], 0, a, cmp[c].n * 4) && ds4_gpu_tensor_read(cmp[c].t[1], 0, b, cmp[c].n * 4));
                for (uint32_t i = 0; i < cmp[c].n; i++) {
                    if (memcmp(a + i, b + i, 4)) {
                        fprintf(stderr, "router 16-bit copy round %d path %d %s index %u: copy %.9g, F32 %.9g\n",
                                round, path, cmp[c].name, i, b[i], a[i]);
                        return 0;
                    }
                }
            }
        }
    }
    double us[2];
    for (int arm = 0; arm < 2; arm++) {
        double best = 1e30;
        for (int rep = 0; rep < 5; rep++) {
            const double begin = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int call = 0; call < 20; call++)
                CHECK(arm ? ds4_gpu_router_bf16w_shared_mid_select_rbf16_tensor(w16, id[1], wt[1], pr[1], lg[1], md[1],
                                model, bytes, off_bias, true, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f) == 1 :
                            ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(id[0], wt[0], pr[0], lg[0], md[0], model,
                                bytes, off_router, off_bias, true, off_gate, off_up, EMBD, NE, FF, x, 10.0f, 1.5f) == 1);
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            const double t = (monotonic_seconds() - begin) * 1e6 / 20;
            if (t < best) best = t;
        }
        us[arm] = best;
    }
    rw[777] = nextafterf(rw[777], 1.0f);
    CHECK(!ds4_gpu_bf16w_pack_f32(h16, rw, (uint64_t)NE * EMBD));
    fprintf(stderr, "V4.1 router from its 16-bit copy: 24 inputs, both paths bit for bit with F32; "
                    "router + shared mid %.1f us (F32) / %.1f us (copy) a call PASS\n", us[0], us[1]);
    ds4_gpu_tensor_free(w16); ds4_gpu_tensor_free(x);
    for (int a = 0; a < 2; a++) {
        ds4_gpu_tensor_free(lg[a]); ds4_gpu_tensor_free(pr[a]); ds4_gpu_tensor_free(id[a]);
        ds4_gpu_tensor_free(wt[a]); ds4_gpu_tensor_free(md[a]);
    }
    free(h16); free(hx);
    ds4_gpu_cleanup(); free(model);
    CHECK(ds4_gpu_init());
    return 1;
}

static int check_bf16w_shapes(void) {
    static const uint32_t ins[] = {2560, 4096, 5120, 6144, 8192}, outs[] = {512, 288, 384, 256, 256};
    for (int shape = 0; shape < 5; shape++) {
        const uint32_t in = ins[shape], out = outs[shape];
        const size_t wbytes = (size_t)in * out * 4;
        void *model = NULL;
        CHECK(posix_memalign(&model, getpagesize(), (wbytes + getpagesize() - 1) / getpagesize() * getpagesize()) == 0);
        float *w = model;
        for (size_t i = 0; i < (size_t)in * out; i++) w[i] = bf16(random_value() * 0.01f);
        uint16_t *h16 = malloc((size_t)in * out * 2);
        CHECK(h16 && ds4_gpu_bf16w_pack_f32(h16, w, (uint64_t)in * out));
        CHECK(ds4_gpu_set_model_map(model, wbytes));
        ds4_gpu_tensor *w16 = upload(h16, (size_t)in * out * 2), *xt = upload(NULL, (size_t)in * 4);
        ds4_gpu_tensor *ra = upload(NULL, (size_t)out * 4), *rb = upload(NULL, (size_t)out * 4);
        CHECK(w16 && xt && ra && rb);
        float *x = ds4_gpu_tensor_contents(xt), *a = ds4_gpu_tensor_contents(ra), *b = ds4_gpu_tensor_contents(rb);
        for (int round = 0; round < 300; round++) {
            for (uint32_t i = 0; i < in; i++) x[i] = round & 1 ? bf16(random_value()) : random_value() * 0.3f;
            CHECK(ds4_gpu_matmul_f32_tensor(ra, model, wbytes, 0, in, out, xt, 1));
            CHECK(ds4_gpu_matmul_bf16w_tensor(rb, w16, in, out, xt));
            CHECK(ds4_gpu_synchronize());
            CHECK(!memcmp(a, b, (size_t)out * 4));
        }
        double us[2];
        for (int path = 0; path < 2; path++) {
            double best = 1e30;
            for (int rep = 0; rep < 7; rep++) {
                const double begin = monotonic_seconds();
                CHECK(ds4_gpu_begin_commands());
                for (int call = 0; call < 40; call++)
                    CHECK(path ? ds4_gpu_matmul_bf16w_tensor(rb, w16, in, out, xt) :
                                 ds4_gpu_matmul_f32_tensor(ra, model, wbytes, 0, in, out, xt, 1));
                CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                const double t = (monotonic_seconds() - begin) * 1e6 / 40;
                if (t < best) best = t;
            }
            us[path] = best;
        }
        fprintf(stderr, "router matvec %u->%u from its 16-bit copy: 300 inputs bit for bit with F32; F32 %.1f us, copy %.1f us a call PASS\n",
                in, out, us[0], us[1]);
        uint64_t file_bytes = 0;
        CHECK(ds4_gpu_narrow_build(model, wbytes, 0, 1, in, out, &file_bytes) && file_bytes == wbytes);
        CHECK(ds4_gpu_narrow_has(model, 0) && !ds4_gpu_narrow_has(model, 4096));
        for (int round = 0; round < 50; round++) {
            for (uint32_t i = 0; i < in; i++) x[i] = random_value() * 0.3f;
            CHECK(ds4_gpu_matmul_f32_tensor(ra, model, wbytes, 0, in, out, xt, 1));
            CHECK(ds4_gpu_matmul_narrow_tensor(rb, model, 0, in, out, xt));
            CHECK(ds4_gpu_synchronize());
            CHECK(!memcmp(a, b, (size_t)out * 4));
        }
        ds4_gpu_narrow_forget(model);
        CHECK(!ds4_gpu_narrow_has(model, 0) && !ds4_gpu_matmul_narrow_tensor(rb, model, 0, in, out, xt));
        w[777] = nextafterf(w[777], 1.0f);
        CHECK(!ds4_gpu_narrow_build(model, wbytes, 0, 1, in, out, &file_bytes) && file_bytes == wbytes);
        ds4_gpu_narrow_forget(model);
        w[777] = bf16(w[777]);
        if (in == 4096 && out == 288) {
            CHECK(ds4_gpu_glm53_router_weights_bf16_prepare(5, model, wbytes, 0, in, out));
            for (int round = 0; round < 100; round++) {
                for (uint32_t i = 0; i < in; i++) x[i] = random_value() * 0.3f;
                CHECK(ds4_gpu_matmul_f32_tensor(ra, model, wbytes, 0, in, out, xt, 1));
                CHECK(ds4_gpu_glm53_router_matvec_bf16_prepared(rb, model, 5, in, out, xt));
                CHECK(ds4_gpu_synchronize());
                CHECK(!memcmp(a, b, (size_t)out * 4));
            }
            w[4321] = nextafterf(w[4321], 1.0f);
            CHECK(ds4_gpu_glm53_router_weights_bf16_prepare(6, model, wbytes, 0, in, out));
            CHECK(!ds4_gpu_glm53_router_matvec_bf16_prepared(rb, model, 6, in, out, xt));
            CHECK(!ds4_gpu_glm53_router_matvec_bf16_prepared(rb, (const char *)model + 64, 5, in, out, xt));
            fprintf(stderr, "GLM-5.3 decode router from its prepared slot: 100 inputs bit for bit, an inexact router "
                            "and another model's map declined PASS\n");
        }
        ds4_gpu_tensor_free(w16); ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ra); ds4_gpu_tensor_free(rb);
        free(h16);
        ds4_gpu_cleanup(); free(model);
        CHECK(ds4_gpu_init());
    }
    return 1;
}

static int check_q8_pair_rows(void) {
    static const struct { uint32_t in, a, b; } shapes[] = {{2560, 10240, 6144}, {2048, 300, 77}};
    enum { RMAX = 8 };
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint64_t wmax = (uint64_t)2560 / 32 * (10240 + 6144) * sizeof(q8_block);
    const uint64_t bytes = (wmax + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    q8_block *w = model;
    for (uint64_t i = 0; i < wmax / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, (uint64_t)RMAX * 5120 * 4);
    ds4_gpu_tensor *pa = upload(NULL, (uint64_t)RMAX * 10240 * 4), *pb = upload(NULL, (uint64_t)RMAX * 6144 * 4);
    ds4_gpu_tensor *sa = upload(NULL, (uint64_t)RMAX * 10240 * 4), *sb = upload(NULL, (uint64_t)RMAX * 6144 * 4);
    ds4_gpu_tensor *oa = upload(NULL, (uint64_t)RMAX * 10240 * 4), *ob = upload(NULL, (uint64_t)RMAX * 6144 * 4);
    float *h = malloc((size_t)RMAX * 5120 * 4);
    CHECK(x && pa && pb && sa && sb && oa && ob && h);
    int ok_all = 1;
    for (unsigned k = 0; k < sizeof(shapes) / sizeof(*shapes); k++) {
        const uint32_t in = shapes[k].in, na = shapes[k].a, nb = shapes[k].b;
        const uint64_t off_b = (uint64_t)in / 32 * na * sizeof(q8_block);
        uint64_t values = 0, p_std = 0, p_one = 0, took = 0;
        for (int round = 0; round < 6; round++) {
            for (uint32_t n = 2; n <= RMAX; n++) {
                for (uint32_t i = 0; i < n * in; i++) h[i] = random_value() * 0.4f + random_value() * 1.0e-3f;
                CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * in * 4));
                ds4_gpu_tensor *outs[6] = {pa, pb, sa, sb, oa, ob};
                const uint32_t widths[6] = {na, nb, na, nb, na, nb};
                for (int j = 0; j < 6; j++) CHECK(ds4_gpu_tensor_fill_f32(outs[j], NAN, n * widths[j]));
                CHECK(ds4_gpu_begin_commands());
                const int paired = ds4_gpu_qwen4_q8_pair_tensor(pa, pb, model, bytes, 0, off_b, in, na, nb, x, n);
                CHECK(ds4_gpu_matmul_q8_0_tensor(sa, model, bytes, 0, in, na, x, n) &&
                      ds4_gpu_matmul_q8_0_tensor(sb, model, bytes, off_b, in, nb, x, n));
                for (uint32_t r = 0; r < n; r++) {
                    ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * in * 4, (uint64_t)in * 4);
                    ds4_gpu_tensor *ya = ds4_gpu_tensor_view(oa, (uint64_t)r * na * 4, (uint64_t)na * 4);
                    ds4_gpu_tensor *yb = ds4_gpu_tensor_view(ob, (uint64_t)r * nb * 4, (uint64_t)nb * 4);
                    CHECK(xr && ya && yb && ds4_gpu_matmul_q8_0_tensor(ya, model, bytes, 0, in, na, xr, 1) &&
                          ds4_gpu_matmul_q8_0_tensor(yb, model, bytes, off_b, in, nb, xr, 1));
                    ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ya); ds4_gpu_tensor_free(yb);
                }
                CHECK(ds4_gpu_end_commands());
                if (!paired) continue;
                took++;
                p_std += fusion_partings(pa, sa, n * na) + fusion_partings(pb, sb, n * nb);
                p_one += fusion_partings(pa, oa, n * na) + fusion_partings(pb, ob, n * nb);
                values += (uint64_t)n * (na + nb);
            }
        }
        fprintf(stderr, "Q8_0 pair over 2-8 rows in one dispatch (%u -> %u and %u), 6 rounds, %llu of %u calls taken: "
                        "against the standalone rows calls %llu, against one row at a time %llu of %llu values "
                        "parted\n", in, na, nb, (unsigned long long)took, 6u * (RMAX - 1), (unsigned long long)p_std,
                (unsigned long long)p_one, (unsigned long long)values);
        ok_all &= took == 6u * (RMAX - 1) && p_std == 0 && p_one == 0;
    }
    {
        enum { IN = 5120, QA = 1280, KV = 512, ROUNDS = 64 };
        const uint64_t off_kv = (uint64_t)IN / 32 * QA * sizeof(q8_block);
        uint64_t values = 0, p_std = 0, p_one = 0, took = 0, stored = 0;
        for (int round = 0; round < ROUNDS; round++) {
            for (uint32_t n = 1; n <= RMAX; n++) {
                for (uint32_t i = 0; i < n * IN; i++) h[i] = random_value() * 0.4f + random_value() * 1.0e-3f;
                CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * IN * 4));
                ds4_gpu_tensor *outs[6] = {pa, pb, sa, sb, oa, ob};
                const uint32_t widths[6] = {QA, KV, QA, KV, QA, KV};
                for (int j = 0; j < 6; j++) CHECK(ds4_gpu_tensor_fill_f32(outs[j], NAN, n * widths[j]));
                CHECK(ds4_gpu_begin_commands());
                const int paired = ds4_gpu_matmul_q8_0_pair_rbf16_tensor(pa, pb, model, bytes, 0, off_kv, IN, QA, KV, x, n);
                ds4_gpu_core_store_bf16_begin();
                CHECK(ds4_gpu_matmul_q8_0_tensor(sa, model, bytes, 0, IN, QA, x, n));
                const int stored_a = ds4_gpu_core_store_bf16_end();
                if (!stored_a) CHECK(ds4_gpu_core_quantize(sa, QA, n, DS4_GPU_ACT_BF16));
                ds4_gpu_core_store_bf16_begin();
                CHECK(ds4_gpu_matmul_q8_0_tensor(sb, model, bytes, off_kv, IN, KV, x, n));
                const int stored_b = ds4_gpu_core_store_bf16_end();
                if (!stored_b) CHECK(ds4_gpu_core_quantize(sb, KV, n, DS4_GPU_ACT_BF16));
                for (uint32_t r = 0; r < n; r++) {
                    ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * IN * 4, (uint64_t)IN * 4);
                    ds4_gpu_tensor *ya = ds4_gpu_tensor_view(oa, (uint64_t)r * QA * 4, (uint64_t)QA * 4);
                    ds4_gpu_tensor *yb = ds4_gpu_tensor_view(ob, (uint64_t)r * KV * 4, (uint64_t)KV * 4);
                    CHECK(xr && ya && yb && ds4_gpu_matmul_q8_0_tensor(ya, model, bytes, 0, IN, QA, xr, 1) &&
                          ds4_gpu_core_quantize(ya, QA, 1, DS4_GPU_ACT_BF16) &&
                          ds4_gpu_matmul_q8_0_tensor(yb, model, bytes, off_kv, IN, KV, xr, 1) &&
                          ds4_gpu_core_quantize(yb, KV, 1, DS4_GPU_ACT_BF16));
                    ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ya); ds4_gpu_tensor_free(yb);
                }
                CHECK(ds4_gpu_end_commands());
                stored += n == 1 || (stored_a && stored_b);
                if (!paired) continue;
                took++;
                p_std += fusion_partings(pa, sa, n * QA) + fusion_partings(pb, sb, n * KV);
                p_one += fusion_partings(pa, oa, n * QA) + fusion_partings(pb, ob, n * KV);
                values += (uint64_t)n * (QA + KV);
            }
        }
        fprintf(stderr, "V4.1 q_a and kv rounded to BF16 at the store, one dispatch over 1-8 rows (%d -> %d and %d), "
                        "%d rounds, %llu of %u calls taken, %llu standalone pairs rounded at their own store: against "
                        "the two standalone rounded calls %llu, against one row at a time and a rounding pass %llu of "
                        "%llu values parted\n", IN, QA, KV, ROUNDS, (unsigned long long)took, (unsigned)ROUNDS * RMAX,
                (unsigned long long)stored, (unsigned long long)p_std, (unsigned long long)p_one,
                (unsigned long long)values);
        ok_all &= took == (uint64_t)ROUNDS * RMAX && stored == (uint64_t)ROUNDS * RMAX && p_std == 0 && p_one == 0;
    }
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(pa); ds4_gpu_tensor_free(pb); ds4_gpu_tensor_free(sa);
    ds4_gpu_tensor_free(sb); ds4_gpu_tensor_free(oa); ds4_gpu_tensor_free(ob);
    free(h); free(model);
    return ok_all;
}

static int check_qwen_router_rows(void) {
    enum { IN = 2560, OUT = 512, RMAX = 8 };
    const size_t wbytes = (size_t)IN * OUT * 4;
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), (wbytes + getpagesize() - 1) / getpagesize() * getpagesize()) == 0);
    float *w = model;
    for (size_t i = 0; i < (size_t)IN * OUT; i++) w[i] = bf16(random_value() * 0.01f);
    CHECK(ds4_gpu_set_model_map(model, wbytes));
    uint64_t file_bytes = 0;
    CHECK(ds4_gpu_narrow_build(model, wbytes, 0, 1, IN, OUT, &file_bytes) && ds4_gpu_narrow_has(model, 0));
    ds4_gpu_tensor *x = upload(NULL, (size_t)RMAX * IN * 4), *one = upload(NULL, (size_t)RMAX * OUT * 4);
    ds4_gpu_tensor *ext = upload(NULL, (size_t)RMAX * OUT * 4), *nar = upload(NULL, (size_t)RMAX * OUT * 4);
    ds4_gpu_tensor *exa = upload(NULL, (size_t)RMAX * OUT * 4);
    float *h = malloc((size_t)RMAX * IN * 4);
    CHECK(x && one && ext && nar && exa && h);
    uint64_t values = 0, p_ext = 0, p_nar = 0, p_exa = 0, exa_took = 0;
    for (int round = 0; round < 24; round++) {
        for (uint32_t n = 2; n <= RMAX; n++) {
            for (uint32_t i = 0; i < n * IN; i++) h[i] = round & 1 ? bf16(random_value()) : random_value() * 0.3f;
            CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * IN * 4));
            CHECK(ds4_gpu_tensor_fill_f32(one, NAN, n * OUT) && ds4_gpu_tensor_fill_f32(ext, NAN, n * OUT) &&
                  ds4_gpu_tensor_fill_f32(nar, NAN, n * OUT) && ds4_gpu_tensor_fill_f32(exa, NAN, n * OUT));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * IN * 4, (uint64_t)IN * 4);
                ds4_gpu_tensor *yr = ds4_gpu_tensor_view(one, (uint64_t)r * OUT * 4, (uint64_t)OUT * 4);
                CHECK(xr && yr && ds4_gpu_matmul_f32_tensor(yr, model, wbytes, 0, IN, OUT, xr, 1));
                ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(yr);
            }
            CHECK(ds4_gpu_matmul_f32_tensor(ext, model, wbytes, 0, IN, OUT, x, n));
            CHECK(ds4_gpu_matmul_narrow_rows_tensor(nar, model, 0, IN, OUT, x, n));
            const int took = ds4_gpu_matmul_f32_rows_exact_tensor(exa, model, wbytes, 0, IN, OUT, x, n);
            CHECK(ds4_gpu_end_commands());
            p_ext += fusion_partings(one, ext, n * OUT);
            p_nar += fusion_partings(one, nar, n * OUT);
            if (took) { exa_took++; p_exa += fusion_partings(one, exa, n * OUT); }
            values += (uint64_t)n * OUT;
        }
    }
    fprintf(stderr, "Qwen3.8 router (2560 -> 512) over 2-8 rows against one row at a time, 24 rounds, %llu values: "
                    "the F32 matvec over the rows %llu parted; the 16-bit copy's rows %llu; the F32 rows kernel %llu "
                    "(%llu of %u calls taken)\n", (unsigned long long)values, (unsigned long long)p_ext,
            (unsigned long long)p_nar, (unsigned long long)p_exa, (unsigned long long)exa_took, 24u * (RMAX - 1));
    ds4_gpu_narrow_forget(model);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(one); ds4_gpu_tensor_free(ext); ds4_gpu_tensor_free(nar);
    ds4_gpu_tensor_free(exa);
    free(h); free(model);
    return p_nar == 0 && p_exa == 0;
}

static uint16_t f16_bits(float v) { _Float16 h = (_Float16)v; uint16_t b; memcpy(&b, &h, 2); return b; }

static int check_held_embed(void) {
    enum { VOCAB = 2048, EMBD = 5120, HC = 4, RMAX = 8, GUARD = 33 };
    const uint64_t table_b = (uint64_t)VOCAB * EMBD * 2, row_b = (uint64_t)EMBD * HC * 4;
    const uint64_t bytes = (table_b + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    uint16_t *table = model;
    for (uint64_t i = 0; i < (uint64_t)VOCAB * EMBD; i++) table[i] = f16_bits(random_value());
    table[3] = 0x8000;
    table[5] = 0x0001;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    const uint32_t poison_bits = 0x7fc00000u;
    const uint64_t words = RMAX * row_b / 4 + GUARD;
    uint32_t *poison = malloc(words * 4), *one = malloc(words * 4), *gathered = malloc(words * 4);
    CHECK(poison && one && gathered);
    for (uint64_t i = 0; i < words; i++) poison[i] = poison_bits;
    ds4_gpu_tensor *a = upload(poison, words * 4), *b = upload(poison, words * 4);
    ds4_gpu_tensor *toks = upload(NULL, RMAX * 4);
    CHECK(a && b && toks);
    for (uint32_t n = 1; n <= RMAX; n++) {
        int32_t ids[RMAX];
        for (uint32_t i = 0; i < n; i++)
            ids[i] = i == 0 ? 0 : i == 1 ? VOCAB - 1 : (int32_t)((i * 977u + n * 31u) % VOCAB);
        CHECK(ds4_gpu_tensor_write(a, 0, poison, words * 4) && ds4_gpu_tensor_write(b, 0, poison, words * 4) &&
              ds4_gpu_tensor_write(toks, 0, ids, n * 4));
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t i = 0; i < n; i++) {
            ds4_gpu_tensor *row = ds4_gpu_tensor_view(a, (uint64_t)i * row_b, row_b);
            CHECK(row && ds4_gpu_embed_token_hc_tensor(row, model, bytes, 0, VOCAB, (uint32_t)ids[i], EMBD, HC));
            ds4_gpu_tensor_free(row);
        }
        ds4_gpu_tensor *rows = ds4_gpu_tensor_view(b, 0, n * row_b);
        CHECK(rows && ds4_gpu_embed_tokens_hc_tensor(rows, toks, model, bytes, 0, VOCAB, n, EMBD, HC));
        ds4_gpu_tensor_free(rows);
        CHECK(ds4_gpu_end_commands() && ds4_gpu_tensor_read(a, 0, one, words * 4) &&
              ds4_gpu_tensor_read(b, 0, gathered, words * 4));
        for (uint64_t i = 0; i < words; i++) {
            if (one[i] != gathered[i] || (i >= n * row_b / 4 && one[i] != poison_bits)) {
                fprintf(stderr, "held embed rows=%u word=%llu: one row at a time 0x%08x, gathered 0x%08x\n",
                        n, (unsigned long long)i, one[i], gathered[i]);
                CHECK(0);
            }
        }
    }
    fprintf(stderr, "V4.1 held embed: the gather from a token buffer writes the one-row embeddings' bits at 1-%d rows, "
                    "nothing past them PASS\n", RMAX);
    ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b); ds4_gpu_tensor_free(toks);
    free(poison); free(one); free(gathered);
    return 1;
}

static float e4m3_value(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const float v = e ? ldexpf(1.0f + m / 8.0f, e - 7) : ldexpf((float)m, -9);
    return c & 0x80 ? -v : v;
}

static int check_e4m3_rows(void) {
    static const uint32_t ins[] = {1280, 1024, 6144}, outs[] = {4096, 8192, 25600};
    enum { RMAX = 8, ROUNDS = 6, WIDE_ROUNDS = 8, NF = 2, TROWS = 4, TREPS = 9, TCALLS = 16 };
    static const char *const forms[NF] = {"grid", "held"};
    const char *chosen = getenv("DS4_CORE_E4M3_WIDE_ROWS");
    const bool entry_grid = chosen && !strcmp(chosen, "grid");
    uint64_t values = 0, parted = 0, form_values = 0, form_parted = 0;
    for (int shape = 0; shape < 3; shape++) {
        const uint32_t in = ins[shape], out = outs[shape];
        uint16_t *w = malloc((size_t)in * out * 2);
        CHECK(w);
        for (uint32_t rb = 0; rb < out / 32; rb++) for (uint32_t cb = 0; cb < in / 32; cb++) {
            const int k = -14 + (int)((rb * 7 + cb * 3) % 12);
            for (uint32_t r = rb * 32; r < rb * 32 + 32; r++) for (uint32_t c = cb * 32; c < cb * 32 + 32; c++) {
                seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
                uint8_t code = (uint8_t)(seed >> 8);
                if ((code & 0x7f) == 0x7f) code ^= 1;
                w[(size_t)r * in + c] = f16_bits(ldexpf(e4m3_value(code), k));
            }
        }
        uint8_t *codes = malloc((size_t)in * out);
        float *scales = malloc((size_t)(in / 32) * (out / 32) * 4);
        CHECK(codes && scales && ds4_gpu_e4m3b_pack_f16(codes, scales, w, in, out));
        ds4_gpu_tensor *ct = upload(codes, (size_t)in * out), *st = upload(scales, (size_t)(in / 32) * (out / 32) * 4);
        ds4_gpu_tensor *xt = upload(NULL, (size_t)RMAX * in * 4);
        ds4_gpu_tensor *y1 = upload(NULL, (size_t)RMAX * out * 4), *yr = upload(NULL, (size_t)RMAX * out * 4);
        float *h = malloc((size_t)RMAX * in * 4);
        CHECK(ct && st && xt && y1 && yr && h);
        const uint32_t nsg = (in + 127) / 128 > 8 ? 8 : (in + 127) / 128;
        const bool wide = in > 512 * nsg;
        ds4_gpu_tensor *yf[NF] = {NULL};
        for (int f = 0; wide && f < NF; f++) CHECK((yf[f] = upload(NULL, (size_t)RMAX * out * 4)) != NULL);
        uint64_t by_rows[RMAX + 1] = {0}, form_rows[NF][RMAX + 1] = {{0}}, shape_values = 0, shape_form_values = 0;
        for (int round = 0; round < (wide ? WIDE_ROUNDS : ROUNDS); round++)
            for (uint32_t n = 1; n <= RMAX; n++) {
                const bool both = wide && n >= 2;
                for (uint32_t i = 0; i < n * in; i++) h[i] = random_value() * (round & 1 ? 3.0f : 0.3f);
                CHECK(ds4_gpu_tensor_write(xt, 0, h, (uint64_t)n * in * 4) &&
                      ds4_gpu_tensor_fill_f32(y1, NAN, n * out) && ds4_gpu_tensor_fill_f32(yr, NAN, n * out));
                for (int f = 0; both && f < NF; f++) CHECK(ds4_gpu_tensor_fill_f32(yf[f], NAN, n * out));
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t r = 0; r < n; r++) {
                    ds4_gpu_tensor *xv = ds4_gpu_tensor_view(xt, (uint64_t)r * in * 4, (uint64_t)in * 4);
                    ds4_gpu_tensor *yv = ds4_gpu_tensor_view(y1, (uint64_t)r * out * 4, (uint64_t)out * 4);
                    CHECK(xv && yv && ds4_gpu_matmul_e4m3b_tensor(yv, ct, st, in, out, xv));
                    ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(yv);
                }
                CHECK(ds4_gpu_matmul_e4m3b_rows_tensor(yr, ct, st, in, out, xt, n));
                for (int f = 0; both && f < NF; f++)
                    CHECK(ds4_gpu_matmul_e4m3b_form_tensor(yf[f], ct, st, in, out, xt, n, forms[f]));
                CHECK(ds4_gpu_end_commands());
                const uint32_t p = fusion_partings(y1, yr, n * out);
                by_rows[n] += p;
                parted += p;
                for (int f = 0; both && f < NF; f++) form_rows[f][n] += fusion_partings(y1, yf[f], n * out);
                if (both) shape_form_values += (uint64_t)n * out;
                values += (uint64_t)n * out;
                shape_values += (uint64_t)n * out;
            }
        fprintf(stderr, "  %u -> %u, the rows entry (%s), parted at 1..%u rows:", in, out,
                !wide ? "the multi-token kernel" : entry_grid ? "the one-row kernel over a rows grid" :
                "the held rows kernel", RMAX);
        for (uint32_t n = 1; n <= RMAX; n++) fprintf(stderr, " %llu", (unsigned long long)by_rows[n]);
        fprintf(stderr, " of %llu values\n", (unsigned long long)shape_values);
        if (wide) {
            double us[NF][TREPS] = {{0}};
            for (int rep = -1; rep < TREPS; rep++)
                for (int f = 0; f < NF; f++) {
                    CHECK(ds4_gpu_synchronize() && ds4_gpu_begin_commands());
                    const double begin = monotonic_seconds();
                    for (int call = 0; call < TCALLS; call++)
                        CHECK(ds4_gpu_matmul_e4m3b_form_tensor(yf[f], ct, st, in, out, xt, TROWS, forms[f]));
                    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                    if (rep >= 0) us[f][rep] = (monotonic_seconds() - begin) * 1e6 / TCALLS;
                }
            for (int f = 0; f < NF; f++)
                for (int a = 1; a < TREPS; a++)
                    for (int b = a; b > 0 && us[f][b] < us[f][b - 1]; b--) {
                        const double t = us[f][b]; us[f][b] = us[f][b - 1]; us[f][b - 1] = t;
                    }
            for (int f = 0; f < NF; f++) {
                fprintf(stderr, "  %u -> %u, form %s, parted at 2..%u rows:", in, out, forms[f], RMAX);
                for (uint32_t n = 2; n <= RMAX; n++) {
                    fprintf(stderr, " %llu", (unsigned long long)form_rows[f][n]);
                    form_parted += form_rows[f][n];
                }
                form_values += shape_form_values;
                const double mine = us[f][TREPS / 2], grid = us[0][TREPS / 2];
                fprintf(stderr, " of %llu values; %d rows %.1f us a call, the grid form %.1f us, %.2fx (medians of "
                                "%d batches of %d calls; held)\n", (unsigned long long)shape_form_values, TROWS,
                        mine, grid, mine > 0 ? grid / mine : 0.0, TREPS, TCALLS);
            }
        }
        ds4_gpu_tensor_free(ct); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(xt);
        ds4_gpu_tensor_free(y1); ds4_gpu_tensor_free(yr);
        for (int f = 0; wide && f < NF; f++) ds4_gpu_tensor_free(yf[f]);
        free(w); free(codes); free(scales); free(h);
    }
    fprintf(stderr, "E4M3 matvec's rows entry (1280 -> 4096 and 1024 -> 8192 for %d rounds, the Engram projection's "
                    "6144 -> 25600 for %d) against one row at a time, 1-%d rows: %llu of %llu values parted; the "
                    "grid and held forms at 6144 -> 25600, 2-%d rows: %llu of %llu values parted\n", ROUNDS,
            WIDE_ROUNDS, RMAX, (unsigned long long)parted, (unsigned long long)values, RMAX,
            (unsigned long long)form_parted, (unsigned long long)form_values);
    return parted == 0 && values > 0 && form_parted == 0 && form_values > 0;
}

static int check_e4m3_matvec(void) {
    static const uint32_t ins[] = {6144, 1280, 1024, 4096, 4096, 4096, 10240, 320},
                          outs[] = {25600, 4096, 8192, 512, 1024, 256, 320, 10240};
    for (int shape = 0; shape < 8; shape++) {
        const uint32_t in = ins[shape], out = outs[shape];
        const size_t wbytes = (size_t)in * out * 2;
        void *model = NULL;
        CHECK(posix_memalign(&model, getpagesize(), (wbytes + getpagesize() - 1) / getpagesize() * getpagesize()) == 0);
        uint16_t *w = model;
        for (uint32_t rb = 0; rb < out / 32; rb++) for (uint32_t cb = 0; cb < in / 32; cb++) {
            const int k = -14 + (int)((rb * 7 + cb * 3) % 12);
            for (uint32_t r = rb * 32; r < rb * 32 + 32; r++) for (uint32_t c = cb * 32; c < cb * 32 + 32; c++) {
                seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
                uint8_t code = (uint8_t)(seed >> 8);
                if ((code & 0x7f) == 0x7f) code ^= 1;
                w[(size_t)r * in + c] = f16_bits(ldexpf(e4m3_value(code), k));
            }
        }
        uint8_t *codes = malloc((size_t)in * out);
        float *scales = malloc((size_t)(in / 32) * (out / 32) * 4);
        CHECK(codes && scales && ds4_gpu_e4m3b_pack_f16(codes, scales, w, in, out));
        CHECK(ds4_gpu_set_model_map(model, wbytes));
        ds4_gpu_tensor *ct = upload(codes, (size_t)in * out), *st = upload(scales, (size_t)(in / 32) * (out / 32) * 4);
        ds4_gpu_tensor *xt = upload(NULL, (size_t)in * 4), *ra = upload(NULL, ((size_t)out + 1) * 4), *rb = upload(NULL, ((size_t)out + 1) * 4);
        CHECK(ct && st && xt && ra && rb);
        float *x = ds4_gpu_tensor_contents(xt), *a = ds4_gpu_tensor_contents(ra), *b = ds4_gpu_tensor_contents(rb);
        const int rounds = shape == 0 ? 60 : 200;
        for (int round = 0; round < rounds; round++) {
            for (uint32_t i = 0; i < in; i++) x[i] = round & 1 ? bf16(random_value()) : random_value() * 0.01f;
            for (uint32_t i = 0; i < out; i++) a[i] = b[i] = NAN;
            a[out] = b[out] = 12345.0f;
            CHECK(ds4_gpu_matmul_f16_tensor(ra, model, wbytes, 0, in, out, xt, 1));
            CHECK(ds4_gpu_matmul_e4m3b_tensor(rb, ct, st, in, out, xt));
            CHECK(ds4_gpu_synchronize());
            CHECK(a[out] == 12345.0f && b[out] == 12345.0f);
            for (uint32_t i = 0; i < out; i++) {
                if (memcmp(&a[i], &b[i], 4)) {
                    fprintf(stderr, "E4M3 matvec %u->%u round %d row %u: %.9g vs %.9g\n", in, out, round, i, a[i], b[i]);
                    CHECK(0);
                }
            }
        }
        double us[2];
        for (int path = 0; path < 2; path++) {
            double best = 1e30;
            for (int rep = 0; rep < 5; rep++) {
                const double begin = monotonic_seconds();
                CHECK(ds4_gpu_begin_commands());
                for (int call = 0; call < 20; call++)
                    CHECK(path ? ds4_gpu_matmul_e4m3b_tensor(rb, ct, st, in, out, xt) :
                                 ds4_gpu_matmul_f16_tensor(ra, model, wbytes, 0, in, out, xt, 1));
                CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                const double t = (monotonic_seconds() - begin) * 1e6 / 20;
                if (t < best) best = t;
            }
            us[path] = best;
        }
        fprintf(stderr, "V4.1 E4M3 matvec %u->%u: %d inputs bit for bit with F16; F16 %.1f us, E4M3 %.1f us a call PASS\n",
                in, out, rounds, us[0], us[1]);
        w[12345] ^= 1;
        CHECK(!ds4_gpu_e4m3b_pack_f16(codes, scales, w, in, out));
        ds4_gpu_tensor_free(ct); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ra); ds4_gpu_tensor_free(rb);
        free(codes); free(scales);
        ds4_gpu_cleanup(); free(model);
        CHECK(ds4_gpu_init());
    }
    return 1;
}

static int overlapped_sums_equal(const char *what, ds4_gpu_tensor *t, const float *a, const float *b,
                                 uint32_t n, bool unwaited) {
    float *got = unwaited ? ds4_gpu_tensor_contents(t) : malloc((size_t)n * 4);
    CHECK(got && (unwaited || ds4_gpu_tensor_read(t, 0, got, (uint64_t)n * 4)));
    for (uint32_t i = 0; i < n; i++) {
        const float want = a[i] + b[i];
        if (memcmp(&want, got + i, 4)) {
            fprintf(stderr, "overlapped commit, %s: float %u got %a want %a\n", what, i, got[i], want);
            if (!unwaited) free(got);
            return 0;
        }
    }
    if (!unwaited) free(got);
    return 1;
}

#define RL_ROUNDED(call, x, n) \
    (ds4_gpu_core_store_bf16_begin(), (call) ? \
        (ds4_gpu_core_store_bf16_end() || ds4_gpu_core_quantize((x), (n), 1, DS4_GPU_ACT_BF16)) : \
        (ds4_gpu_core_store_bf16_end(), 0))

static ds4_gpu_tensor *rl_row(ds4_gpu_tensor *t, uint32_t row, uint32_t width) {
    return ds4_gpu_tensor_view(t, (uint64_t)row * width * 4, (uint64_t)width * 4);
}

static int rl_snap(ds4_gpu_tensor *dst, ds4_gpu_tensor *src, uint32_t row, uint32_t rows, uint32_t width) {
    return ds4_gpu_tensor_copy(dst, (uint64_t)row * width * 4, src, (uint64_t)row * width * 4,
                               (uint64_t)rows * width * 4);
}

static uint32_t rl_words_parted(ds4_gpu_tensor *a, ds4_gpu_tensor *b, uint64_t offset, uint32_t words) {
    uint32_t *x = malloc((size_t)words * 4), *y = malloc((size_t)words * 4), parted = 0;
    if (!x || !y || !ds4_gpu_tensor_read(a, offset, x, (uint64_t)words * 4) ||
        !ds4_gpu_tensor_read(b, offset, y, (uint64_t)words * 4)) parted = words;
    else for (uint32_t i = 0; i < words; i++) parted += x[i] != y[i];
    free(x); free(y);
    return parted;
}

static int check_rows_loops_engram_add(void) {
    enum { D = 5120, RMAX = 8, ROUNDS = 8 };
    ds4_gpu_tensor *res[2] = {upload(NULL, (size_t)RMAX * 4 * D * 4), upload(NULL, (size_t)RMAX * 4 * D * 4)};
    ds4_gpu_tensor *kv = upload(NULL, (size_t)RMAX * 5 * D * 4);
    ds4_gpu_tensor *qw = upload(NULL, (size_t)4 * D * 4), *kw = upload(NULL, (size_t)4 * D * 4);
    float *h = malloc((size_t)RMAX * 5 * D * 4);
    CHECK(res[0] && res[1] && kv && qw && kw && h);
    for (int i = 0; i < 4 * D; i++) h[i] = 1.0f + random_value() * 0.05f;
    CHECK(ds4_gpu_tensor_write(qw, 0, h, (uint64_t)4 * D * 4));
    for (int i = 0; i < 4 * D; i++) h[i] = 1.0f + random_value() * 0.05f;
    CHECK(ds4_gpu_tensor_write(kw, 0, h, (uint64_t)4 * D * 4));
    uint64_t parted = 0, values = 0;
    for (uint32_t n = 1; n <= RMAX; n++)
        for (uint32_t round = 0; round < ROUNDS; round++) {
            for (uint32_t i = 0; i < n * 4 * D; i++) h[i] = bf16(random_value() * (round & 1 ? 0.9f : 0.2f));
            CHECK(ds4_gpu_tensor_write(res[0], 0, h, (uint64_t)n * 4 * D * 4) &&
                  ds4_gpu_tensor_write(res[1], 0, h, (uint64_t)n * 4 * D * 4));
            for (uint32_t i = 0; i < n * 5 * D; i++) h[i] = random_value() * 0.3f;
            CHECK(ds4_gpu_tensor_write(kv, 0, h, (uint64_t)n * 5 * D * 4));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *rv = rl_row(res[0], r, 4 * D), *kr = rl_row(kv, r, 5 * D);
                CHECK(rv && kr && ds4_gpu_dsv41_engram_add(rv, kr, qw, kw, NULL, NULL, 0, 1, D, 1, 1e-6f));
                ds4_gpu_tensor_free(rv); ds4_gpu_tensor_free(kr);
            }
            CHECK(ds4_gpu_dsv41_engram_add(res[1], kv, qw, kw, NULL, NULL, 0, n, D, n, 1e-6f));
            CHECK(ds4_gpu_end_commands());
            parted += fusion_partings(res[0], res[1], n * 4 * D);
            values += (uint64_t)n * 4 * D;
        }
    fprintf(stderr, "V4.1 Engram gate over 1-%u rows in one dispatch against a dispatch a row (4 x 5120 a row), "
                    "%u rounds: %llu of %llu values parted\n", RMAX, ROUNDS, (unsigned long long)parted,
            (unsigned long long)values);
    ds4_gpu_tensor *all[] = {res[0], res[1], kv, qw, kw};
    for (int k = 0; k < 5; k++) ds4_gpu_tensor_free(all[k]);
    free(h);
    return parted == 0 && values > 0;
}

static int check_rows_loops_sums(void) {
    enum { E = 5120, HC = 4, MIX = 24, T = 3, RMAX = 8, ROUNDS = 8 };
    const uint64_t bytes = ((uint64_t)E * 4 + getpagesize() - 1) / getpagesize() * getpagesize();
    float *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    memset(model, 0, bytes);
    for (int i = 0; i < E; i++) model[i] = 0.8f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    const float mean_h[HC] = {0.25f, 0.25f, 0.25f, 0.25f};
    ds4_gpu_tensor *res = upload(NULL, (size_t)RMAX * HC * E * 4), *split = upload(NULL, RMAX * MIX * 4);
    ds4_gpu_tensor *mean = upload(mean_h, sizeof(mean_h));
    ds4_gpu_tensor *feat[3], *x[2], *nrm[2];
    for (int k = 0; k < 3; k++) CHECK((feat[k] = upload(NULL, (size_t)RMAX * T * E * 4)) != NULL);
    for (int k = 0; k < 2; k++)
        CHECK((x[k] = upload(NULL, (size_t)RMAX * E * 4)) != NULL && (nrm[k] = upload(NULL, (size_t)RMAX * E * 4)) != NULL);
    float *h = malloc((size_t)RMAX * HC * E * 4), sp[RMAX * MIX];
    CHECK(res && split && mean && h);
    uint64_t p_one = 0, p_rows = 0, p_x = 0, p_norm = 0, values = 0;
    for (uint32_t n = 1; n <= RMAX; n++)
        for (uint32_t round = 0; round < ROUNDS; round++) {
            const uint32_t k = round % T;
            for (uint32_t i = 0; i < n * HC * E; i++) h[i] = bf16(random_value() * (round & 1 ? 1.5f : 0.4f));
            for (uint32_t i = 0; i < n * MIX; i++) sp[i] = random_value() * 0.5f;
            CHECK(ds4_gpu_tensor_write(res, 0, h, (uint64_t)n * HC * E * 4) &&
                  ds4_gpu_tensor_write(split, 0, sp, (uint64_t)n * MIX * 4));
            for (int a = 0; a < 3; a++) CHECK(ds4_gpu_tensor_fill_f32(feat[a], NAN, RMAX * T * E));
            for (int a = 0; a < 2; a++)
                CHECK(ds4_gpu_tensor_fill_f32(x[a], NAN, RMAX * E) && ds4_gpu_tensor_fill_f32(nrm[a], NAN, RMAX * E));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *rv = rl_row(res, r, HC * E), *d0 = rl_row(feat[0], r * T + k, E);
                ds4_gpu_tensor *d1 = rl_row(feat[1], r * T + k, E), *xv = rl_row(x[0], r, E), *nv = rl_row(nrm[0], r, E);
                ds4_gpu_tensor *pre = ds4_gpu_tensor_view(split, (uint64_t)r * MIX * 4, HC * 4);
                CHECK(rv && d0 && d1 && xv && nv && pre);
                CHECK(ds4_gpu_hc_weighted_sum_tensor(d0, rv, mean, E, HC) &&
                      ds4_gpu_core_quantize(d0, E, 1, DS4_GPU_ACT_BF16));
                CHECK(RL_ROUNDED(ds4_gpu_hc_weighted_sum_rows_tensor(d1, (uint64_t)E * 4, rv, mean, 0, E, HC, 1), d1, E));
                CHECK(ds4_gpu_hc_weighted_sum_tensor(xv, rv, pre, E, HC) &&
                      ds4_gpu_core_quantize(xv, E, 1, DS4_GPU_ACT_BF16) &&
                      RL_ROUNDED(ds4_gpu_rms_norm_weight_tensor(nv, xv, model, bytes, 0, E, 1e-6f), nv, E));
                ds4_gpu_tensor *v[] = {rv, d0, d1, xv, nv, pre};
                for (int a = 0; a < 6; a++) ds4_gpu_tensor_free(v[a]);
            }
            const uint32_t span_floats = ((n - 1) * T + 1) * E;
            ds4_gpu_tensor *span = ds4_gpu_tensor_view(feat[2], (uint64_t)k * E * 4, (uint64_t)span_floats * 4);
            CHECK(span && RL_ROUNDED(ds4_gpu_hc_weighted_sum_rows_tensor(span, (uint64_t)T * E * 4, res, mean, 0,
                                                                     E, HC, n), span, span_floats));
            ds4_gpu_tensor_free(span);
            CHECK(RL_ROUNDED(ds4_gpu_hc_weighted_sum_rows_tensor(x[1], (uint64_t)E * 4, res, split, MIX * 4, E, HC, n),
                             x[1], E * n) &&
                  RL_ROUNDED(ds4_gpu_rms_norm_weight_rows_tensor(nrm[1], x[1], model, bytes, 0, E, n, 1e-6f),
                             nrm[1], E * n));
            CHECK(ds4_gpu_end_commands());
            p_one += fusion_partings(feat[0], feat[1], RMAX * T * E);
            p_rows += fusion_partings(feat[0], feat[2], RMAX * T * E);
            p_x += fusion_partings(x[0], x[1], RMAX * E);
            p_norm += fusion_partings(nrm[0], nrm[1], RMAX * E);
            values += (uint64_t)n * E;
        }
    fprintf(stderr, "V4.1 drafter capture and verify head prelude over 1-%u rows (4 x 5120 -> 5120), %u rounds, "
                    "against the weighted sum and its rounding pass a row: the capture's rounded sum %llu parted, "
                    "its rows form into every third slot %llu, the head's rows sum %llu, the head's rows norm %llu, "
                    "of %llu values each\n", RMAX, ROUNDS, (unsigned long long)p_one, (unsigned long long)p_rows,
            (unsigned long long)p_x, (unsigned long long)p_norm, (unsigned long long)values);
    ds4_gpu_tensor *all[] = {res, split, mean, feat[0], feat[1], feat[2], x[0], x[1], nrm[0], nrm[1]};
    for (int a = 0; a < 10; a++) ds4_gpu_tensor_free(all[a]);
    free(h); free(model);
    return !p_one && !p_rows && !p_x && !p_norm && values > 0;
}

static int check_rows_loops_publish(void) {
    enum { E = 5120, D = 512, K = 128, IW = 32, RMAX = 8, ROUNDS = 6, CAP = 4096, KEYW = 17, LATW = 72,
           ST_PK = 0, ST_PS, ST_POOLED, ST_NORMED, ST_KEY, ST_KEYN, ST_KEYR, ST_KEYQ, ST_LATR, ST_LATQ, ST_IW,
           STAGES };
    static const uint32_t widths[STAGES] = {D, D, D, D, K, K, K, K, D, D, IW};
    static const char *const names[STAGES] = {"compressor kv", "compressor gate", "pooled latent", "latent norm",
        "index key", "index key norm", "index key rope", "index key FP4", "latent rope", "latent FP4",
        "indexer weights"};
    static const struct { uint32_t ratio, start; } cases[] = {{2, 1000}, {2, 1001}, {1, 1000}, {1, 1001}};
    const uint64_t off_kv = 0, off_gate = off_kv + (uint64_t)E * D * 2, off_key = off_gate + (uint64_t)E * D * 2;
    const uint64_t off_proj = off_key + (uint64_t)D * K * 2, off_ln = off_proj + (uint64_t)E * IW * 2;
    const uint64_t off_kn = off_ln + D * 4;
    const uint64_t bytes = (off_kn + K * 4 + getpagesize() - 1) / getpagesize() * getpagesize();
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    memset(model, 0, bytes);
    uint16_t *w16 = (uint16_t *)model;
    for (uint64_t i = 0; i < off_ln / 2; i++) w16[i] = f16_bits(random_value() * 0.02f);
    float *nw = (float *)(model + off_ln);
    for (int i = 0; i < D + K; i++) nw[i] = 1.0f + random_value() * 0.05f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, (size_t)RMAX * E * 4);
    ds4_gpu_tensor *t[2][STAGES], *lat[2], *ik[2], *prevk[2], *prevs[2], *keys[2], *comp[2];
    for (int p = 0; p < 2; p++) {
        for (int s = 0; s < STAGES; s++) CHECK((t[p][s] = upload(NULL, (size_t)(RMAX + 1) * widths[s] * 4)) != NULL);
        CHECK((lat[p] = upload(NULL, (size_t)(RMAX + 1) * D * 4)) != NULL &&
              (ik[p] = upload(NULL, (size_t)(RMAX + 1) * K * 4)) != NULL &&
              (prevk[p] = upload(NULL, D * 4)) != NULL && (prevs[p] = upload(NULL, D * 4)) != NULL &&
              (keys[p] = upload(NULL, (size_t)CAP * KEYW * 4)) != NULL &&
              (comp[p] = upload(NULL, (size_t)CAP * LATW * 4)) != NULL);
    }
    float *h = malloc((size_t)RMAX * E * 4), pv[2 * D];
    CHECK(x && h);
    uint64_t parted[STAGES] = {0}, p_keys = 0, p_comp = 0, p_prev = 0, values = 0;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++)
        for (uint32_t n = 1; n <= RMAX; n++)
            for (uint32_t round = 0; round < ROUNDS; round++) {
                const uint32_t ratio = cases[c].ratio, start = cases[c].start + round * 122u;
                const uint32_t first = start / ratio, pairs = (start + n) / ratio - first;
                for (uint32_t i = 0; i < n * E; i++) h[i] = bf16(random_value() * (round & 1 ? 1.2f : 0.3f));
                for (int i = 0; i < 2 * D; i++) pv[i] = random_value() * (i < D ? 0.5f : 4.0f);
                CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * E * 4));
                for (int p = 0; p < 2; p++) {
                    for (int s = 0; s < STAGES; s++)
                        CHECK(ds4_gpu_tensor_fill_f32(t[p][s], NAN, (RMAX + 1) * widths[s]));
                    CHECK(ds4_gpu_tensor_fill_f32(lat[p], NAN, (RMAX + 1) * D) &&
                          ds4_gpu_tensor_fill_f32(ik[p], NAN, (RMAX + 1) * K) &&
                          ds4_gpu_tensor_fill_f32(keys[p], NAN, CAP * KEYW) &&
                          ds4_gpu_tensor_fill_f32(comp[p], NAN, CAP * LATW) &&
                          ds4_gpu_tensor_write(prevk[p], 0, pv, D * 4) &&
                          ds4_gpu_tensor_write(prevs[p], 0, pv + D, D * 4));
                }
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t i = 0; i < n; i++) {
                    const uint32_t pos = start + i, boundary = (pos + 1u) % ratio == 0u;
                    const uint32_t j = (pos + 1u) / ratio - first - (boundary ? 1u : 0u);
                    ds4_gpu_tensor *xv = rl_row(x, i, E), *pkv = rl_row(t[0][ST_PK], i, D);
                    ds4_gpu_tensor *psv = rl_row(t[0][ST_PS], i, D), *latv = rl_row(lat[0], j, D);
                    ds4_gpu_tensor *ikv = rl_row(ik[0], j, K), *iwv = rl_row(t[0][ST_IW], i, IW);
                    ds4_gpu_tensor *kqv = rl_row(t[0][ST_KEYQ], j, K), *lqv = rl_row(t[0][ST_LATQ], j, D);
                    CHECK(xv && pkv && psv && latv && ikv && iwv && kqv && lqv);
                    if (ratio == 2) {
                        CHECK(ds4_gpu_matmul_f16_tensor(pkv, model, bytes, off_kv, E, D, xv, 1) &&
                              ds4_gpu_matmul_f16_tensor(psv, model, bytes, off_gate, E, D, xv, 1) &&
                              ds4_gpu_dsv41_pool2(latv, pkv, psv, prevk[0], prevs[0], D, 1, pos));
                    } else {
                        CHECK(RL_ROUNDED(ds4_gpu_matmul_f16_tensor(pkv, model, bytes, off_kv, E, D, xv, 1), pkv, D) &&
                              ds4_gpu_tensor_copy(latv, 0, pkv, 0, D * 4));
                    }
                    if (boundary) {
                        const uint32_t rope_pos = pos + 1u - ratio;
                        CHECK(rl_snap(t[0][ST_POOLED], lat[0], j, 1, D) &&
                              RL_ROUNDED(ds4_gpu_rms_norm_weight_tensor(latv, latv, model, bytes, off_ln, D, 1e-6f),
                                         latv, D) &&
                              rl_snap(t[0][ST_NORMED], lat[0], j, 1, D) &&
                              RL_ROUNDED(ds4_gpu_matmul_f16_tensor(ikv, model, bytes, off_key, D, K, latv, 1), ikv, K) &&
                              rl_snap(t[0][ST_KEY], ik[0], j, 1, K) &&
                              RL_ROUNDED(ds4_gpu_rms_norm_weight_tensor(ikv, ikv, model, bytes, off_kn, K, 1e-6f),
                                         ikv, K) &&
                              rl_snap(t[0][ST_KEYN], ik[0], j, 1, K) &&
                              ds4_gpu_dsv41_rope(ikv, K, 1, 1, rope_pos, true, false) &&
                              rl_snap(t[0][ST_KEYR], ik[0], j, 1, K) && rl_snap(t[0][ST_KEYQ], ik[0], j, 1, K) &&
                              ds4_gpu_core_quantize(kqv, K, 1, DS4_GPU_ACT_FP4_E8M0) &&
                              ds4_gpu_core_quantize_pack(ikv, K, 1, DS4_GPU_ACT_FP4_E8M0, keys[0], first + j) &&
                              ds4_gpu_dsv41_rope(latv, D, 1, 1, rope_pos, true, false) &&
                              rl_snap(t[0][ST_LATR], lat[0], j, 1, D) && rl_snap(t[0][ST_LATQ], lat[0], j, 1, D) &&
                              ds4_gpu_core_quantize(lqv, D, 1, DS4_GPU_ACT_FP4_E4M3) &&
                              ds4_gpu_core_quantize_pack(latv, D, 1, DS4_GPU_ACT_FP4_E4M3, comp[0], first + j));
                    }
                    CHECK(RL_ROUNDED(ds4_gpu_matmul_f16_tensor(iwv, model, bytes, off_proj, E, IW, xv, 1), iwv, IW));
                    ds4_gpu_tensor *v[] = {xv, pkv, psv, latv, ikv, iwv, kqv, lqv};
                    for (int a = 0; a < 8; a++) ds4_gpu_tensor_free(v[a]);
                }
                if (ratio == 2) {
                    CHECK(ds4_gpu_dsv41_projection_rows(t[1][ST_PK], model, bytes, off_kv, E, D, n, x) &&
                          ds4_gpu_dsv41_projection_rows(t[1][ST_PS], model, bytes, off_gate, E, D, n, x) &&
                          ds4_gpu_dsv41_pool2(lat[1], t[1][ST_PK], t[1][ST_PS], prevk[1], prevs[1], D, n, start));
                } else {
                    CHECK(RL_ROUNDED(ds4_gpu_dsv41_projection_rows(lat[1], model, bytes, off_kv, E, D, n, x),
                                     lat[1], D * n));
                }
                if (pairs) {
                    CHECK(rl_snap(t[1][ST_POOLED], lat[1], 0, pairs, D) &&
                          RL_ROUNDED(ds4_gpu_rms_norm_weight_rows_tensor(lat[1], lat[1], model, bytes, off_ln, D,
                                                                         pairs, 1e-6f), lat[1], D * pairs) &&
                          rl_snap(t[1][ST_NORMED], lat[1], 0, pairs, D) &&
                          RL_ROUNDED(ds4_gpu_dsv41_projection_rows(ik[1], model, bytes, off_key, D, K, pairs, lat[1]),
                                     ik[1], K * pairs) &&
                          rl_snap(t[1][ST_KEY], ik[1], 0, pairs, K) &&
                          RL_ROUNDED(ds4_gpu_rms_norm_weight_rows_tensor(ik[1], ik[1], model, bytes, off_kn, K,
                                                                         pairs, 1e-6f), ik[1], K * pairs) &&
                          rl_snap(t[1][ST_KEYN], ik[1], 0, pairs, K) &&
                          ds4_gpu_dsv41_rope_stride(ik[1], K, 1, pairs, first * ratio, ratio, true, false) &&
                          rl_snap(t[1][ST_KEYR], ik[1], 0, pairs, K) && rl_snap(t[1][ST_KEYQ], ik[1], 0, pairs, K) &&
                          ds4_gpu_core_quantize(t[1][ST_KEYQ], K, pairs, DS4_GPU_ACT_FP4_E8M0) &&
                          ds4_gpu_core_quantize_pack(ik[1], K, pairs, DS4_GPU_ACT_FP4_E8M0, keys[1], first) &&
                          ds4_gpu_dsv41_rope_stride(lat[1], D, 1, pairs, first * ratio, ratio, true, false) &&
                          rl_snap(t[1][ST_LATR], lat[1], 0, pairs, D) && rl_snap(t[1][ST_LATQ], lat[1], 0, pairs, D) &&
                          ds4_gpu_core_quantize(t[1][ST_LATQ], D, pairs, DS4_GPU_ACT_FP4_E4M3) &&
                          ds4_gpu_core_quantize_pack(lat[1], D, pairs, DS4_GPU_ACT_FP4_E4M3, comp[1], first));
                }
                CHECK(RL_ROUNDED(ds4_gpu_dsv41_projection_rows(t[1][ST_IW], model, bytes, off_proj, E, IW, n, x),
                                 t[1][ST_IW], IW * n));
                CHECK(ds4_gpu_end_commands());
                for (int s = 0; s < STAGES; s++) {
                    if (ratio == 1 && (s == ST_PK || s == ST_PS)) continue;
                    parted[s] += fusion_partings(t[0][s], t[1][s], (RMAX + 1) * widths[s]);
                }
                p_keys += rl_words_parted(keys[0], keys[1], 0, CAP * KEYW);
                p_comp += rl_words_parted(comp[0], comp[1], 0, CAP * LATW);
                p_prev += fusion_partings(prevk[0], prevk[1], D) + fusion_partings(prevs[0], prevs[1], D);
                values += n;
            }
    uint64_t total = p_keys + p_comp + p_prev;
    for (int s = 0; s < STAGES; s++) {
        total += parted[s];
        if (parted[s]) fprintf(stderr, "  %s: %llu values parted\n", names[s], (unsigned long long)parted[s]);
    }
    fprintf(stderr, "V4.1 compressor publish and indexer weights over 1-%u rows against a row at a time (F16 5120 -> "
                    "512 twice, 512 -> 128, 5120 -> 32; pool, norms, rope, FP4 stores; ratios 2 and 1, even and odd "
                    "starts), %u rounds, %llu rows: stages %llu parted, packed keys %llu, packed latents %llu, the "
                    "pair's carry %llu\n", RMAX, ROUNDS, (unsigned long long)values,
            (unsigned long long)(total - p_keys - p_comp - p_prev), (unsigned long long)p_keys,
            (unsigned long long)p_comp, (unsigned long long)p_prev);
    for (int p = 0; p < 2; p++) {
        for (int s = 0; s < STAGES; s++) ds4_gpu_tensor_free(t[p][s]);
        ds4_gpu_tensor *all[] = {lat[p], ik[p], prevk[p], prevs[p], keys[p], comp[p]};
        for (int a = 0; a < 6; a++) ds4_gpu_tensor_free(all[a]);
    }
    ds4_gpu_tensor_free(x);
    free(h); free(model);
    return total == 0 && values > 0;
}

static int check_rows_loops(void) {
    return check_rows_loops_engram_add() && check_rows_loops_sums() && check_rows_loops_publish();
}

static int check_draft_rows_hc(void) {
    enum { E = 5120, HC = 4, MIX = 24, RMAX = 16, ROUNDS = 8 };
    ds4_gpu_tensor *block = upload(NULL, (size_t)RMAX * E * 4), *res = upload(NULL, (size_t)RMAX * HC * E * 4);
    ds4_gpu_tensor *split = upload(NULL, RMAX * MIX * 4), *hc[2], *x[2];
    for (int k = 0; k < 2; k++)
        CHECK((hc[k] = upload(NULL, (size_t)RMAX * HC * E * 4)) != NULL && (x[k] = upload(NULL, (size_t)RMAX * E * 4)) != NULL);
    float *h = malloc((size_t)RMAX * HC * E * 4), sp[RMAX * MIX];
    CHECK(block && res && split && h);
    uint64_t p_expand = 0, p_sum = 0, values = 0;
    for (uint32_t n = 2; n <= RMAX; n++)
        for (uint32_t round = 0; round < ROUNDS; round++) {
            for (uint32_t i = 0; i < n * E; i++) h[i] = bf16(random_value() * 0.3f);
            CHECK(ds4_gpu_tensor_write(block, 0, h, (uint64_t)n * E * 4));
            for (uint32_t i = 0; i < n * HC * E; i++) h[i] = bf16(random_value() * (round & 1 ? 2.0f : 0.4f));
            for (uint32_t i = 0; i < n * MIX; i++) {
                const uint32_t k = i % MIX;
                sp[i] = k < HC ? random_value() * 0.5f + 0.5f
                               : k < 2 * HC ? random_value() + 1.0f : random_value() * 0.5f + 0.5f;
            }
            CHECK(ds4_gpu_tensor_write(res, 0, h, (uint64_t)n * HC * E * 4) &&
                  ds4_gpu_tensor_write(split, 0, sp, (uint64_t)n * MIX * 4));
            for (int k = 0; k < 2; k++)
                CHECK(ds4_gpu_tensor_fill_f32(hc[k], NAN, RMAX * HC * E) && ds4_gpu_tensor_fill_f32(x[k], NAN, RMAX * E));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *bv = rl_row(block, r, E), *rv = rl_row(res, r, HC * E), *sv = rl_row(split, r, MIX);
                ds4_gpu_tensor *ov = rl_row(hc[0], r, HC * E), *xv = rl_row(x[0], r, E);
                CHECK(bv && rv && sv && ov && xv);
                CHECK(RL_ROUNDED(ds4_gpu_hc_expand_split_tensor(ov, bv, rv, sv, E, HC), ov, HC * E));
                CHECK(ds4_gpu_hc_weighted_sum_tensor(xv, rv, sv, E, HC) &&
                      ds4_gpu_core_quantize(xv, E, 1, DS4_GPU_ACT_BF16));
                ds4_gpu_tensor *v[] = {bv, rv, sv, ov, xv};
                for (int a = 0; a < 5; a++) ds4_gpu_tensor_free(v[a]);
            }
            ds4_gpu_tensor *bn = ds4_gpu_tensor_view(block, 0, (uint64_t)n * E * 4);
            ds4_gpu_tensor *rn = ds4_gpu_tensor_view(res, 0, (uint64_t)n * HC * E * 4);
            ds4_gpu_tensor *sn = ds4_gpu_tensor_view(split, 0, (uint64_t)n * MIX * 4);
            ds4_gpu_tensor *on = ds4_gpu_tensor_view(hc[1], 0, (uint64_t)n * HC * E * 4);
            CHECK(bn && rn && sn && on);
            CHECK(RL_ROUNDED(ds4_gpu_hc_expand_split_tensor(on, bn, rn, sn, E, HC), on, n * HC * E));
            CHECK(RL_ROUNDED(ds4_gpu_hc_weighted_sum_rows_tensor(x[1], (uint64_t)E * 4, rn, sn, MIX * 4, E, HC, n),
                             x[1], E * n));
            CHECK(ds4_gpu_end_commands());
            ds4_gpu_tensor *v[] = {bn, rn, sn, on};
            for (int a = 0; a < 4; a++) ds4_gpu_tensor_free(v[a]);
            p_expand += fusion_partings(hc[0], hc[1], RMAX * HC * E);
            p_sum += fusion_partings(x[0], x[1], RMAX * E);
            values += (uint64_t)n * E;
        }
    fprintf(stderr, "V4.1 drafter's rows expand and head sum over 2-%u rows (5120, 4 streams), %u rounds, against a "
                    "rounded expand a row and a weighted sum with its rounding pass a row: the expand %llu of %llu "
                    "values parted, the head sum %llu of %llu\n", RMAX, ROUNDS, (unsigned long long)p_expand,
            (unsigned long long)values * HC, (unsigned long long)p_sum, (unsigned long long)values);
    ds4_gpu_tensor *all[] = {block, res, split, hc[0], hc[1], x[0], x[1]};
    for (int a = 0; a < 7; a++) ds4_gpu_tensor_free(all[a]);
    free(h);
    return !p_expand && !p_sum && values > 0;
}

static int check_draft_rows_routed(bool suspended) {
    enum { E = 24, S = 6, RMAX = 16, RMUST = 8, ROUNDS = 6 };
    const uint32_t K = 5120, F = 2304;
    int ok_all = 1;
    if (suspended) {
        CHECK(ds4_gpu_tp_init(0, 2, NULL, 0, 0, 0, NULL, NULL));
        ds4_gpu_tp_suspend_expert_sharding(1);
    }
    for (int mx = 0; mx < 2; mx++) {
        const uint32_t gt = mx ? 39u : 16u, dt = mx ? 39u : 10u;
        const uint64_t g_row = mx ? K / 32 * 17 : K / 256 * 66, g_exp = (uint64_t)F * g_row;
        const uint64_t d_row = mx ? F / 32 * 17 : F / 256 * 84, d_exp = (uint64_t)K * d_row;
        const uint64_t off_g = 0, off_u = E * g_exp, off_d = 2 * E * g_exp, total = off_d + E * d_exp;
        const uint64_t bytes = (total + getpagesize() - 1) / getpagesize() * getpagesize();
        uint8_t *model = NULL;
        CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
        uint64_t st = 0x9e3779b97f4a7c15ull + 17u + (uint64_t)mx;
        for (uint64_t i = 0; i + 8 <= bytes; i += 8) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            memcpy(model + i, &st, 8);
        }
        if (mx) {
            for (uint64_t b = 0; b < total / 17; b++) model[b * 17] = (uint8_t)(120 + b % 8);
        } else {
            for (uint64_t b = 0; b < 2 * E * g_exp / 66; b++) { __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 7)); memcpy(model + off_g + b * 66, &d, 2); }
            for (uint64_t b = 0; b < E * d_exp / 84; b++) {
                __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 5)), m = (__fp16)1e-3f;
                memcpy(model + off_d + b * 84 + 80, &d, 2); memcpy(model + off_d + b * 84 + 82, &m, 2);
            }
        }
        CHECK(ds4_gpu_set_model_map(model, bytes));
        ds4_gpu_tensor *x = upload(NULL, (uint64_t)RMAX * K * 4), *sel = upload(NULL, RMAX * S * 4);
        ds4_gpu_tensor *wts = upload(NULL, RMAX * S * 4);
        ds4_gpu_tensor *gate = upload(NULL, (uint64_t)RMAX * S * F * 4), *up = upload(NULL, (uint64_t)RMAX * S * F * 4);
        ds4_gpu_tensor *mid = upload(NULL, (uint64_t)RMAX * S * F * 4), *experts = upload(NULL, (uint64_t)RMAX * S * K * 4);
        ds4_gpu_tensor *out1 = upload(NULL, (uint64_t)RMAX * K * 4), *outr = upload(NULL, (uint64_t)RMAX * K * 4);
        float *h = malloc((size_t)RMAX * K * 4);
        CHECK(x && sel && wts && gate && up && mid && experts && out1 && outr && h);
        uint64_t parted = 0, values = 0;
        uint32_t refused = 0, first_refused = 0;
        for (uint32_t n = 2; n <= RMAX; n++)
            for (uint32_t round = 0; round < ROUNDS; round++) {
                for (uint32_t i = 0; i < n * K; i++) h[i] = bf16(random_value() * 0.4f);
                int32_t ids[RMAX * S]; float w[RMAX * S];
                for (uint32_t r = 0; r < n; r++)
                    for (int i = 0; i < S; i++) {
                        int dup; do { ids[r * S + i] = (int32_t)((uint32_t)(random_value() * 8192 + 40000) % E); dup = 0;
                                      for (int j = 0; j < i; j++) dup |= ids[r * S + j] == ids[r * S + i]; } while (dup);
                        w[r * S + i] = 0.1f + 0.05f * (float)i + 0.01f * (float)r;
                    }
                CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * K * 4) &&
                      ds4_gpu_tensor_write(sel, 0, ids, (uint64_t)n * S * 4) &&
                      ds4_gpu_tensor_write(wts, 0, w, (uint64_t)n * S * 4));
                CHECK(ds4_gpu_tensor_fill_f32(out1, NAN, RMAX * K) && ds4_gpu_tensor_fill_f32(outr, NAN, RMAX * K));
                CHECK(ds4_gpu_begin_commands());
                const int rc = ds4_gpu_routed_moe_rows_tensor(outr, gate, up, mid, experts, model, bytes, off_g,
                    off_u, off_d, gt, dt, g_exp, g_row, d_exp, d_row, K, F, K, sel, wts, E, S, 10.0f, x, NULL,
                    0u, true, n);
                CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                if (!rc) {
                    if (!refused++) first_refused = n;
                    continue;
                }
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t r = 0; r < n; r++) {
                    ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * K * 4, (uint64_t)K * 4);
                    ds4_gpu_tensor *sr = ds4_gpu_tensor_view(sel, (uint64_t)r * S * 4, (uint64_t)S * 4);
                    ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wts, (uint64_t)r * S * 4, (uint64_t)S * 4);
                    ds4_gpu_tensor *orr = ds4_gpu_tensor_view(out1, (uint64_t)r * K * 4, (uint64_t)K * 4);
                    CHECK(xr && sr && wr && orr &&
                          ds4_gpu_routed_moe_one_tensor(orr, gate, up, mid, experts, model, bytes, off_g, off_u, off_d,
                              gt, dt, g_exp, g_row, d_exp, d_row, K, F, K, sr, wr, E, S, 10.0f, xr, NULL, 0u, true));
                    ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(sr); ds4_gpu_tensor_free(wr);
                    ds4_gpu_tensor_free(orr);
                }
                CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                parted += fusion_partings(out1, outr, RMAX * K);
                values += (uint64_t)n * K;
            }
        fprintf(stderr, "V4.1 drafter's routed experts%s%s, the rows form against a one-row call a row, 2-%u rows, "
                        "%u rounds: %llu of %llu values parted", mx ? " (MXFP4)" : " (IQ2_XXS, Q2_K down)",
                suspended ? ", a tensor leader's sharding suspended" : "", RMAX, ROUNDS,
                (unsigned long long)parted, (unsigned long long)values);
        if (refused) fprintf(stderr, ", the rows form refused from %u rows (%u calls)", first_refused, refused);
        fprintf(stderr, "\n");
        ok_all &= parted == 0 && values > 0 && (!refused || first_refused > RMUST);
        ds4_gpu_tensor *all[] = {x, sel, wts, gate, up, mid, experts, out1, outr};
        for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
        free(h); free(model);
    }
    if (suspended) {
        ds4_gpu_tp_suspend_expert_sharding(0);
        ds4_gpu_tp_shutdown();
    }
    return ok_all;
}

static int check_draft_attn_rows(void) {
    enum { H = 64, D = 512, WMAX = 4096, RMAX = 8, FORMS = 2 };
    static const struct { uint32_t cap, base, start; } cases[] = {
        {128, 64, 0}, {128, 64, 100}, {128, 128, 77}, {4096, 1024, 3500}, {4096, 2048, 100}, {4096, 4096, 3000},
    };
    static const char *const forms[FORMS] = {
        "a copy of the keys a row (the default)", "one copy of the keys for the rows (DS4_V41_DRAFT_ATTN_KEYS=shared)",
    };
    const uint64_t bytes = (uint64_t)getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    float *sinks = model;
    for (int h = 0; h < H; h++) sinks[h] = random_value() * 0.5f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *ring = upload(NULL, (uint64_t)WMAX * D * 4), *block = upload(NULL, (uint64_t)RMAX * D * 4);
    ds4_gpu_tensor *q = upload(NULL, (uint64_t)RMAX * H * D * 4), *h1 = upload(NULL, (uint64_t)RMAX * H * D * 4);
    ds4_gpu_tensor *hr[FORMS] = {upload(NULL, (uint64_t)RMAX * H * D * 4), upload(NULL, (uint64_t)RMAX * H * D * 4)};
    float *hbuf = malloc((size_t)WMAX * D * 4);
    CHECK(ring && block && q && h1 && hr[0] && hr[1] && hbuf);
    uint64_t values[FORMS] = {0}, parted[FORMS][RMAX + 1] = {{0}};
    int refused[FORMS] = {0};
    uint32_t ran = 0, wrapped = 0, aligned = 0;
    for (unsigned ic = 0; ic < sizeof(cases) / sizeof(*cases); ic++) {
        const uint32_t cap = cases[ic].cap, start = cases[ic].start;
        for (uint32_t i = 0; i < cap * D; i++) hbuf[i] = random_value() * 0.25f;
        CHECK(ds4_gpu_tensor_write(ring, 0, hbuf, (uint64_t)cap * D * 4));
        for (uint32_t n = 2; n <= RMAX; n++)
        for (unsigned a = 0; a < 3; a++) {
            const uint32_t n_ctx = a == 0 ? cases[ic].base - n : a == 1 ? cases[ic].base - n - 3u : cases[ic].base;
            for (uint32_t i = 0; i < n * D; i++) hbuf[i] = random_value() * 0.25f;
            CHECK(ds4_gpu_tensor_write(block, 0, hbuf, (uint64_t)n * D * 4));
            for (uint32_t i = 0; i < n * H * D; i++) hbuf[i] = random_value() * 0.5f;
            CHECK(ds4_gpu_tensor_write(q, 0, hbuf, (uint64_t)n * H * D * 4));
            CHECK(ds4_gpu_tensor_fill_f32(h1, NAN, n * H * D) && ds4_gpu_tensor_fill_f32(hr[0], INFINITY, n * H * D) &&
                  ds4_gpu_tensor_fill_f32(hr[1], INFINITY, n * H * D));
            CHECK(ds4_gpu_begin_commands());
            for (uint32_t r = 0; r < n; r++) {
                ds4_gpu_tensor *qr = ds4_gpu_tensor_view(q, (uint64_t)r * H * D * 4, (uint64_t)H * D * 4);
                ds4_gpu_tensor *hv = ds4_gpu_tensor_view(h1, (uint64_t)r * H * D * 4, (uint64_t)H * D * 4);
                CHECK(qr && hv && ds4_gpu_attention_decode_heads_tensor(hv, model, bytes, 0, qr, ring, n_ctx, cap,
                          start, block, 0, n, NULL, 0, H, D));
                ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
                ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(hv);
            }
            int rc[FORMS];
            for (unsigned f = 0; f < FORMS; f++)
                rc[f] = ds4_gpu_attention_decode_heads_span_rows_tensor(hr[f], model, bytes, 0, q, ring, n_ctx, cap,
                            start, block, H, D, n, f == 1);
            CHECK(ds4_gpu_end_commands());
            for (unsigned f = 0; f < FORMS; f++) {
                if (rc[f] != 1) { refused[f]++; continue; }
                parted[f][n] += fusion_partings(h1, hr[f], n * H * D);
                values[f] += (uint64_t)n * H * D;
            }
            ran++;
            wrapped += start + n_ctx > cap;
            aligned += (n_ctx + n) % 32u == 0;
        }
    }
    uint64_t total[FORMS] = {0};
    for (unsigned f = 0; f < FORMS; f++) {
        for (uint32_t n = 2; n <= RMAX; n++) total[f] += parted[f][n];
        fprintf(stderr, "V4.1 drafter's attention as rows dispatches, %s, against a call a row (64 heads x 512, "
                        "blocks of 2-%u rows, rings of 128 and 4096, %u cases, %u with the ring span wrapped, %u with "
                        "the keys at a multiple of 32): %llu of %llu values parted (by block size 2-%u:",
                forms[f], RMAX, ran, wrapped, aligned, (unsigned long long)total[f], (unsigned long long)values[f],
                RMAX);
        for (uint32_t n = 2; n <= RMAX; n++) fprintf(stderr, " %llu", (unsigned long long)parted[f][n]);
        fprintf(stderr, "), %d calls refused\n", refused[f]);
    }
    ds4_gpu_tensor *all[] = {ring, block, q, h1, hr[0], hr[1]};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(hbuf); free(model);
    return total[0] == 0 && refused[0] == 0 && values[0] > 0;
}

static int check_draft_rows(void) {
    return check_draft_rows_hc() && check_draft_rows_routed(false) && check_draft_rows_routed(true) &&
        check_draft_attn_rows();
}

static int check_overlapped_commit(void) {
    enum { N = 1 << 22 };
    float *x0 = malloc(N * 4), *x1 = malloc(N * 4), *x2 = malloc(N * 4), *y = malloc(N * 4);
    CHECK(x0 && x1 && x2 && y);
    for (uint32_t i = 0; i < N; i++) {
        x0[i] = random_value(); x1[i] = random_value(); x2[i] = random_value(); y[i] = random_value();
    }
    ds4_gpu_tensor *x = upload(x0, N * 4), *yt = upload(y, N * 4);
    ds4_gpu_tensor *c = upload(NULL, N * 4), *d = upload(NULL, N * 4), *e = upload(NULL, N * 4);
    CHECK(x && yt && c && d && e);

    CHECK(ds4_gpu_begin_commands() && ds4_gpu_add_tensor(c, x, yt, N) && ds4_gpu_end_commands_overlapped());
    CHECK(!ds4_gpu_commands_active());
    CHECK(ds4_gpu_tensor_write(x, 0, x1, N * 4));
    CHECK(overlapped_sums_equal("a host write after the commit waits for the batch", c, x0, y, N, false));

    CHECK(ds4_gpu_begin_commands() && ds4_gpu_add_tensor(c, x, yt, N) &&
          ds4_gpu_tensor_write_queued(x, 0, x2, N * 4) && ds4_gpu_add_tensor(d, x, yt, N) &&
          ds4_gpu_end_commands_overlapped());
    CHECK(ds4_gpu_begin_commands() && ds4_gpu_add_tensor(e, x, yt, N) && ds4_gpu_end_commands_overlapped());
    CHECK(overlapped_sums_equal("the batch before the last is complete when the last is committed",
                                d, x2, y, N, true));
    CHECK(overlapped_sums_equal("a queued write lands between the dispatches around it", c, x1, y, N, false));
    CHECK(overlapped_sums_equal("the queued write's bytes", d, x2, y, N, false));
    CHECK(overlapped_sums_equal("the next batch reads the queued write", e, x2, y, N, false));
    CHECK(ds4_gpu_wait_committed());

    ds4_gpu_tensor *all[] = {x, yt, c, d, e};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(x0); free(x1); free(x2); free(y);
    fprintf(stderr, "overlapped commit: host writes wait for the batch in flight, one batch in flight at a time, "
                    "queued writes in order: PASS\n");
    return 1;
}

#define ROWS_ROUNDED(call, t, n) \
    (ds4_gpu_core_store_bf16_begin(), (call) ? \
        (ds4_gpu_core_store_bf16_end() || ds4_gpu_core_quantize((t), (n), 1, DS4_GPU_ACT_BF16)) : \
        (ds4_gpu_core_store_bf16_end(), 0))

static int check_router_shared_rows(void) {
    enum { K = 5120, NE = 384, FF = 2304, U = 6, RMAX = 8, ROUNDS = 75, CALLS = 20, REPS = 5 };
    typedef struct { uint16_t d; int8_t qs[32]; } q8_block;
    const uint64_t q8_b = (uint64_t)K / 32 * FF * sizeof(q8_block);
    const uint64_t off_gate = 0, off_up = q8_b, off_bias = 2 * q8_b;
    uint64_t bytes = off_bias + NE * 4;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    CHECK(posix_memalign(&model, getpagesize(), bytes) == 0);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    q8_block *w = model;
    for (uint64_t i = 0; i < 2 * q8_b / sizeof(q8_block); i++) {
        w[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) w[i].qs[j] = (int8_t)((int)(random_value() * 8192) % 127);
    }
    float *bias = (float *)((char *)model + off_bias);
    for (int e = 0; e < NE; e++) bias[e] = (e % 5) * 0.0625f - 0.125f;
    CHECK(ds4_gpu_set_model_map(model, bytes));
    uint16_t *h16 = malloc((size_t)K * NE * 2);
    float *h = malloc((size_t)RMAX * K * 4);
    CHECK(h16 && h);
    for (uint64_t i = 0; i < (uint64_t)K * NE; i++) {
        const float v = random_value() * 0.004f;
        uint32_t u; memcpy(&u, &v, 4); h16[i] = (uint16_t)(u >> 16);
    }
    ds4_gpu_tensor *w16 = upload(h16, (size_t)K * NE * 2), *x = upload(NULL, (size_t)RMAX * K * 4);
    ds4_gpu_tensor *gate = upload(NULL, (size_t)RMAX * FF * 4), *up = upload(NULL, (size_t)RMAX * FF * 4);
    ds4_gpu_tensor *md[2] = {upload(NULL, (size_t)RMAX * FF * 4), upload(NULL, (size_t)RMAX * FF * 4)};
    ds4_gpu_tensor *lg = upload(NULL, RMAX * NE * 4), *pr = upload(NULL, RMAX * NE * 4);
    ds4_gpu_tensor *id = upload(NULL, RMAX * U * 4), *wt = upload(NULL, RMAX * U * 4);
    CHECK(w16 && x && gate && up && md[0] && md[1] && lg && pr && id && wt);
#define TODAY_ROUTE(n) (ds4_gpu_matmul_bf16w_rows_tensor(lg, w16, K, NE, x, (n)) && \
        ds4_gpu_router_select_rows_tensor(id, wt, pr, model, bytes, off_bias, true, NE, U, 1.5f, lg, (n)))
#define TODAY_MID(n, c) (ROWS_ROUNDED(ds4_gpu_matmul_q8_0_tensor(gate, model, bytes, off_gate, K, FF, x, (n)), gate, (n) * FF) && \
        ROWS_ROUNDED(ds4_gpu_matmul_q8_0_tensor(up, model, bytes, off_up, K, FF, x, (n)), up, (n) * FF) && \
        ROWS_ROUNDED(ds4_gpu_swiglu_tensor(md[0], gate, up, (n) * FF, (c), 1.0f), md[0], (n) * FF))
#define ONE_MID(n, c) (ds4_gpu_shared_mid_swiglu_q8_0_rbf16_rows_tensor(md[1], model, bytes, off_gate, off_up, K, FF, x, \
        (c), (n)) == 1)
    uint64_t parted = 0, values = 0;
    for (uint32_t n = 1; n <= RMAX; n++)
        for (uint32_t round = 0; round < ROUNDS; round++) {
            const float scale = round % 3 == 0 ? 0.5f : round % 3 == 1 ? 3.0f : 0.02f;
            for (uint32_t i = 0; i < n * K; i++) h[i] = random_value() * scale;
            CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * K * 4));
            CHECK(ds4_gpu_tensor_fill_f32(md[0], NAN, n * FF) && ds4_gpu_tensor_fill_f32(md[1], NAN, n * FF) &&
                  ds4_gpu_tensor_fill_f32(gate, NAN, n * FF) && ds4_gpu_tensor_fill_f32(up, NAN, n * FF));
            CHECK(ds4_gpu_begin_commands());
            CHECK(TODAY_MID(n, 10.0f));
            CHECK(ONE_MID(n, 10.0f));
            CHECK(ds4_gpu_end_commands());
            parted += fusion_partings(md[0], md[1], n * FF);
            values += (uint64_t)n * FF;
        }
    fprintf(stderr, "V4.1 verify rows' shared gate, up and SwiGLU in one dispatch against today's three "
                    "(5120 -> 2304, three roundings), 1-%d rows, %d rounds each: mid %llu of %llu values parted\n",
            RMAX, ROUNDS, (unsigned long long)parted, (unsigned long long)values);
    for (uint32_t i = 0; i < RMAX * K; i++) h[i] = random_value() * 0.5f;
    CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)RMAX * K * 4));
    for (uint32_t n = 2; n <= RMAX; n++) {
        double us[2][2];
        for (int routed = 0; routed < 2; routed++)
            for (int arm = 0; arm < 2; arm++) {
                double best = 1e30;
                for (int rep = 0; rep < REPS; rep++) {
                    const double begin = monotonic_seconds();
                    CHECK(ds4_gpu_begin_commands());
                    for (int call = 0; call < CALLS; call++) {
                        if (routed) CHECK(TODAY_ROUTE(n));
                        if (arm) CHECK(ONE_MID(n, 10.0f));
                        else CHECK(TODAY_MID(n, 10.0f));
                    }
                    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                    const double t = (monotonic_seconds() - begin) * 1e6 / CALLS;
                    if (t < best) best = t;
                }
                us[routed][arm] = best;
            }
        fprintf(stderr, "  %u rows: the shared mid %.1f us in three dispatches, %.1f in one; after the router and "
                        "select %.1f us in five, %.1f in three\n", n, us[0][0], us[0][1], us[1][0], us[1][1]);
    }
#undef ONE_MID
#undef TODAY_MID
#undef TODAY_ROUTE
    ds4_gpu_tensor *all[] = {w16, x, gate, up, md[0], md[1], lg, pr, id, wt};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h16); free(h); free(model);
    return parted == 0;
}

static int check_routed_spair_rows(void) {
    enum { E = 24, S = 6, RMAX = 8, ROUNDS = 16 };
    const uint32_t K = 5120, F = 2304;
    const uint64_t g_row = K / 256 * 66, g_exp = (uint64_t)F * g_row, d_row = F / 256 * 84, d_exp = (uint64_t)K * d_row;
    const uint64_t off_g = 0, off_u = E * g_exp, off_d = 2 * E * g_exp, off_s = off_d + E * d_exp;
    const uint64_t s_bytes = (uint64_t)K * (F / 32) * 34, total = off_s + s_bytes;
    const uint64_t bytes = (total + getpagesize() - 1) / getpagesize() * getpagesize();
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    uint64_t st = 0x2545f4914f6cdd1dull;
    for (uint64_t i = 0; i + 8 <= bytes; i += 8) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        memcpy(model + i, &st, 8);
    }
    for (uint64_t b = 0; b < 2 * E * g_exp / 66; b++) { __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 7)); memcpy(model + off_g + b * 66, &d, 2); }
    for (uint64_t b = 0; b < E * d_exp / 84; b++) {
        __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 5)), m = (__fp16)1e-3f;
        memcpy(model + off_d + b * 84 + 80, &d, 2); memcpy(model + off_d + b * 84 + 82, &m, 2);
    }
    for (uint64_t b = 0; b < s_bytes / 34; b++) { __fp16 d = (__fp16)(1e-3f + 1e-4f * (b % 3)); memcpy(model + off_s + b * 34, &d, 2); }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, (uint64_t)RMAX * K * 4), *sel = upload(NULL, RMAX * S * 4);
    ds4_gpu_tensor *wts = upload(NULL, RMAX * S * 4), *smid = upload(NULL, (uint64_t)RMAX * F * 4);
    ds4_gpu_tensor *gate = upload(NULL, (uint64_t)RMAX * S * F * 4), *up = upload(NULL, (uint64_t)RMAX * S * F * 4);
    ds4_gpu_tensor *mid_a = upload(NULL, (uint64_t)RMAX * S * F * 4), *mid_b = upload(NULL, (uint64_t)RMAX * S * F * 4);
    ds4_gpu_tensor *experts = upload(NULL, (uint64_t)RMAX * S * K * 4), *routed = upload(NULL, (uint64_t)RMAX * K * 4);
    ds4_gpu_tensor *shared_a = upload(NULL, (uint64_t)RMAX * K * 4), *block_a = upload(NULL, (uint64_t)RMAX * K * 4);
    ds4_gpu_tensor *shared_b = upload(NULL, (uint64_t)RMAX * K * 4), *block_b = upload(NULL, (uint64_t)RMAX * K * 4);
    float *h = malloc((size_t)RMAX * K * 4);
    CHECK(x && sel && wts && smid && gate && up && mid_a && mid_b && experts && routed && shared_a && block_a &&
          shared_b && block_b && h);
    setenv("DS4_METAL_TP_ROUTED_ROWS", "1", 1);
#define ROWS(o, m, a, n) ds4_gpu_routed_moe_rows_tensor((o), gate, up, (m), experts, model, bytes, off_g, off_u, off_d, \
        16u, 10u, g_exp, g_row, d_exp, d_row, K, F, K, sel, wts, E, S, 10.0f, x, (a), 3u, true, (n))
    static const uint32_t worlds[][2] = {{1, 0}, {2, 0}, {2, 1}, {3, 0}, {3, 1}, {3, 2}};
    int ok_all = 1;
    for (unsigned wi = 0; wi < sizeof(worlds) / sizeof(*worlds); wi++) {
        const bool tp = worlds[wi][0] > 1;
        if (tp) CHECK(ds4_gpu_tp_init(worlds[wi][1], worlds[wi][0], NULL, 0, 0, 0, NULL, NULL));
        uint64_t parted_shared = 0, parted_block = 0, parted_mid = 0, values = 0;
        for (uint32_t n = 1; n <= RMAX; n++)
            for (uint32_t round = 0; round < ROUNDS; round++) {
                for (uint32_t i = 0; i < n * K; i++) h[i] = random_value() * 0.4f;
                CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * K * 4));
                for (uint32_t i = 0; i < n * F; i++) h[i] = random_value() * 0.5f;
                CHECK(ds4_gpu_tensor_write(smid, 0, h, (uint64_t)n * F * 4));
                int32_t ids[RMAX * S]; float wv[RMAX * S];
                for (uint32_t r = 0; r < n; r++)
                    for (int i = 0; i < S; i++) {
                        int dup; do { ids[r * S + i] = (int32_t)((uint32_t)(random_value() * 8192 + 40000) % E); dup = 0;
                                      for (int j = 0; j < i; j++) dup |= ids[r * S + j] == ids[r * S + i]; } while (dup);
                        wv[r * S + i] = 0.1f + 0.05f * (float)i + 0.01f * (float)r;
                    }
                CHECK(ds4_gpu_tensor_write(sel, 0, ids, (uint64_t)n * S * 4) &&
                      ds4_gpu_tensor_write(wts, 0, wv, (uint64_t)n * S * 4));
                CHECK(ds4_gpu_tensor_fill_f32(shared_a, NAN, n * K) && ds4_gpu_tensor_fill_f32(shared_b, NAN, n * K) &&
                      ds4_gpu_tensor_fill_f32(block_a, NAN, n * K) && ds4_gpu_tensor_fill_f32(block_b, NAN, n * K) &&
                      ds4_gpu_tensor_fill_f32(routed, NAN, n * K) &&
                      ds4_gpu_tensor_fill_f32(mid_a, NAN, n * S * F) && ds4_gpu_tensor_fill_f32(mid_b, NAN, n * S * F));
                CHECK(ds4_gpu_begin_commands());
                CHECK(ROWS_ROUNDED(ds4_gpu_matmul_q8_0_tensor(shared_a, model, bytes, off_s, F, K, smid, n),
                                   shared_a, n * K) && ROWS(routed, mid_a, NULL, n));
                CHECK(tp ? ds4_gpu_add_tensor(block_a, routed, shared_a, n * K) :
                           ROWS_ROUNDED(ds4_gpu_add_tensor(block_a, routed, shared_a, n * K), block_a, n * K));
                CHECK(ds4_gpu_routed_moe_shared_down_q8_0_rows_next(shared_b, model, bytes, off_s, F, K, smid, n));
                if (!tp) ds4_gpu_core_store_bf16_begin();
                const int rc = ROWS(block_b, mid_b, shared_b, n);
                const int rounded = tp || ds4_gpu_core_store_bf16_end();
                if (!rc) fprintf(stderr, "the routed rows pair refused the shared down at %u rows, rank %u of %u\n",
                                 n, worlds[wi][1], worlds[wi][0]);
                CHECK(rc && (rounded || ds4_gpu_core_quantize(block_b, n * K, 1, DS4_GPU_ACT_BF16)));
                CHECK(ds4_gpu_end_commands());
                parted_shared += fusion_partings(shared_a, shared_b, n * K);
                parted_block += fusion_partings(block_a, block_b, n * K);
                parted_mid += fusion_partings(mid_a, mid_b, n * S * F);
                values += (uint64_t)n * K;
            }
        if (tp) ds4_gpu_tp_shutdown();
        fprintf(stderr, "V4.1 verify rows' shared down and add in the routed pair's dispatches against today's, rank %u "
                        "of %u, 1-%d rows, %d rounds each: shared %llu, %s %llu of %llu values parted, mids %llu\n",
                worlds[wi][1], worlds[wi][0], RMAX, ROUNDS, (unsigned long long)parted_shared,
                tp ? "partial" : "block", (unsigned long long)parted_block, (unsigned long long)values,
                (unsigned long long)parted_mid);
        ok_all &= parted_shared == 0 && parted_block == 0 && parted_mid == 0;
    }
#undef ROWS
    ds4_gpu_tensor *all[] = {x, sel, wts, smid, gate, up, mid_a, mid_b, experts, routed, shared_a, block_a, shared_b, block_b};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(model);
    return ok_all;
}

static int time_routed_spair_rows(void) {
    enum { E = 384, S = 6, RMAX = 8, CALLS = 10, REPS = 5, PATTERNS = 3, RANDOM_EXPERTS = 2, ARMS = 5 };
    static const char *const pattern[PATTERNS] = {"same", "disjoint", "random"};
    static const uint32_t counts[ARMS - 1] = {1, 2, 4, 8};
    const uint32_t K = 5120, F = 2304;
    const uint64_t g_row = K / 256 * 66, g_exp = (uint64_t)F * g_row, d_row = F / 256 * 84, d_exp = (uint64_t)K * d_row;
    const uint64_t off_g = 0, off_u = E * g_exp, off_d = 2 * E * g_exp, off_s = off_d + E * d_exp;
    const uint64_t s_bytes = (uint64_t)K * (F / 32) * 34, total = off_s + s_bytes;
    const uint64_t bytes = (total + getpagesize() - 1) / getpagesize() * getpagesize();
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, getpagesize(), bytes) == 0);
    uint64_t st = 0x2545f4914f6cdd1dull;
    for (uint64_t i = 0; i + 8 <= bytes; i += 8) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        memcpy(model + i, &st, 8);
    }
    for (uint64_t b = 0; b < 2 * E * g_exp / 66; b++) { __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 7)); memcpy(model + off_g + b * 66, &d, 2); }
    for (uint64_t b = 0; b < E * d_exp / 84; b++) {
        __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 5)), m = (__fp16)1e-3f;
        memcpy(model + off_d + b * 84 + 80, &d, 2); memcpy(model + off_d + b * 84 + 82, &m, 2);
    }
    for (uint64_t b = 0; b < s_bytes / 34; b++) { __fp16 d = (__fp16)(1e-3f + 1e-4f * (b % 3)); memcpy(model + off_s + b * 34, &d, 2); }
    CHECK(ds4_gpu_set_model_map(model, bytes));
    ds4_gpu_tensor *x = upload(NULL, (uint64_t)RMAX * K * 4), *smid = upload(NULL, (uint64_t)RMAX * F * 4);
    ds4_gpu_tensor *sel = upload(NULL, CALLS * RMAX * S * 4), *wts = upload(NULL, CALLS * RMAX * S * 4);
    ds4_gpu_tensor *gate = upload(NULL, (uint64_t)RMAX * S * F * 4), *up = upload(NULL, (uint64_t)RMAX * S * F * 4);
    ds4_gpu_tensor *mid = upload(NULL, (uint64_t)RMAX * S * F * 4), *experts = upload(NULL, (uint64_t)RMAX * S * K * 4);
    ds4_gpu_tensor *shared = upload(NULL, (uint64_t)RMAX * K * 4), *block = upload(NULL, (uint64_t)RMAX * K * 4);
    float *h = malloc((size_t)RMAX * K * 4);
    CHECK(x && smid && sel && wts && gate && up && mid && experts && shared && block && h);
    for (uint32_t i = 0; i < RMAX * K; i++) h[i] = random_value() * 0.4f;
    CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)RMAX * K * 4));
    for (uint32_t i = 0; i < RMAX * F; i++) h[i] = random_value() * 0.5f;
    CHECK(ds4_gpu_tensor_write(smid, 0, h, (uint64_t)RMAX * F * 4));
    int32_t draw[RMAX * S], ids[CALLS * RMAX * S];
    float wv[CALLS * RMAX * S];
    for (uint32_t r = 0; r < RMAX; r++)
        for (int i = 0; i < S; i++) {
            int dup; do { draw[r * S + i] = (int32_t)((uint32_t)(random_value() * 8192 + 40000) % E); dup = 0;
                          for (int j = 0; j < i; j++) dup |= draw[r * S + j] == draw[r * S + i]; } while (dup);
        }
    for (uint32_t c = 0; c < CALLS; c++)
        for (uint32_t r = 0; r < RMAX; r++)
            for (int i = 0; i < S; i++) wv[(c * RMAX + r) * S + i] = 0.1f + 0.05f * (float)i + 0.01f * (float)r;
    CHECK(ds4_gpu_tensor_write(wts, 0, wv, sizeof(wv)));
    ds4_gpu_tensor *sel_at[CALLS], *wts_at[CALLS];
    for (uint32_t c = 0; c < CALLS; c++) {
        sel_at[c] = ds4_gpu_tensor_view(sel, (uint64_t)c * RMAX * S * 4, RMAX * S * 4);
        wts_at[c] = ds4_gpu_tensor_view(wts, (uint64_t)c * RMAX * S * 4, RMAX * S * 4);
        CHECK(sel_at[c] && wts_at[c]);
    }
    fprintf(stderr, "V4.1 routed experts (IQ2_XXS gate/up, Q2_K down): one row's %d selected experts occupy %llu bytes "
                    "(gate %llu, up %llu, down %llu an expert; %d experts of %u x %u, the shipped file's shapes, "
                    "synthetic weights); the Q8_0 shared down the pair dispatch carries is %llu bytes a call\n", S,
            (unsigned long long)(S * (2 * g_exp + d_exp)), (unsigned long long)g_exp, (unsigned long long)g_exp,
            (unsigned long long)d_exp, E, K, F, (unsigned long long)s_bytes);
    for (int p = 0; p < PATTERNS; p++) {
        for (uint32_t c = 0; c < CALLS; c++)
            for (uint32_t r = 0; r < RMAX; r++)
                for (int i = 0; i < S; i++) {
                    const int32_t base = p == 0 ? draw[i] : p == 1 ? (int32_t)r * S + i : draw[r * S + i];
                    ids[(c * RMAX + r) * S + i] = (base + (int32_t)c * (E / CALLS)) % E;
                }
        CHECK(ds4_gpu_tensor_write(sel, 0, ids, sizeof(ids)));
        double best[ARMS];
        for (int a = 0; a < ARMS; a++) {
            const bool one_row = a == 0;
            const uint32_t n = one_row ? 1u : counts[a - 1];
            best[a] = 1e30;
            for (int rep = 0; rep < REPS; rep++) {
                const double t0 = monotonic_seconds();
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t c = 0; c < CALLS; c++) {
                    CHECK(one_row ? ds4_gpu_routed_moe_shared_down_q8_0_next(shared, model, bytes, off_s, F, K, smid) :
                          ds4_gpu_routed_moe_shared_down_q8_0_rows_next(shared, model, bytes, off_s, F, K, smid, n));
                    ds4_gpu_core_store_bf16_begin();
                    const int rc = one_row ?
                        ds4_gpu_routed_moe_one_tensor(block, gate, up, mid, experts, model, bytes, off_g, off_u, off_d,
                            16u, 10u, g_exp, g_row, d_exp, d_row, K, F, K, sel_at[c], wts_at[c], E, S, 10.0f, x,
                            shared, 3u, true) :
                        ds4_gpu_routed_moe_rows_tensor(block, gate, up, mid, experts, model, bytes, off_g, off_u, off_d,
                            16u, 10u, g_exp, g_row, d_exp, d_row, K, F, K, sel_at[c], wts_at[c], E, S, 10.0f, x,
                            shared, 3u, true, n);
                    const int rounded = ds4_gpu_core_store_bf16_end();
                    CHECK(rc && (rounded || ds4_gpu_core_quantize(block, n * K, 1, DS4_GPU_ACT_BF16)));
                }
                CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                const double us = (monotonic_seconds() - t0) * 1e6 / CALLS;
                if (us < best[a]) best[a] = us;
            }
        }
        for (int a = 1; a < ARMS; a++) {
            const uint32_t n = counts[a - 1];
            fprintf(stderr, "V4.1 routed experts (IQ2_XXS gate/up, Q2_K down), %u %s, %s experts", n,
                    n == 1u ? "row" : "rows", pattern[p]);
            if (p == RANDOM_EXPERTS) {
                bool seen[E] = {false};
                uint32_t distinct = 0;
                for (uint32_t i = 0; i < n * S; i++) {
                    distinct += !seen[draw[i]];
                    seen[draw[i]] = true;
                }
                fprintf(stderr, " (%u distinct of %u)", distinct, n * S);
            }
            fprintf(stderr, ": %.1f us a layer (one row %.1f)\n", best[a], best[0]);
        }
    }
    for (uint32_t c = 0; c < CALLS; c++) {
        ds4_gpu_tensor_free(sel_at[c]);
        ds4_gpu_tensor_free(wts_at[c]);
    }
    ds4_gpu_tensor *all[] = {x, smid, sel, wts, gate, up, mid, experts, shared, block};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(model);
    return 1;
}

static int check_dfly2_kernels(void) {
#ifndef __APPLE__
    return 1;
#else
    enum { H = 64, D = 512, CAP = 128, COMP_ROWS = 700, ATTENDED = 512, ROWS = 6, MAX_SLOTS = 16 };
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t off_sinks = 0;
    const uint64_t off_ac_sinks = off_sinks + H * sizeof(float);
    const uint64_t off_block_sink = off_ac_sinks + H * sizeof(float);
    const uint64_t off_rel_bias = off_block_sink + H * sizeof(float);
    const uint64_t off_gate_bias = off_rel_bias + (uint64_t)H * MAX_SLOTS * sizeof(float);
    const uint64_t mbytes = ((off_gate_bias + (uint64_t)H * MAX_SLOTS * sizeof(float)) + page - 1u) / page * page;
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, (size_t)page, (size_t)mbytes) == 0);
    memset(model, 0, (size_t)mbytes);
    float *sinks = (float *)(model + off_sinks);
    float *ac_sinks = (float *)(model + off_ac_sinks);
    float *block_sink = (float *)(model + off_block_sink);
    float *rel_bias = (float *)(model + off_rel_bias);
    float *gate_bias = (float *)(model + off_gate_bias);
    for (int h = 0; h < H; h++) {
        sinks[h] = random_value() * 1.5f - 0.5f;
        ac_sinks[h] = random_value() * 1.5f - 0.5f;
        block_sink[h] = random_value() * 1.5f - 0.5f;
        for (int s = 0; s < MAX_SLOTS; s++) {
            rel_bias[h * MAX_SLOTS + s] = random_value() * 0.4f;
            gate_bias[h * MAX_SLOTS + s] = random_value() * 0.6f;
        }
    }
    CHECK(ds4_gpu_set_model_map(model, mbytes));

    float *q = malloc((size_t)ROWS * H * D * sizeof(float));
    float *raw = malloc((size_t)CAP * D * sizeof(float));
    float *comp = malloc((size_t)COMP_ROWS * D * sizeof(float));
    float *blk = malloc((size_t)ROWS * D * sizeof(float));
    int32_t *ids = malloc((size_t)ATTENDED * sizeof(int32_t));
    float *got = malloc((size_t)ROWS * H * D * sizeof(float));
    float *got_ep = malloc((size_t)ROWS * H * D * sizeof(float));
    float *ref_ep = malloc((size_t)ROWS * H * D * sizeof(float));
    uint16_t *ctx_f16 = malloc((size_t)(CAP + ATTENDED) * D * sizeof(uint16_t));
    CHECK(q && raw && comp && blk && ids && got && got_ep && ref_ep && ctx_f16);
    for (size_t i = 0; i < (size_t)ROWS * H * D; i++) q[i] = random_value() * 0.5f;
    for (size_t i = 0; i < (size_t)CAP * D; i++) raw[i] = random_value() * 0.5f;
    for (size_t i = 0; i < (size_t)COMP_ROWS * D; i++) comp[i] = random_value() * 0.5f;
    for (size_t i = 0; i < (size_t)ROWS * D; i++) blk[i] = random_value() * 0.5f;
    for (int i = 0; i < ATTENDED; i++) ids[i] = (i * 37 + 11) % COMP_ROWS;

    ds4_gpu_tensor *qt = upload(q, (size_t)ROWS * H * D * sizeof(float));
    ds4_gpu_tensor *rawt = upload(raw, (size_t)CAP * D * sizeof(float));
    ds4_gpu_tensor *compt = upload(comp, (size_t)COMP_ROWS * D * sizeof(float));
    ds4_gpu_tensor *comp_pk = upload(NULL, (uint64_t)COMP_ROWS * DS4_GPU_FP4_E4M3_ROW512_BYTES);
    ds4_gpu_tensor *comp_deq = upload(NULL, (size_t)COMP_ROWS * D * sizeof(float));
    ds4_gpu_tensor *blkt = upload(blk, (size_t)ROWS * D * sizeof(float));
    ds4_gpu_tensor *idst = upload(ids, (size_t)ATTENDED * sizeof(int32_t));
    ds4_gpu_tensor *headst = upload(NULL, (size_t)ROWS * H * D * sizeof(float));
    ds4_gpu_tensor *headsep = upload(NULL, (size_t)ROWS * H * D * sizeof(float));
    ds4_gpu_tensor *ctxt = upload(NULL, (size_t)(CAP + ATTENDED) * D * sizeof(uint16_t));
    CHECK(qt && rawt && compt && comp_pk && comp_deq && blkt && idst && headst && headsep && ctxt);
    CHECK(ds4_gpu_core_quantize_pack(compt, D, COMP_ROWS, DS4_GPU_ACT_FP4_E4M3, comp_pk, 0));
    CHECK(ds4_gpu_dsv41_gather_kv(comp_deq, comp_pk, DS4_GPU_COMP_KV_FP4_E4M3, idst, COMP_ROWS, ATTENDED));
    float *comp_pk_sel = malloc((size_t)ATTENDED * D * sizeof(float));
    CHECK(comp_pk_sel && ds4_gpu_tensor_read(comp_deq, 0, comp_pk_sel, (size_t)ATTENDED * D * sizeof(float)));

    const uint32_t raw_start = 97u, pos0 = 4096u;
    double max_attn_err = 0.0, max_ctx_err = 0.0;
    uint64_t ep_parted = 0;
    static const struct { uint32_t n_raw, n_comp, rows; } gather_cases[] = {
        { CAP, ATTENDED, ROWS },
        { 16u, 10u, ROWS },
        { 1u, 0u, ROWS },
    };
    for (unsigned ci = 0; ci < sizeof(gather_cases) / sizeof(gather_cases[0]); ci++) {
        const uint32_t nr = gather_cases[ci].n_raw, nc = gather_cases[ci].n_comp, rws = gather_cases[ci].rows;
        const uint32_t n_ctx = nr + nc, n_tot = n_ctx + rws;
        for (int packed = 0; packed < (ci == 0 ? 2 : 1); packed++) {
            CHECK(ds4_gpu_tensor_fill_f32(headst, NAN, rws * H * D));
            CHECK(ds4_gpu_tensor_fill_f32(ctxt, NAN, ((CAP + ATTENDED) * D) / 2u));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_attention_decode_heads_gather_block_rows_tensor(
                headst, model, mbytes, off_sinks, qt, rawt, nr, CAP, raw_start,
                packed ? comp_pk : compt, packed ? DS4_GPU_COMP_KV_FP4_E4M3 : DS4_GPU_COMP_KV_F32,
                COMP_ROWS, idst, nc, blkt, rws, ctxt, H, D, rws));
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(headst, 0, got, (size_t)rws * H * D * sizeof(float)));
            CHECK(ds4_gpu_tensor_read(ctxt, 0, ctx_f16, (size_t)n_ctx * D * sizeof(uint16_t)));
            for (uint32_t k = 0; k < n_ctx; k++) {
                const float *src = k < nr ? raw + (size_t)((raw_start + k) % CAP) * D :
                    (packed ? comp_pk_sel + (size_t)(k - nr) * D : comp + (size_t)ids[k - nr] * D);
                for (int d = 0; d < D; d++) {
                    const float want = as_half(src[d]);
                    const float have = half_bits_value(ctx_f16[(size_t)k * D + d]);
                    const double err = fabs((double)have - (double)want);
                    max_ctx_err = fmax(max_ctx_err, err);
                    CHECK(isfinite(have) && err == 0.0);
                }
            }
            for (uint32_t r = 0; r < rws; r++) {
                for (uint32_t h = 0; h < H; h += 7u) {
                    const float *qh = q + ((size_t)r * H + h) * D;
                    const float *gh = got + ((size_t)r * H + h) * D;
                    double logits[CAP + ATTENDED + ROWS + 1];
                    for (uint32_t k = 0; k < n_tot; k++) {
                        double dot = 0.0;
                        if (k < n_ctx) {
                            for (int d = 0; d < D; d++)
                                dot += (double)qh[d] * (double)half_bits_value(ctx_f16[(size_t)k * D + d]);
                        } else {
                            const float *kv = blk + (size_t)(k - n_ctx) * D;
                            for (int d = 0; d < D; d++) dot += (double)qh[d] * (double)as_half(kv[d]);
                        }
                        logits[k] = dot / sqrt((double)D);
                    }
                    logits[n_tot] = sinks[h];
                    double mx = -INFINITY, den = 0.0;
                    for (uint32_t k = 0; k <= n_tot; k++) mx = fmax(mx, logits[k]);
                    for (uint32_t k = 0; k <= n_tot; k++) den += exp(logits[k] - mx);
                    for (int d = 0; d < D; d += 19) {
                        double num = 0.0;
                        for (uint32_t k = 0; k < n_tot; k++) {
                            const double v = k < n_ctx ? (double)half_bits_value(ctx_f16[(size_t)k * D + d]) :
                                (double)as_half(blk[(size_t)(k - n_ctx) * D + d]);
                            num += exp(logits[k] - mx) * v;
                        }
                        const double ref = num / den;
                        const double err = fabs((double)gh[d] - ref);
                        max_attn_err = fmax(max_attn_err, err);
                        CHECK(isfinite(gh[d]) && err < 2e-3 * (1.0 + fabs(ref)));
                    }
                }
            }
            if (ci == 0) {
                CHECK(ds4_gpu_tensor_fill_f32(headsep, NAN, ROWS * H * D));
                CHECK(ds4_gpu_begin_commands());
                CHECK(ds4_gpu_dsv41_reduce_heads_back_rows(D, H, pos0, ROWS, true));
                CHECK(ds4_gpu_attention_decode_heads_gather_block_rows_tensor(
                    headsep, model, mbytes, off_sinks, qt, rawt, CAP, CAP, raw_start,
                    packed ? comp_pk : compt, packed ? DS4_GPU_COMP_KV_FP4_E4M3 : DS4_GPU_COMP_KV_F32,
                    COMP_ROWS, idst, ATTENDED, blkt, ROWS, NULL, H, D, ROWS));
                CHECK(ds4_gpu_attention_decode_reduce_epilogue_used());
                ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
                CHECK(ds4_gpu_core_quantize(headst, ROWS * H * D, 1, DS4_GPU_ACT_BF16));
                CHECK(ds4_gpu_dsv41_rope(headst, D, H, ROWS, pos0, true, true));
                CHECK(ds4_gpu_end_commands());
                CHECK(ds4_gpu_tensor_read(headsep, 0, got_ep, (size_t)ROWS * H * D * sizeof(float)));
                CHECK(ds4_gpu_tensor_read(headst, 0, ref_ep, (size_t)ROWS * H * D * sizeof(float)));
                for (size_t i = 0; i < (size_t)ROWS * H * D; i++)
                    ep_parted += memcmp(got_ep + i, ref_ep + i, 4) != 0;
            }
        }
    }
    CHECK(ep_parted == 0);
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_attention_decode_heads_gather_block_rows_tensor(
        headst, model, mbytes, off_sinks, qt, rawt, CAP, CAP, raw_start,
        comp_pk, DS4_GPU_COMP_KV_FP4_E4M3, COMP_ROWS, idst, ATTENDED, blkt, ROWS, ctxt, H, D, ROWS));
    CHECK(ds4_gpu_end_commands());
    CHECK(ds4_gpu_tensor_read(ctxt, 0, ctx_f16, (size_t)(CAP + ATTENDED) * D * sizeof(uint16_t)));

    ds4_gpu_tensor *q1t = upload(q, (size_t)H * D * sizeof(float));
    ds4_gpu_tensor *h1t = upload(NULL, (size_t)H * D * sizeof(float));
    ds4_gpu_tensor *gatet = upload(NULL, (size_t)H * sizeof(float));
    ds4_gpu_tensor *ref1t = upload(NULL, (size_t)H * D * sizeof(float));
    CHECK(q1t && h1t && gatet && ref1t);
    float *h1 = malloc((size_t)H * D * sizeof(float));
    float *h1_ref = malloc((size_t)H * D * sizeof(float));
    float *ac_gate = malloc((size_t)H * sizeof(float));
    CHECK(h1 && h1_ref && ac_gate);
    double max_staged_err = 0.0;
    static const uint32_t staged_lens[] = { 2u, 17u, CAP + ATTENDED };
    for (unsigned si = 0; si < sizeof(staged_lens) / sizeof(staged_lens[0]); si++) {
        const uint32_t nk = staged_lens[si];
        CHECK(ds4_gpu_tensor_fill_f32(h1t, NAN, H * D));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_attention_decode_heads_f16_staged_tensor(h1t, model, mbytes, off_ac_sinks, q1t, ctxt,
                                                               nk, H, D));
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(h1t, 0, h1, (size_t)H * D * sizeof(float)));
        for (uint32_t h = 0; h < H; h += 5u) {
            const float *qh = q + (size_t)h * D;
            double logits[CAP + ATTENDED + 1];
            for (uint32_t k = 0; k < nk; k++) {
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += (double)qh[d] * (double)half_bits_value(ctx_f16[(size_t)k * D + d]);
                logits[k] = dot / sqrt((double)D);
            }
            logits[nk] = ac_sinks[h];
            double mx = -INFINITY, den = 0.0;
            for (uint32_t k = 0; k <= nk; k++) mx = fmax(mx, logits[k]);
            for (uint32_t k = 0; k <= nk; k++) den += exp(logits[k] - mx);
            for (int d = 0; d < D; d += 17) {
                double num = 0.0;
                for (uint32_t k = 0; k < nk; k++)
                    num += exp(logits[k] - mx) * (double)half_bits_value(ctx_f16[(size_t)k * D + d]);
                const double ref = num / den;
                const double err = fabs((double)h1[(size_t)h * D + d] - ref);
                max_staged_err = fmax(max_staged_err, err);
                CHECK(isfinite(h1[(size_t)h * D + d]) && err < 2e-3 * (1.0 + fabs(ref)));
            }
        }
    }

    double max_block_err = 0.0;
    static const uint32_t test_poses[] = {4096u, 70000u};
    for (unsigned pi = 0; pi < 2; pi++) {
        for (uint32_t slot = 1; slot < ROWS; slot++) {
            for (int has_ctx = 0; has_ctx < 2; has_ctx++) {
                for (int h = 0; h < H; h++) ac_gate[h] = random_value() * 1.2f;
                CHECK(ds4_gpu_tensor_write(gatet, 0, ac_gate, (size_t)H * sizeof(float)));
                if (has_ctx) CHECK(ds4_gpu_tensor_write(h1t, 0, h1, (size_t)H * D * sizeof(float)));
                else CHECK(ds4_gpu_tensor_fill_f32(h1t, NAN, H * D));
                const uint32_t pos = test_poses[pi] + slot;
                CHECK(ds4_gpu_begin_commands());
                CHECK(ds4_gpu_dsv41_dfly_block_attn_add(h1t, q1t, blkt, gatet, model, mbytes,
                    off_rel_bias, off_block_sink, off_gate_bias, D, H, slot, MAX_SLOTS, pos, has_ctx != 0));
                CHECK(ds4_gpu_end_commands());
                CHECK(ds4_gpu_tensor_read(h1t, 0, got, (size_t)H * D * sizeof(float)));

                for (uint32_t h = 0; h < H; h++) {
                    const float *qh = q + (size_t)h * D;
                    double logits[ROWS + 1];
                    for (uint32_t k = 0; k <= slot; k++) {
                        double dot = 0.0;
                        const float *kv = blk + (size_t)k * D;
                        for (int d = 0; d < D; d++) dot += (double)qh[d] * (double)kv[d];
                        logits[k] = dot / sqrt((double)D) + (double)rel_bias[h * MAX_SLOTS + (slot - k)];
                    }
                    logits[slot + 1u] = block_sink[h];
                    double mx = -INFINITY, den = 0.0;
                    for (uint32_t k = 0; k <= slot + 1u; k++) mx = fmax(mx, logits[k]);
                    for (uint32_t k = 0; k <= slot + 1u; k++) den += exp(logits[k] - mx);
                    const double gval = tanh((double)ac_gate[h] + (double)gate_bias[h * MAX_SLOTS + slot]);
                    for (int d = 0; d < D; d++) {
                        double num = 0.0;
                        for (uint32_t k = 0; k <= slot; k++) num += exp(logits[k] - mx) * (double)blk[(size_t)k * D + d];
                        const double v = (has_ctx ? (double)h1[(size_t)h * D + d] : 0.0) + (num / den) * gval;
                        h1_ref[(size_t)h * D + d] = bf16((float)v);
                    }
                }
                CHECK(ds4_gpu_tensor_write(ref1t, 0, h1_ref, (size_t)H * D * sizeof(float)));
                CHECK(ds4_gpu_begin_commands());
                CHECK(ds4_gpu_dsv41_rope(ref1t, D, H, 1, pos, true, true));
                CHECK(ds4_gpu_end_commands());
                CHECK(ds4_gpu_tensor_read(ref1t, 0, h1_ref, (size_t)H * D * sizeof(float)));
                for (size_t i = 0; i < (size_t)H * D; i++) {
                    const double err = fabs((double)got[i] - (double)h1_ref[i]);
                    max_block_err = fmax(max_block_err, err);
                    CHECK(isfinite(got[i]) && err < 2e-2 * (1.0 + fabs(h1_ref[i])));
                }
            }
        }
    }

    enum { NE = 128, USED = 3, K = 5120, FF = 2304 };
    const uint64_t g_row = K / 32 * 17, g_exp = (uint64_t)FF * g_row;
    const uint64_t d_row = FF / 32 * 17, d_exp = (uint64_t)K * d_row;
    const uint64_t off_g = 0, off_u = NE * g_exp, off_d = 2u * NE * g_exp, total_moe = off_d + NE * d_exp;
    const uint64_t moe_bytes = (total_moe + page - 1u) / page * page;
    uint8_t *moe_model = NULL;
    CHECK(posix_memalign((void **)&moe_model, (size_t)page, (size_t)moe_bytes) == 0);
    uint64_t st = 0x517cc1b727220a95ull;
    for (uint64_t i = 0; i + 8 <= moe_bytes; i += 8) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        memcpy(moe_model + i, &st, 8);
    }
    for (uint64_t b = 0; b < total_moe / 17u; b++) moe_model[b * 17u] = (uint8_t)(120 + b % 8);
    CHECK(ds4_gpu_set_model_map(moe_model, moe_bytes));
    ds4_gpu_tensor *mx = upload(NULL, (uint64_t)ROWS * K * 4);
    ds4_gpu_tensor *msel = upload(NULL, (uint64_t)ROWS * USED * 4);
    ds4_gpu_tensor *mwts = upload(NULL, (uint64_t)ROWS * USED * 4);
    ds4_gpu_tensor *mgate = upload(NULL, (uint64_t)ROWS * USED * FF * 4);
    ds4_gpu_tensor *mup = upload(NULL, (uint64_t)ROWS * USED * FF * 4);
    ds4_gpu_tensor *mmid = upload(NULL, (uint64_t)ROWS * USED * FF * 4);
    ds4_gpu_tensor *mexp = upload(NULL, (uint64_t)ROWS * USED * K * 4);
    ds4_gpu_tensor *mout1 = upload(NULL, (uint64_t)ROWS * K * 4);
    ds4_gpu_tensor *moutb = upload(NULL, (uint64_t)ROWS * K * 4);
    float *mh = malloc((size_t)ROWS * K * 4);
    float *mo1 = malloc((size_t)ROWS * K * 4), *mob = malloc((size_t)ROWS * K * 4);
    CHECK(mx && msel && mwts && mgate && mup && mmid && mexp && mout1 && moutb && mh && mo1 && mob);
    for (uint32_t i = 0; i < ROWS * K; i++) mh[i] = random_value() * 0.4f;
    int32_t mids[ROWS * USED];
    float mw[ROWS * USED];
    for (uint32_t r = 0; r < ROWS; r++) {
        for (int i = 0; i < USED; i++) {
            mids[r * USED + i] = (int32_t)((r * 19u + (uint32_t)i * 37u + 5u) % NE);
            mw[r * USED + i] = 0.25f + 0.15f * (float)i + 0.02f * (float)r;
        }
    }
    CHECK(ds4_gpu_tensor_write(mx, 0, mh, (uint64_t)ROWS * K * 4) &&
          ds4_gpu_tensor_write(msel, 0, mids, sizeof(mids)) &&
          ds4_gpu_tensor_write(mwts, 0, mw, sizeof(mw)));
    double max_moe_err = 0.0;
    for (uint32_t nr = 2u; nr <= ROWS; nr++) {
        CHECK(ds4_gpu_tensor_fill_f32(mout1, NAN, nr * K) && ds4_gpu_tensor_fill_f32(moutb, NAN, nr * K));
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < nr; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(mx, (uint64_t)r * K * 4, (uint64_t)K * 4);
            ds4_gpu_tensor *sr = ds4_gpu_tensor_view(msel, (uint64_t)r * USED * 4, (uint64_t)USED * 4);
            ds4_gpu_tensor *wr = ds4_gpu_tensor_view(mwts, (uint64_t)r * USED * 4, (uint64_t)USED * 4);
            ds4_gpu_tensor *orv = ds4_gpu_tensor_view(mout1, (uint64_t)r * K * 4, (uint64_t)K * 4);
            CHECK(xr && sr && wr && orv && ds4_gpu_routed_moe_one_tensor(orv, mgate, mup, mmid, mexp,
                moe_model, moe_bytes, off_g, off_u, off_d, 39u, 39u, g_exp, g_row, d_exp, d_row,
                K, FF, K, sr, wr, NE, USED, 10.0f, xr, NULL, 0u, true));
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(sr); ds4_gpu_tensor_free(wr); ds4_gpu_tensor_free(orv);
        }
        bool mid_f16 = false;
        CHECK(ds4_gpu_routed_moe_batch_tensor(moutb, mgate, mup, mmid, mexp, moe_model, moe_bytes,
            off_g, off_u, off_d, 39u, 39u, g_exp, g_row, d_exp, d_row, K, FF, K, msel, mwts,
            NE, USED, 10.0f, mx, 0u, nr, &mid_f16, true));
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(mout1, 0, mo1, (size_t)nr * K * 4) &&
              ds4_gpu_tensor_read(moutb, 0, mob, (size_t)nr * K * 4));
        for (uint32_t i = 0; i < nr * K; i++) {
            const double err = fabs((double)mo1[i] - (double)mob[i]);
            max_moe_err = fmax(max_moe_err, err);
            CHECK(isfinite(mob[i]) && err < 1e-4 * (1.0 + fabs(mo1[i])));
        }
    }
    double max_prob_err = 0.0;
    {
        static const uint32_t vocabs[] = { 1u, 31u, 4096u, 65550u, 129280u };
        const uint32_t vmax = 129280u;
        float *logits_buf = malloc((size_t)vmax * sizeof(float));
        CHECK(logits_buf != NULL);
        ds4_gpu_tensor *lt = ds4_gpu_tensor_alloc((uint64_t)vmax * sizeof(float));
        ds4_gpu_tensor *pt = ds4_gpu_tensor_alloc(((uint64_t)vmax + 4095u) / 4096u * 16u);
        ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(int32_t));
        ds4_gpu_tensor *pr = ds4_gpu_tensor_alloc(sizeof(float));
        CHECK(lt && pt && it && pr);
        for (size_t vi = 0; vi < sizeof(vocabs) / sizeof(vocabs[0]); vi++) {
            const uint32_t nv = vocabs[vi];
            for (int mode = 0; mode < 3; mode++) {
                for (uint32_t i = 0; i < nv; i++) {
                    logits_buf[i] = mode == 1 ? -120.0f - 0.5f * (float)(i % 13u)
                                  : (random_value() - 0.5f) * 4.0f;
                }
                if (mode == 0 && nv > 10u) {
                    logits_buf[nv / 3u] = 14.0f;
                    logits_buf[nv - 2u] = NAN;
                } else if (mode == 2 && nv > 4u) {
                    logits_buf[3u] = 9.5f;
                    logits_buf[nv - 1u] = 9.5f;
                }
                const int32_t poison_i = -999999;
                const float poison_p = -7.0f;
                CHECK(ds4_gpu_tensor_write(lt, 0, logits_buf, (uint64_t)nv * sizeof(float)));
                CHECK(ds4_gpu_tensor_fill_f32(pt, NAN, ((nv + 4095u) / 4096u) * 4u));
                CHECK(ds4_gpu_tensor_write(it, 0, &poison_i, sizeof(poison_i)));
                CHECK(ds4_gpu_tensor_write(pr, 0, &poison_p, sizeof(poison_p)));
                CHECK(ds4_gpu_begin_commands());
                CHECK(ds4_gpu_core_argmax_prob_tensor(it, pr, pt, lt, nv));
                CHECK(ds4_gpu_end_commands());
                int32_t got_idx = -1;
                float got_prob = -1.0f;
                CHECK(ds4_gpu_tensor_read(it, 0, &got_idx, sizeof(got_idx)));
                CHECK(ds4_gpu_tensor_read(pr, 0, &got_prob, sizeof(got_prob)));
                double ref_m = -INFINITY;
                uint32_t ref_idx = 0u;
                for (uint32_t i = 0; i < nv; i++) {
                    if (!isfinite(logits_buf[i])) continue;
                    if ((double)logits_buf[i] > ref_m) {
                        ref_m = (double)logits_buf[i];
                        ref_idx = i;
                    }
                }
                double ref_s = 0.0;
                for (uint32_t i = 0; i < nv; i++) {
                    if (!isfinite(logits_buf[i])) continue;
                    ref_s += exp((double)logits_buf[i] - ref_m);
                }
                const double ref_p = ref_s > 0.0 ? 1.0 / ref_s : 0.0;
                const double err = fabs((double)got_prob - ref_p);
                max_prob_err = fmax(max_prob_err, err);
                CHECK(got_idx == (int32_t)ref_idx);
                CHECK(isfinite(got_prob) && err < 1e-5 * (1.0 + ref_p));
            }
        }
        ds4_gpu_tensor_free(lt); ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(pr);
        free(logits_buf);
    }
    {
        enum { IN_D = 128, OUT_D = 64 };
        const uint64_t w_bytes = (uint64_t)OUT_D * (IN_D / 32u) * 18u;
        uint8_t *w_raw = malloc(w_bytes);
        float *x_raw = malloc(IN_D * sizeof(float));
        float *y_ref = malloc(OUT_D * sizeof(float));
        float *y_got = malloc(OUT_D * sizeof(float));
        CHECK(w_raw && x_raw && y_ref && y_got);
        for (uint64_t i = 0; i < w_bytes; i++) w_raw[i] = (uint8_t)((i * 37u + 13u) & 0xffu);
        for (uint32_t b = 0; b < OUT_D * (IN_D / 32u); b++) {
            const uint16_t h = 0x3400u;
            memcpy(w_raw + (size_t)b * 18u, &h, 2u);
        }
        for (int i = 0; i < IN_D; i++) x_raw[i] = random_value();
        ds4_gpu_tensor *wt = upload(w_raw, w_bytes);
        ds4_gpu_tensor *xt = upload(x_raw, IN_D * sizeof(float));
        ds4_gpu_tensor *yt_ref = ds4_gpu_tensor_alloc(OUT_D * sizeof(float));
        ds4_gpu_tensor *yt_got = ds4_gpu_tensor_alloc(OUT_D * sizeof(float));
        ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(16u);
        ds4_gpu_tensor *pt = ds4_gpu_tensor_alloc(sizeof(float));
        ds4_gpu_tensor *flag = ds4_gpu_tensor_view(st, 4u, 4u);
        CHECK(wt && xt && yt_ref && yt_got && st && pt && flag);
        struct { float cum; uint32_t stopped; uint32_t produced; uint32_t pad; } s0 = { 1.0f, 0u, 0u, 0u }, s1 = { 0 };
        CHECK(ds4_gpu_tensor_write(st, 0, &s0, sizeof(s0)));
        CHECK(ds4_gpu_tensor_fill_f32(yt_got, -99.0f, OUT_D));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_core_matvec_q4_0_weights_tensor(yt_ref, wt, IN_D, OUT_D, xt));
        CHECK(ds4_gpu_core_matvec_q4_0_weights_gated_tensor(yt_got, wt, IN_D, OUT_D, xt, flag));
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(yt_ref, 0, y_ref, OUT_D * sizeof(float)));
        CHECK(ds4_gpu_tensor_read(yt_got, 0, y_got, OUT_D * sizeof(float)));
        CHECK(memcmp(y_ref, y_got, OUT_D * sizeof(float)) == 0);
        const float seq[] = { 0.8f, 0.7f, 0.4f, 0.99f };
        for (size_t i = 0; i < sizeof(seq) / sizeof(seq[0]); i++) {
            CHECK(ds4_gpu_tensor_write(pt, 0, &seq[i], sizeof(float)));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_core_conf_update_tensor(st, pt, 0.30f, 0.30f));
            CHECK(ds4_gpu_end_commands());
        }
        CHECK(ds4_gpu_tensor_read(st, 0, &s1, sizeof(s1)));
        CHECK(s1.stopped == 1u && s1.produced == 2u && fabs((double)s1.cum - 0.8 * 0.7 * 0.4) < 1e-5);
        CHECK(ds4_gpu_tensor_write(st, 0, &s0, sizeof(s0)));
        for (size_t i = 0; i < sizeof(seq) / sizeof(seq[0]); i++) {
            CHECK(ds4_gpu_tensor_write(pt, 0, &seq[i], sizeof(float)));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_core_conf_update_tensor(st, pt, 0.55f, 0.15f));
            CHECK(ds4_gpu_end_commands());
        }
        CHECK(ds4_gpu_tensor_read(st, 0, &s1, sizeof(s1)));
        CHECK(s1.stopped == 1u && s1.produced == 3u && fabs((double)s1.cum - 0.8 * 0.7 * 0.4) < 1e-5);
        const float first_keep[] = { 0.40f, 0.99f };
        CHECK(ds4_gpu_tensor_write(st, 0, &s0, sizeof(s0)));
        for (size_t i = 0; i < 2u; i++) {
            CHECK(ds4_gpu_tensor_write(pt, 0, &first_keep[i], sizeof(float)));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_core_conf_update_tensor(st, pt, 0.55f, 0.15f));
            CHECK(ds4_gpu_end_commands());
        }
        CHECK(ds4_gpu_tensor_read(st, 0, &s1, sizeof(s1)));
        CHECK(s1.stopped == 1u && s1.produced == 1u && fabs((double)s1.cum - 0.40) < 1e-5);
        const float first_drop[] = { 0.10f, 0.99f };
        CHECK(ds4_gpu_tensor_write(st, 0, &s0, sizeof(s0)));
        for (size_t i = 0; i < 2u; i++) {
            CHECK(ds4_gpu_tensor_write(pt, 0, &first_drop[i], sizeof(float)));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_core_conf_update_tensor(st, pt, 0.55f, 0.15f));
            CHECK(ds4_gpu_end_commands());
        }
        CHECK(ds4_gpu_tensor_read(st, 0, &s1, sizeof(s1)));
        CHECK(s1.stopped == 1u && s1.produced == 0u && fabs((double)s1.cum - 0.10) < 1e-5);
        CHECK(ds4_gpu_tensor_fill_f32(yt_got, -123.5f, OUT_D));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_core_matvec_q4_0_weights_gated_tensor(yt_got, wt, IN_D, OUT_D, xt, flag));
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(yt_got, 0, y_got, OUT_D * sizeof(float)));
        for (int i = 0; i < OUT_D; i++) CHECK(y_got[i] == -123.5f);
        ds4_gpu_tensor *wt2 = upload(w_raw, w_bytes);
        ds4_gpu_tensor *yg = ds4_gpu_tensor_alloc(OUT_D * sizeof(float));
        ds4_gpu_tensor *yu = ds4_gpu_tensor_alloc(OUT_D * sizeof(float));
        ds4_gpu_tensor *ysw = ds4_gpu_tensor_alloc(OUT_D * sizeof(float));
        ds4_gpu_tensor *ymid = ds4_gpu_tensor_alloc(OUT_D * sizeof(float));
        ds4_gpu_tensor *yp0 = ds4_gpu_tensor_alloc(OUT_D * sizeof(float));
        ds4_gpu_tensor *yp1 = ds4_gpu_tensor_alloc(OUT_D * sizeof(float));
        ds4_gpu_tensor *xgrp = ds4_gpu_tensor_alloc(2u * IN_D * sizeof(float));
        ds4_gpu_tensor *wgrp = ds4_gpu_tensor_alloc(2u * w_bytes);
        ds4_gpu_tensor *ygrp = ds4_gpu_tensor_alloc(2u * OUT_D * sizeof(float));
        CHECK(wt2 && yg && yu && ysw && ymid && yp0 && yp1 && xgrp && wgrp && ygrp);
        CHECK(ds4_gpu_tensor_write(st, 0, &s0, sizeof(s0)));
        CHECK(ds4_gpu_tensor_write(xgrp, 0, x_raw, IN_D * sizeof(float)));
        CHECK(ds4_gpu_tensor_write(xgrp, IN_D * sizeof(float), x_raw, IN_D * sizeof(float)));
        CHECK(ds4_gpu_tensor_write(wgrp, 0, w_raw, w_bytes));
        CHECK(ds4_gpu_tensor_write(wgrp, w_bytes, w_raw, w_bytes));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_core_matvec_q4_0_weights_tensor(yg, wt, IN_D, OUT_D, xt));
        CHECK(ds4_gpu_core_matvec_q4_0_weights_tensor(yu, wt2, IN_D, OUT_D, xt));
        CHECK(ds4_gpu_swiglu_tensor(ysw, yg, yu, OUT_D, 0.0f, 1.0f));
        CHECK(ds4_gpu_core_matvec_q4_0_swiglu_gated_tensor(ymid, wt, wt2, IN_D, OUT_D, xt, flag));
        CHECK(ds4_gpu_core_matvec_q4_0_pair_gated_tensor(yp0, yp1, wt, wt2, IN_D, OUT_D, OUT_D, xt, flag));
        CHECK(ds4_gpu_core_matvec_q4_0_grouped_gated_tensor(ygrp, wgrp, IN_D, OUT_D, 2u, xgrp, flag));
        CHECK(ds4_gpu_end_commands());
        float *g0 = malloc(OUT_D * sizeof(float)), *g1 = malloc(OUT_D * sizeof(float));
        float *g2 = malloc(2u * OUT_D * sizeof(float));
        CHECK(g0 && g1 && g2);
        CHECK(ds4_gpu_tensor_read(ysw, 0, g0, OUT_D * sizeof(float)));
        CHECK(ds4_gpu_tensor_read(ymid, 0, g1, OUT_D * sizeof(float)));
        for (int i = 0; i < OUT_D; i++) CHECK(fabsf(g0[i] - g1[i]) < 1e-5f * (1.0f + fabsf(g0[i])));
        CHECK(ds4_gpu_tensor_read(yp0, 0, g0, OUT_D * sizeof(float)));
        CHECK(ds4_gpu_tensor_read(yp1, 0, g1, OUT_D * sizeof(float)));
        CHECK(memcmp(y_ref, g0, OUT_D * sizeof(float)) == 0 && memcmp(y_ref, g1, OUT_D * sizeof(float)) == 0);
        CHECK(ds4_gpu_tensor_read(ygrp, 0, g2, 2u * OUT_D * sizeof(float)));
        CHECK(memcmp(y_ref, g2, OUT_D * sizeof(float)) == 0 && memcmp(y_ref, g2 + OUT_D, OUT_D * sizeof(float)) == 0);
        CHECK(ds4_gpu_tensor_write(st, 0, &s1, sizeof(s1)));
        CHECK(ds4_gpu_tensor_fill_f32(ymid, -77.0f, OUT_D));
        CHECK(ds4_gpu_tensor_fill_f32(yp0, -77.0f, OUT_D));
        CHECK(ds4_gpu_tensor_fill_f32(ygrp, -77.0f, 2u * OUT_D));
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_core_matvec_q4_0_swiglu_gated_tensor(ymid, wt, wt2, IN_D, OUT_D, xt, flag));
        CHECK(ds4_gpu_core_matvec_q4_0_pair_gated_tensor(yp0, yp1, wt, wt2, IN_D, OUT_D, OUT_D, xt, flag));
        CHECK(ds4_gpu_core_matvec_q4_0_grouped_gated_tensor(ygrp, wgrp, IN_D, OUT_D, 2u, xgrp, flag));
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(ymid, 0, g0, OUT_D * sizeof(float)));
        CHECK(ds4_gpu_tensor_read(yp0, 0, g1, OUT_D * sizeof(float)));
        CHECK(ds4_gpu_tensor_read(ygrp, 0, g2, 2u * OUT_D * sizeof(float)));
        for (int i = 0; i < OUT_D; i++) CHECK(g0[i] == -77.0f && g1[i] == -77.0f && g2[i] == -77.0f && g2[OUT_D + i] == -77.0f);
        {
            enum { NV = 4099 };
            float *lb = malloc(NV * sizeof(float));
            CHECK(lb);
            for (uint32_t i = 0; i < NV; i++) lb[i] = (random_value() - 0.5f) * 3.0f;
            lb[137] = 11.25f;
            ds4_gpu_tensor *lt = upload(lb, NV * sizeof(float));
            ds4_gpu_tensor *tmp = ds4_gpu_tensor_alloc(((NV + 4095u) / 4096u) * 16u);
            ds4_gpu_tensor *i0 = ds4_gpu_tensor_alloc(sizeof(int32_t));
            ds4_gpu_tensor *p0 = ds4_gpu_tensor_alloc(sizeof(float));
            ds4_gpu_tensor *i1 = ds4_gpu_tensor_alloc(sizeof(int32_t));
            ds4_gpu_tensor *p1 = ds4_gpu_tensor_alloc(sizeof(float));
            CHECK(lt && tmp && i0 && p0 && i1 && p1);
            CHECK(ds4_gpu_tensor_write(st, 0, &s0, sizeof(s0)));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_core_argmax_prob_tensor(i0, p0, tmp, lt, NV));
            CHECK(ds4_gpu_core_argmax_prob_gated_tensor(i1, p1, tmp, lt, NV, flag));
            CHECK(ds4_gpu_end_commands());
            int32_t a0 = -1, a1 = -2;
            float b0 = -1.0f, b1 = -2.0f;
            CHECK(ds4_gpu_tensor_read(i0, 0, &a0, sizeof(a0)) && ds4_gpu_tensor_read(i1, 0, &a1, sizeof(a1)));
            CHECK(ds4_gpu_tensor_read(p0, 0, &b0, sizeof(b0)) && ds4_gpu_tensor_read(p1, 0, &b1, sizeof(b1)));
            CHECK(a0 == 137 && a1 == a0 && memcmp(&b0, &b1, sizeof(float)) == 0);
            const int32_t pi = -88888;
            const float pp = -33.5f;
            CHECK(ds4_gpu_tensor_write(st, 0, &s1, sizeof(s1)));
            CHECK(ds4_gpu_tensor_write(i1, 0, &pi, sizeof(pi)) && ds4_gpu_tensor_write(p1, 0, &pp, sizeof(pp)));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_core_argmax_prob_gated_tensor(i1, p1, tmp, lt, NV, flag));
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(i1, 0, &a1, sizeof(a1)) && ds4_gpu_tensor_read(p1, 0, &b1, sizeof(b1)));
            CHECK(a1 == pi && b1 == pp);
            ds4_gpu_tensor_free(p1); ds4_gpu_tensor_free(i1); ds4_gpu_tensor_free(p0);
            ds4_gpu_tensor_free(i0); ds4_gpu_tensor_free(tmp); ds4_gpu_tensor_free(lt);
            free(lb);
        }
        {
            const uint32_t nh = H, d = D, max_slots = MAX_SLOTS;
            CHECK(ds4_gpu_set_model_map(model, mbytes));
            ds4_gpu_tensor *hg = ds4_gpu_tensor_alloc((uint64_t)nh * d * sizeof(float));
            CHECK(hg);
            CHECK(ds4_gpu_tensor_write(st, 0, &s0, sizeof(s0)));
            CHECK(ds4_gpu_tensor_write(h1t, 0, h1, (uint64_t)nh * d * sizeof(float)));
            CHECK(ds4_gpu_tensor_write(hg, 0, h1, (uint64_t)nh * d * sizeof(float)));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_dsv41_dfly_block_attn_add(h1t, q1t, blkt, gatet, model, mbytes,
                      off_rel_bias, off_block_sink, off_gate_bias, d, nh, 2u, max_slots, 4098u, true));
            CHECK(ds4_gpu_dsv41_dfly_block_attn_add_gated(hg, q1t, blkt, gatet, model, mbytes,
                      off_rel_bias, off_block_sink, off_gate_bias, d, nh, 2u, max_slots, 4098u, true, flag));
            CHECK(ds4_gpu_end_commands());
            float *ha = malloc((size_t)nh * d * sizeof(float));
            float *hb = malloc((size_t)nh * d * sizeof(float));
            CHECK(ha && hb);
            CHECK(ds4_gpu_tensor_read(h1t, 0, ha, (uint64_t)nh * d * sizeof(float)));
            CHECK(ds4_gpu_tensor_read(hg, 0, hb, (uint64_t)nh * d * sizeof(float)));
            CHECK(memcmp(ha, hb, (size_t)nh * d * sizeof(float)) == 0);
            CHECK(ds4_gpu_tensor_write(st, 0, &s1, sizeof(s1)));
            CHECK(ds4_gpu_tensor_fill_f32(hg, -61.25f, (uint64_t)nh * d));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ds4_gpu_dsv41_dfly_block_attn_add_gated(hg, q1t, blkt, gatet, model, mbytes,
                      off_rel_bias, off_block_sink, off_gate_bias, d, nh, 2u, max_slots, 4098u, true, flag));
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(hg, 0, hb, (uint64_t)nh * d * sizeof(float)));
            for (uint32_t i = 0; i < nh * d; i++) CHECK(hb[i] == -61.25f);
            free(hb); free(ha);
            ds4_gpu_tensor_free(hg);
        }
        free(g0); free(g1); free(g2);
        ds4_gpu_tensor_free(ygrp); ds4_gpu_tensor_free(wgrp); ds4_gpu_tensor_free(xgrp);
        ds4_gpu_tensor_free(yp1); ds4_gpu_tensor_free(yp0); ds4_gpu_tensor_free(ymid);
        ds4_gpu_tensor_free(ysw); ds4_gpu_tensor_free(yu); ds4_gpu_tensor_free(yg); ds4_gpu_tensor_free(wt2);
        ds4_gpu_tensor_free(flag); ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(st);
        ds4_gpu_tensor_free(yt_got); ds4_gpu_tensor_free(yt_ref); ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(wt);
        free(w_raw); free(x_raw); free(y_ref); free(y_got);
    }
    fprintf(stderr, "V4.1 DFly2 kernels (gather+block attn max=%g ctx=%g ep_parted=%llu, staged=%g, "
                    "block_attn_add=%g, mxfp4 top3 6-row moe=%g, argmax_prob=%g): PASS\n",
            max_attn_err, max_ctx_err, (unsigned long long)ep_parted, max_staged_err, max_block_err, max_moe_err,
            max_prob_err);
    ds4_gpu_tensor *tlist[] = {
        qt, rawt, compt, comp_pk, comp_deq, blkt, idst, headst, headsep, ctxt,
        q1t, h1t, gatet, ref1t, mx, msel, mwts, mgate, mup, mmid, mexp, mout1, moutb,
    };
    for (size_t i = 0; i < sizeof(tlist) / sizeof(tlist[0]); i++) ds4_gpu_tensor_free(tlist[i]);
    free(q); free(raw); free(comp); free(comp_pk_sel); free(blk); free(ids);
    free(got); free(got_ep); free(ref_ep); free(ctx_f16); free(h1); free(h1_ref); free(ac_gate);
    free(mh); free(mo1); free(mob); free(model); free(moe_model);
    return 1;
#endif
}

typedef struct {
    float val;
    int32_t id;
} upstream_topk_item;

static uint32_t upstream_topk_key_cpu(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return 0u;
    if ((u & 0x7fffffffu) == 0u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static int upstream_topk_cmp(const void *ap, const void *bp) {
    const upstream_topk_item *a = ap, *b = bp;
    const uint32_t ka = upstream_topk_key_cpu(a->val), kb = upstream_topk_key_cpu(b->val);
    if (ka != kb) return ka > kb ? -1 : 1;
    return (a->id > b->id) - (a->id < b->id);
}

static int check_upstream_ports(void) {
#ifndef __APPLE__
    return 1;
#else
    enum { MAX_COMP = 32773 };
    upstream_topk_item *items = malloc((size_t)MAX_COMP * sizeof(*items));
    float *row_buf = malloc((size_t)2 * MAX_COMP * sizeof(float));
    int32_t *got_ids = malloc((size_t)2 * 1024u * sizeof(int32_t));
    CHECK(items && row_buf && got_ids);
    ds4_gpu_tensor *sel_a = upload(NULL, 2u * 1024u * sizeof(int32_t));
    ds4_gpu_tensor *sc2 = upload(NULL, (size_t)2 * MAX_COMP * sizeof(float));
    CHECK(sel_a && sc2);
    static const uint32_t widths[] = { 16384u, 16391u, MAX_COMP };
    static const uint32_t ks[] = { 512u, 1024u };
    setenv("DS4_METAL_DISABLE_V41_TOPK_SELECT", "1", 1);
    CHECK(!ds4_gpu_core_indexer_topk_select_tensor(sel_a, sc2, 16384u, 1u, 512u));
    setenv("DS4_METAL_DISABLE_V41_TOPK_SELECT", "0", 1);
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
        const uint32_t w = widths[wi];
        for (size_t ki = 0; ki < sizeof(ks) / sizeof(*ks); ki++) {
            const uint32_t k = ks[ki];
            const uint32_t nr = ki == 0 ? 2u : 1u;
            for (uint32_t r = 0; r < nr; r++) {
                for (uint32_t i = 0; i < w; i++) {
                    if (i % 19u == 0u) row_buf[(size_t)r * w + i] = -INFINITY;
                    else if (i % 37u == 0u) row_buf[(size_t)r * w + i] = (i & 1u) ? -0.0f : 0.0f;
                    else if (i % 29u == 0u) row_buf[(size_t)r * w + i] = 1.25f;
                    else row_buf[(size_t)r * w + i] = random_value() * 2.0f;
                }
            }
            CHECK(ds4_gpu_tensor_write(sc2, 0, row_buf, (size_t)nr * w * sizeof(float)));
            CHECK(ds4_gpu_core_indexer_topk_select_tensor(sel_a, sc2, w, nr, k));
            CHECK(ds4_gpu_synchronize());
            CHECK(ds4_gpu_tensor_read(sel_a, 0, got_ids, (size_t)nr * k * sizeof(int32_t)));
            for (uint32_t r = 0; r < nr; r++) {
                for (uint32_t i = 0; i < w; i++) {
                    items[i].val = row_buf[(size_t)r * w + i];
                    items[i].id = (int32_t)i;
                }
                qsort(items, w, sizeof(*items), upstream_topk_cmp);
                for (uint32_t i = 0; i < k; i++)
                    CHECK(got_ids[(size_t)r * k + i] == items[i].id);
            }
        }
    }
    {
        const uint32_t tw = 21996u, tk = 512u;
        ds4_gpu_tensor *tsc[3], *tsel[3];
        float *thost[3];
        void *tapes[3];
        for (uint32_t r = 0; r < 3u; r++) {
            thost[r] = malloc((size_t)tw * sizeof(float));
            CHECK(thost[r]);
            for (uint32_t i = 0; i < tw; i++) {
                if ((i + r) % 23u == 0u) thost[r][i] = -INFINITY;
                else if ((i + r) % 31u == 0u) thost[r][i] = (i & 1u) ? -0.0f : 0.0f;
                else if ((i + r) % 17u == 0u) thost[r][i] = 0.75f + (float)r * 0.25f;
                else thost[r][i] = random_value() * 2.0f;
            }
            tsc[r] = upload(thost[r], (size_t)tw * sizeof(float));
            tsel[r] = upload(NULL, (size_t)tk * sizeof(int32_t));
            CHECK(tsc[r] && tsel[r]);
        }
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < 3u; r++) {
            CHECK(ds4_gpu_tape_begin_row(r));
            CHECK(ds4_gpu_core_indexer_topk_select_tensor(tsel[r], tsc[r], tw, 1u, tk));
            tapes[r] = ds4_gpu_tape_end();
            CHECK(tapes[r]);
        }
        CHECK(ds4_gpu_tapes_replay(tapes, 3u));
        CHECK(ds4_gpu_core_indexer_topk_select_tensor(sel_a, tsc[0], tw, 1u, tk));
        CHECK(ds4_gpu_end_commands());
        for (uint32_t r = 0; r < 3u; r++) {
            ds4_gpu_tape_free(tapes[r]);
            CHECK(ds4_gpu_tensor_read(tsel[r], 0, got_ids, (size_t)tk * sizeof(int32_t)));
            for (uint32_t i = 0; i < tw; i++) {
                items[i].val = thost[r][i];
                items[i].id = (int32_t)i;
            }
            qsort(items, tw, sizeof(*items), upstream_topk_cmp);
            for (uint32_t i = 0; i < tk; i++) CHECK(got_ids[i] == items[i].id);
            if (r == 0u) {
                int32_t untaped[512];
                CHECK(ds4_gpu_tensor_read(sel_a, 0, untaped, sizeof(untaped)));
                for (uint32_t i = 0; i < tk; i++) CHECK(untaped[i] == items[i].id);
            }
            ds4_gpu_tensor_free(tsc[r]);
            ds4_gpu_tensor_free(tsel[r]);
            free(thost[r]);
        }
    }
    unsetenv("DS4_METAL_DISABLE_V41_TOPK_SELECT");
    ds4_gpu_tensor_free(sel_a);
    ds4_gpu_tensor_free(sc2);
    free(row_buf); free(got_ids); free(items);
    fprintf(stderr, "V4.1 T2 radix top-k select (sort512 + sort, ties, -0/+0/-inf, row switch, taped replay): PASS\n");
    return 1;
#endif
}

static int check_batch_opt_parity_and_bench(void) {
#ifndef __APPLE__
    return 1;
#else
    enum { E = 384, S = 6, RMAX = 16, BMAX = 8, CALLS = 8, REPS = 4, K = 5120, F = 2304, HC = 4, MIX = 24 };
    const uint64_t g_row = K / 256u * 66u, g_exp = (uint64_t)F * g_row;
    const uint64_t d_row = F / 256u * 84u, d_exp = (uint64_t)K * d_row;
    const uint64_t s_bytes = (uint64_t)K * (F / 32u) * 34u;
    const uint64_t ob_bytes = (uint64_t)K * (8192u / 32u) * 34u;
    const uint64_t head_bytes = (uint64_t)129280u * (K / 32u) * 34u;
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t off_g = 0u;
    const uint64_t off_u = E * g_exp;
    const uint64_t off_d = 2u * E * g_exp;
    const uint64_t off_s = ((off_d + E * d_exp) + page - 1u) & ~(page - 1u);
    const uint64_t off_ob = ((off_s + s_bytes) + page - 1u) & ~(page - 1u);
    const uint64_t off_head = ((off_ob + ob_bytes) + page - 1u) & ~(page - 1u);
    const uint64_t bytes = ((off_head + head_bytes) + page - 1u) & ~(page - 1u);
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, (size_t)page, (size_t)bytes) == 0);
    uint64_t st = UINT64_C(0x2545f4914f6cdd1d);
    for (uint64_t i = 0; i + 8u <= bytes; i += 8u) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        memcpy(model + i, &st, 8);
    }
    for (uint64_t b = 0; b < 2u * E * g_exp / 66u; b++) {
        __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 7u));
        memcpy(model + off_g + b * 66u, &d, 2);
    }
    for (uint64_t b = 0; b < E * d_exp / 84u; b++) {
        __fp16 d = (__fp16)(2e-3f + 1e-4f * (b % 5u)), m = (__fp16)1e-3f;
        memcpy(model + off_d + b * 84u + 80u, &d, 2);
        memcpy(model + off_d + b * 84u + 82u, &m, 2);
    }
    for (uint64_t b = 0; b < s_bytes / 34u; b++) {
        __fp16 d = (__fp16)(1e-3f + 1e-4f * (b % 3u));
        memcpy(model + off_s + b * 34u, &d, 2);
    }
    for (uint64_t b = 0; b < ob_bytes / 34u; b++) {
        __fp16 d = (__fp16)(1e-3f + 1e-4f * (b % 5u));
        memcpy(model + off_ob + b * 34u, &d, 2);
    }
    for (uint64_t b = 0; b < head_bytes / 34u; b++) {
        __fp16 d = (__fp16)(1e-3f + 1e-4f * (b % 3u));
        memcpy(model + off_head + b * 34u, &d, 2);
    }
    CHECK(ds4_gpu_set_model_map(model, bytes));

    ds4_gpu_tensor *x = upload(NULL, (uint64_t)RMAX * K * 4u);
    ds4_gpu_tensor *smid = upload(NULL, (uint64_t)RMAX * F * 4u);
    ds4_gpu_tensor *routed = upload(NULL, (uint64_t)RMAX * K * 4u);
    ds4_gpu_tensor *shared = upload(NULL, (uint64_t)RMAX * K * 4u);
    ds4_gpu_tensor *block = upload(NULL, (uint64_t)RMAX * K * 4u);
    ds4_gpu_tensor *after = upload(NULL, (uint64_t)RMAX * HC * K * 4u);
    ds4_gpu_tensor *split = upload(NULL, (uint64_t)RMAX * MIX * 4u);
    ds4_gpu_tensor *res_a = upload(NULL, (uint64_t)RMAX * HC * K * 4u);
    ds4_gpu_tensor *res_b = upload(NULL, (uint64_t)RMAX * HC * K * 4u);
    ds4_gpu_tensor *gate = upload(NULL, (uint64_t)RMAX * S * F * 4u);
    ds4_gpu_tensor *up = upload(NULL, (uint64_t)RMAX * S * F * 4u);
    ds4_gpu_tensor *mid = upload(NULL, (uint64_t)RMAX * S * F * 4u);
    ds4_gpu_tensor *experts = upload(NULL, (uint64_t)RMAX * S * K * 4u);
    ds4_gpu_tensor *sel = upload(NULL, (uint64_t)CALLS * RMAX * S * 4u);
    ds4_gpu_tensor *wts = upload(NULL, (uint64_t)CALLS * RMAX * S * 4u);
    ds4_gpu_tensor *low = upload(NULL, (uint64_t)BMAX * 8192u * 4u);
    ds4_gpu_tensor *logits = upload(NULL, (uint64_t)BMAX * 129280u * 4u);
    float *h = malloc((size_t)RMAX * HC * K * 4u);
    float *ha = malloc((size_t)RMAX * HC * K * 4u);
    float *hb = malloc((size_t)RMAX * HC * K * 4u);
    CHECK(x && smid && routed && shared && block && after && split && res_a && res_b &&
          gate && up && mid && experts && sel && wts && low && logits && h && ha && hb);

    for (uint64_t i = 0; i < (uint64_t)RMAX * HC * K; i++) h[i] = random_value() * 0.5f;
    CHECK(ds4_gpu_tensor_write(after, 0, h, (uint64_t)RMAX * HC * K * 4u));
    for (uint64_t i = 0; i < (uint64_t)RMAX * K; i++) h[i] = random_value() * 0.4f;
    CHECK(ds4_gpu_tensor_write(x, 0, h, (uint64_t)RMAX * K * 4u));
    CHECK(ds4_gpu_tensor_write(routed, 0, h, (uint64_t)RMAX * K * 4u));
    for (uint64_t i = 0; i < (uint64_t)RMAX * K; i++) h[i] = random_value() * 0.3f;
    CHECK(ds4_gpu_tensor_write(shared, 0, h, (uint64_t)RMAX * K * 4u));
    for (uint64_t i = 0; i < (uint64_t)RMAX * F; i++) h[i] = random_value() * 0.4f;
    CHECK(ds4_gpu_tensor_write(smid, 0, h, (uint64_t)RMAX * F * 4u));
    for (uint64_t i = 0; i < (uint64_t)RMAX * MIX; i++) h[i] = 0.25f + random_value() * 0.15f;
    CHECK(ds4_gpu_tensor_write(split, 0, h, (uint64_t)RMAX * MIX * 4u));
    for (uint64_t i = 0; i < (uint64_t)BMAX * 8192u; i++) h[i] = random_value() * 0.3f;
    CHECK(ds4_gpu_tensor_write(low, 0, h, (uint64_t)BMAX * 8192u * 4u));

    uint64_t expand_partings = 0u;
    static const uint32_t exp_rows[] = {2u, 4u, 8u, 12u, 16u};
    for (size_t ci = 0; ci < sizeof(exp_rows) / sizeof(exp_rows[0]); ci++) {
        const uint32_t n = exp_rows[ci];
        ds4_gpu_tensor *ra = ds4_gpu_tensor_view(res_a, 0, (uint64_t)n * HC * K * 4u);
        ds4_gpu_tensor *rb = ds4_gpu_tensor_view(res_b, 0, (uint64_t)n * HC * K * 4u);
        CHECK(ra && rb);
        CHECK(ds4_gpu_begin_commands());
        CHECK(ROWS_ROUNDED(ds4_gpu_add_tensor(block, routed, shared, n * K), block, n * K));
        CHECK(ROWS_ROUNDED(ds4_gpu_hc_expand_split_tensor(ra, block, after, split, K, HC), ra, n * HC * K));
        ds4_gpu_core_store_bf16_begin();
        CHECK(ds4_gpu_hc_expand_add_split_tensor(rb, routed, shared, after, split, K, HC) &&
              ds4_gpu_core_store_bf16_end());
        CHECK(ds4_gpu_end_commands());
        expand_partings += fusion_partings(ra, rb, n * HC * K);
        ds4_gpu_tensor_free(ra);
        ds4_gpu_tensor_free(rb);
    }
    fprintf(stderr, "V4.1 fused post-FFN add+bf16+hc_expand_split over 2-16 rows: %llu parted\n",
            (unsigned long long)expand_partings);
    CHECK(expand_partings == 0u);

    int32_t draw[RMAX * S], ids[CALLS * RMAX * S];
    float wv[CALLS * RMAX * S];
    for (uint32_t r = 0; r < RMAX; r++)
        for (int i = 0; i < S; i++) {
            int dup;
            do {
                draw[r * S + i] = (int32_t)((uint32_t)(random_value() * 8192 + 40000) % E);
                dup = 0;
                for (int j = 0; j < i; j++) dup |= draw[r * S + j] == draw[r * S + i];
            } while (dup);
        }
    for (uint32_t c = 0; c < CALLS; c++)
        for (uint32_t r = 0; r < RMAX; r++)
            for (int i = 0; i < S; i++) wv[(c * RMAX + r) * S + i] = 0.1f + 0.05f * (float)i + 0.01f * (float)r;
    CHECK(ds4_gpu_tensor_write(wts, 0, wv, sizeof(wv)));
    ds4_gpu_tensor *sel_at[CALLS], *wts_at[CALLS];
    for (uint32_t c = 0; c < CALLS; c++) {
        sel_at[c] = ds4_gpu_tensor_view(sel, (uint64_t)c * RMAX * S * 4u, RMAX * S * 4u);
        wts_at[c] = ds4_gpu_tensor_view(wts, (uint64_t)c * RMAX * S * 4u, RMAX * S * 4u);
        CHECK(sel_at[c] && wts_at[c]);
    }

    for (uint32_t c = 0; c < CALLS; c++)
        for (uint32_t r = 0; r < RMAX; r++)
            for (int i = 0; i < S; i++)
                ids[(c * RMAX + r) * S + i] = (draw[r * S + i] + (int32_t)c * 7) % E;
    CHECK(ds4_gpu_tensor_write(sel, 0, ids, sizeof(ids)));

    static const uint32_t worlds[][2] = {{1u, 0u}, {2u, 0u}, {2u, 1u}};
    static const uint32_t pcounts[] = {2u, 3u, 4u, 6u, 8u, 12u, 16u};
    for (size_t wi = 0; wi < sizeof(worlds) / sizeof(worlds[0]); wi++) {
        const bool tp = worlds[wi][0] > 1u;
        if (tp) CHECK(ds4_gpu_tp_init(worlds[wi][1], worlds[wi][0], NULL, 0, 0, 0, NULL, NULL));
        float max_diff = 0.0f, max_fused_rel = 0.0f, max_sdown_rel = 0.0f;
        double fused_err2 = 0.0, fused_ref2 = 0.0;
        uint32_t sdown_gt1_ulp = 0u;
        for (size_t ci = 0; ci < sizeof(pcounts) / sizeof(pcounts[0]); ci++) {
            const uint32_t n = pcounts[ci];
            CHECK(ds4_gpu_begin_commands());
            if (!tp || n <= 8u) {
                CHECK(ds4_gpu_routed_moe_rows_tensor(block, gate, up, mid, experts, model, bytes, off_g, off_u, off_d,
                    16u, 10u, g_exp, g_row, d_exp, d_row, K, F, K, sel_at[0], wts_at[0], E, S, 10.0f, x, NULL,
                    3u, true, n));
            } else {
                const uint32_t first = n == 9u ? 5u : 8u;
                const uint32_t parts[2] = {first, n - first};
                uint32_t off = 0u;
                for (int c = 0; c < 2; c++) {
                    const uint32_t cn = parts[c];
                    ds4_gpu_tensor *bv = ds4_gpu_tensor_view(block, (uint64_t)off * K * 4u, (uint64_t)cn * K * 4u);
                    ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)off * K * 4u, (uint64_t)cn * K * 4u);
                    ds4_gpu_tensor *sv = ds4_gpu_tensor_view(sel_at[0], (uint64_t)off * S * 4u, (uint64_t)cn * S * 4u);
                    ds4_gpu_tensor *wv = ds4_gpu_tensor_view(wts_at[0], (uint64_t)off * S * 4u, (uint64_t)cn * S * 4u);
                    CHECK(bv && xv && sv && wv &&
                          ds4_gpu_routed_moe_rows_tensor(bv, gate, up, mid, experts, model, bytes, off_g, off_u, off_d,
                              16u, 10u, g_exp, g_row, d_exp, d_row, K, F, K, sv, wv, E, S, 10.0f, xv, NULL,
                              3u, true, cn));
                    ds4_gpu_tensor_free(bv); ds4_gpu_tensor_free(xv);
                    ds4_gpu_tensor_free(sv); ds4_gpu_tensor_free(wv);
                    off += cn;
                }
            }
            CHECK(ds4_gpu_dsv41_moe_tiled(routed, mid, experts, model, bytes, off_g, off_u, off_d,
                K, F, K, sel_at[0], wts_at[0], E, S, 10.0f, 3u, x, n,
                UINT64_MAX, NULL, NULL, NULL, NULL, NULL));
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(block, 0, ha, (uint64_t)n * K * 4u) &&
                  ds4_gpu_tensor_read(routed, 0, hb, (uint64_t)n * K * 4u));
            for (uint64_t i = 0; i < (uint64_t)n * K; i++) {
                CHECK(isfinite(ha[i]) && isfinite(hb[i]));
                const float d = fabsf(ha[i] - hb[i]);
                if (d > max_diff) max_diff = d;
            }
            if (!tp) {
                ds4_gpu_tensor *ra = ds4_gpu_tensor_view(res_a, 0, (uint64_t)n * HC * K * 4u);
                ds4_gpu_tensor *rb = ds4_gpu_tensor_view(res_b, 0, (uint64_t)n * HC * K * 4u);
                CHECK(ra && rb);
                CHECK(ds4_gpu_begin_commands());
                CHECK(ROWS_ROUNDED(ds4_gpu_matmul_q8_0_tensor(shared, model, bytes, off_s, F, K, smid, n),
                                   shared, n * K));
                CHECK(ROWS_ROUNDED(ds4_gpu_add_tensor(block, block, shared, n * K), block, n * K));
                CHECK(ROWS_ROUNDED(ds4_gpu_hc_expand_split_tensor(ra, block, after, split, K, HC), ra, n * HC * K));
                CHECK(ds4_gpu_end_commands());
                CHECK(ds4_gpu_tensor_read(shared, 0, h, (uint64_t)n * K * 4u));
                CHECK(ds4_gpu_begin_commands());
                CHECK(ds4_gpu_dsv41_moe_tiled(routed, mid, experts, model, bytes, off_g, off_u, off_d,
                    K, F, K, sel_at[0], wts_at[0], E, S, 10.0f, 3u, x, n,
                    off_s, smid, shared, after, split, rb));
                CHECK(ds4_gpu_end_commands());
                CHECK(ds4_gpu_tensor_read(shared, 0, hb, (uint64_t)n * K * 4u));
                for (uint64_t i = 0; i < (uint64_t)n * K; i++) {
                    CHECK(isfinite(h[i]) && isfinite(hb[i]));
                    uint32_t ba = 0, bb = 0;
                    memcpy(&ba, &h[i], 4);
                    memcpy(&bb, &hb[i], 4);
                    const uint32_t ulp = ba > bb ? (ba - bb) >> 16 : (bb - ba) >> 16;
                    if (ulp > 1u && fabsf(h[i] - hb[i]) > 1e-4f) sdown_gt1_ulp++;
                    const float rel = fabsf(h[i] - hb[i]) / fmaxf(fabsf(h[i]), 1.0f);
                    if (rel > max_sdown_rel) max_sdown_rel = rel;
                }
                CHECK(ds4_gpu_tensor_read(ra, 0, ha, (uint64_t)n * HC * K * 4u) &&
                      ds4_gpu_tensor_read(rb, 0, hb, (uint64_t)n * HC * K * 4u));
                for (uint64_t i = 0; i < (uint64_t)n * HC * K; i++) {
                    CHECK(isfinite(ha[i]) && isfinite(hb[i]));
                    const double diff = (double)ha[i] - (double)hb[i];
                    fused_err2 += diff * diff;
                    fused_ref2 += (double)ha[i] * (double)ha[i];
                    const float rel = fabsf(ha[i] - hb[i]) / fmaxf(fabsf(ha[i]), 1.0f);
                    if (rel > max_fused_rel) max_fused_rel = rel;
                }
                ds4_gpu_tensor_free(ra);
                ds4_gpu_tensor_free(rb);
            }
        }
        if (tp) {
            int32_t zero_ids[4u * S];
            const int32_t other_e = worlds[wi][1] == 0u ? (int32_t)(E - 1u) : 0;
            for (uint32_t i = 0; i < 4u * S; i++) zero_ids[i] = other_e;
            CHECK(ds4_gpu_tensor_write(sel_at[0], 0, zero_ids, sizeof(zero_ids)));
            CHECK(ds4_gpu_begin_commands());
            CHECK(ROWS_ROUNDED(ds4_gpu_matmul_q8_0_tensor(block, model, bytes, off_s, F, K, smid, 4u),
                               block, 4u * K));
            CHECK(ds4_gpu_dsv41_moe_tiled(routed, mid, experts, model, bytes, off_g, off_u, off_d,
                K, F, K, sel_at[0], wts_at[0], E, S, 10.0f, 3u, x, 4u,
                off_s, smid, shared, NULL, NULL, NULL));
            CHECK(ds4_gpu_end_commands());
            CHECK(ds4_gpu_tensor_read(routed, 0, ha, 4u * K * 4u) &&
                  ds4_gpu_tensor_read(block, 0, h, 4u * K * 4u) &&
                  ds4_gpu_tensor_read(shared, 0, hb, 4u * K * 4u));
            for (uint64_t i = 0; i < 4u * K; i++) {
                uint32_t ba = 0, bb = 0;
                memcpy(&ba, &h[i], 4);
                memcpy(&bb, &hb[i], 4);
                const uint32_t ulp = ba > bb ? (ba - bb) >> 16 : (bb - ba) >> 16;
                CHECK(ha[i] == 0.0f && (ulp <= 1u || fabsf(h[i] - hb[i]) < 1e-4f));
            }
            CHECK(ds4_gpu_tensor_write(sel_at[0], 0, ids, (size_t)RMAX * S * 4u));
            ds4_gpu_tp_shutdown();
        }
        const double fused_rms = fused_ref2 > 0.0 ? sqrt(fused_err2 / fused_ref2) : 0.0;
        fprintf(stderr, "V4.1 dsv41_moe_tiled parity (rank %u/%u): routed_abs=%.6g sdown_rel=%.6g (>1ulp=%u) fused_rms=%.6g max_rel=%.6g\n",
                worlds[wi][1], worlds[wi][0], max_diff, max_sdown_rel, sdown_gt1_ulp, fused_rms, max_fused_rel);
        CHECK(max_diff < 5e-3f && sdown_gt1_ulp == 0u && max_sdown_rel < 1e-2f &&
              fused_rms < 1e-3 && max_fused_rel < 3e-2f);
    }

    static const char *const pnames[] = {"same", "skewed", "random", "disjoint"};
    static const uint32_t bcounts[] = {2u, 4u, 6u, 8u, 12u, 16u};
    for (int p = 0; p < 4; p++) {
        for (uint32_t c = 0; c < CALLS; c++)
            for (uint32_t r = 0; r < RMAX; r++)
                for (int i = 0; i < S; i++) {
                    int32_t base;
                    if (p == 0) base = draw[i];
                    else if (p == 1) base = i < 2 ? draw[i] : (int32_t)(((r * 5u + (uint32_t)i * 7u + 11u) % 44u) + 8u);
                    else if (p == 2) base = draw[r * S + i];
                    else base = (int32_t)r * S + i;
                    ids[(c * RMAX + r) * S + i] = (base + (int32_t)c * (E / CALLS)) % E;
                }
        CHECK(ds4_gpu_tensor_write(sel, 0, ids, sizeof(ids)));
        for (size_t ci = 0; ci < sizeof(bcounts) / sizeof(bcounts[0]); ci++) {
            const uint32_t n = bcounts[ci];
            bool seen[E] = {false};
            uint32_t uniq = 0u;
            for (uint32_t i = 0; i < n * S; i++) {
                const int32_t id = ids[i];
                uniq += !seen[id];
                seen[id] = true;
            }
            ds4_gpu_tensor *ra = ds4_gpu_tensor_view(res_a, 0, (uint64_t)n * HC * K * 4u);
            ds4_gpu_tensor *rb = ds4_gpu_tensor_view(res_b, 0, (uint64_t)n * HC * K * 4u);
            CHECK(ra && rb);
            double best_spair = 1e30, best_tiled = 1e30;
            for (int rep = 0; rep < REPS; rep++) {
                double t0 = monotonic_seconds();
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t c = 0; c < CALLS; c++) {
                    if (n <= 8u) {
                        CHECK(ds4_gpu_routed_moe_shared_down_q8_0_rows_next(shared, model, bytes, off_s, F, K, smid, n));
                        ds4_gpu_core_store_bf16_begin();
                        CHECK(ds4_gpu_routed_moe_rows_tensor(block, gate, up, mid, experts, model, bytes,
                            off_g, off_u, off_d, 16u, 10u, g_exp, g_row, d_exp, d_row, K, F, K,
                            sel_at[c], wts_at[c], E, S, 10.0f, x, shared, 3u, true, n));
                        if (!ds4_gpu_core_store_bf16_end()) CHECK(ds4_gpu_core_quantize(block, K, n, DS4_GPU_ACT_BF16));
                        CHECK(ROWS_ROUNDED(ds4_gpu_hc_expand_split_tensor(ra, block, after, split, K, HC), ra, n * HC * K));
                    } else {
                        CHECK(ROWS_ROUNDED(ds4_gpu_matmul_q8_0_batch_rows_tensor(shared, model, bytes, off_s, F, K, smid, n),
                                           shared, n * K));
                        CHECK(ds4_gpu_routed_moe_rows_tensor(routed, gate, up, mid, experts, model, bytes,
                            off_g, off_u, off_d, 16u, 10u, g_exp, g_row, d_exp, d_row, K, F, K,
                            sel_at[c], wts_at[c], E, S, 10.0f, x, NULL, 3u, true, n));
                        ds4_gpu_core_store_bf16_begin();
                        CHECK(ds4_gpu_hc_expand_add_split_tensor(ra, routed, shared, after, split, K, HC) &&
                              ds4_gpu_core_store_bf16_end());
                    }
                }
                CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                double us = (monotonic_seconds() - t0) * 1e6 / CALLS;
                if (us < best_spair) best_spair = us;

                t0 = monotonic_seconds();
                CHECK(ds4_gpu_begin_commands());
                for (uint32_t c = 0; c < CALLS; c++) {
                    CHECK(ds4_gpu_dsv41_moe_tiled(routed, mid, experts, model, bytes, off_g, off_u, off_d,
                        K, F, K, sel_at[c], wts_at[c], E, S, 10.0f, 3u, x, n,
                        off_s, smid, shared, after, split, rb));
                }
                CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                us = (monotonic_seconds() - t0) * 1e6 / CALLS;
                if (us < best_tiled) best_tiled = us;
            }
            fprintf(stderr, "V4.1 FFN bench B=%u %s (%u/%u uniq): base+exp=%.1f us, dsv41_tiled_fused=%.1f us\n",
                    n, pnames[p], uniq, n * S, best_spair, best_tiled);
            ds4_gpu_tensor_free(ra);
            ds4_gpu_tensor_free(rb);
        }
    }

    static const uint32_t ob_rows[] = {2u, 4u, 6u, 8u};
    for (size_t ci = 0; ci < sizeof(ob_rows) / sizeof(ob_rows[0]); ci++) {
        const uint32_t n = ob_rows[ci];
        ds4_gpu_tensor *ra = ds4_gpu_tensor_view(res_a, 0, (uint64_t)n * HC * K * 4u);
        ds4_gpu_tensor *rb = ds4_gpu_tensor_view(res_b, 0, (uint64_t)n * HC * K * 4u);
        CHECK(ra && rb);
        double best_fused = 1e30, best_rows = 1e30;
        for (int rep = 0; rep < REPS; rep++) {
            double t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < 10; c++)
                CHECK(ds4_gpu_matmul_q8_0_hc_expand_rows_rbf16_tensor(ra, block, model, bytes, off_ob,
                    8192u, K, low, after, split, K, HC, n));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            double us = (monotonic_seconds() - t0) * 1e6 / 10.0;
            if (us < best_fused) best_fused = us;

            t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < 10; c++) {
                CHECK(ROWS_ROUNDED(ds4_gpu_matmul_q8_0_batch_rows_tensor(block, model, bytes, off_ob, 8192u, K, low, n),
                                   block, n * K));
                CHECK(ROWS_ROUNDED(ds4_gpu_hc_expand_split_tensor(rb, block, after, split, K, HC), rb, n * HC * K));
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            us = (monotonic_seconds() - t0) * 1e6 / 10.0;
            if (us < best_rows) best_rows = us;
        }
        fprintf(stderr, "V4.1 attn_output_b (8192->5120) B=%u: fused_hc_tok=%.1f us, batch_rows+exp=%.1f us\n",
                n, best_fused, best_rows);
        ds4_gpu_tensor_free(ra);
        ds4_gpu_tensor_free(rb);
    }

    static const uint32_t head_rows[] = {2u, 4u, 5u, 6u, 7u, 8u};
    for (size_t ci = 0; ci < sizeof(head_rows) / sizeof(head_rows[0]); ci++) {
        const uint32_t n = head_rows[ci];
        double best_legacy = 1e30, best_exact = 1e30;
        for (int rep = 0; rep < REPS; rep++) {
            double t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < 4; c++)
                CHECK(ds4_gpu_matmul_q8_0_tensor(logits, model, bytes, off_head, K, 129280u, x, n));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            double us = (monotonic_seconds() - t0) * 1e6 / 4.0;
            if (us < best_legacy) best_legacy = us;

            t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < 4; c++)
                CHECK(ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(logits, model, bytes, off_head, K, 129280u, x, n));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            us = (monotonic_seconds() - t0) * 1e6 / 4.0;
            if (us < best_exact) best_exact = us;
        }
        fprintf(stderr, "V4.1 LM head (5120->129280) B=%u: legacy=%.1f us, decode_rows_exact=%.1f us\n",
                n, best_legacy, best_exact);
    }

    for (uint32_t c = 0; c < CALLS; c++) {
        ds4_gpu_tensor_free(sel_at[c]);
        ds4_gpu_tensor_free(wts_at[c]);
    }
    ds4_gpu_tensor *all[] = {x, smid, routed, shared, block, after, split, res_a, res_b,
                             gate, up, mid, experts, sel, wts, low, logits};
    for (unsigned i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
    free(h); free(ha); free(hb); free(model);
    return 1;
#endif
}

static int check_nax_mla_decode(void) {
#if !defined(__APPLE__)
    return 1;
#else
    if (!ds4_gpu_dsv41_tensor_ops_available()) {
        fprintf(stderr, "V4.1 NAX MLA decode: skipped (Metal 4 tensor ops unavailable)\n");
        return 1;
    }
    enum { R = 16u, NH = 64u, D = 512u, RAW_CAP = 128u, COMP_ROWS = 1024u, TOPK = 512u };
    const uint64_t page = 16384u;
    const uint64_t model_bytes = page;
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, page, model_bytes) == 0);
    memset(model, 0, model_bytes);
    uint32_t rng = 0x51a7c0deu;
    float *sinks_h = (float *)model;
    for (uint32_t h = 0; h < NH; h++) {
        rng = rng * 1664525u + 1013904223u;
        sinks_h[h] = -0.5f + (float)(rng >> 8) * (1.0f / 16777216.0f);
    }
    CHECK(ds4_gpu_set_model_map(model, model_bytes));

    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc((uint64_t)R * NH * D * sizeof(float));
    ds4_gpu_tensor *out_ref = ds4_gpu_tensor_alloc((uint64_t)R * NH * D * sizeof(float));
    ds4_gpu_tensor *out_nax = ds4_gpu_tensor_alloc((uint64_t)R * NH * D * sizeof(float));
    ds4_gpu_tensor *out_one = ds4_gpu_tensor_alloc((uint64_t)R * NH * D * sizeof(float));
    ds4_gpu_tensor *raw[R], *comp_f32[R], *comp_fp4[R], *ids[R];
    CHECK(q && out_ref && out_nax && out_one);
    float *qh = malloc((size_t)R * NH * D * sizeof(float));
    float *rawh = malloc((size_t)RAW_CAP * D * sizeof(float));
    float *comph = malloc((size_t)COMP_ROWS * D * sizeof(float));
    int32_t *idsh = malloc((size_t)TOPK * sizeof(int32_t));
    float *ref_h = malloc((size_t)R * NH * D * sizeof(float));
    float *got_h = malloc((size_t)R * NH * D * sizeof(float));
    float *one_h = malloc((size_t)R * NH * D * sizeof(float));
    CHECK(qh && rawh && comph && idsh && ref_h && got_h && one_h);
    for (size_t i = 0; i < (size_t)R * NH * D; i++) {
        rng = rng * 1664525u + 1013904223u;
        const float v = ((float)(rng >> 8) * (2.0f / 16777216.0f) - 1.0f) * 0.5f;
        uint32_t u; memcpy(&u, &v, 4); u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; memcpy(&qh[i], &u, 4);
    }
    CHECK(ds4_gpu_tensor_write(q, 0, qh, (uint64_t)R * NH * D * sizeof(float)));
    for (uint32_t r = 0; r < R; r++) {
        raw[r] = ds4_gpu_tensor_alloc((uint64_t)RAW_CAP * D * sizeof(float));
        comp_f32[r] = ds4_gpu_tensor_alloc((uint64_t)COMP_ROWS * D * sizeof(float));
        comp_fp4[r] = ds4_gpu_tensor_alloc((uint64_t)COMP_ROWS * DS4_GPU_FP4_E4M3_ROW512_BYTES);
        ids[r] = ds4_gpu_tensor_alloc((uint64_t)TOPK * sizeof(int32_t));
        CHECK(raw[r] && comp_f32[r] && comp_fp4[r] && ids[r]);
        for (size_t i = 0; i < (size_t)RAW_CAP * D; i++) {
            rng = rng * 1664525u + 1013904223u;
            const float v = ((float)(rng >> 8) * (2.0f / 16777216.0f) - 1.0f) * 0.5f;
            uint32_t u; memcpy(&u, &v, 4); u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; memcpy(&rawh[i], &u, 4);
        }
        for (size_t i = 0; i < (size_t)COMP_ROWS * D; i++) {
            rng = rng * 1664525u + 1013904223u;
            comph[i] = ((float)(rng >> 8) * (2.0f / 16777216.0f) - 1.0f) * 0.5f;
        }
        for (uint32_t k = 0; k < TOPK; k++) idsh[k] = (int32_t)((k * 13u + r * 37u) % COMP_ROWS);
        CHECK(ds4_gpu_tensor_write(raw[r], 0, rawh, (uint64_t)RAW_CAP * D * sizeof(float)) &&
              ds4_gpu_tensor_write(comp_f32[r], 0, comph, (uint64_t)COMP_ROWS * D * sizeof(float)) &&
              ds4_gpu_tensor_write(ids[r], 0, idsh, (uint64_t)TOPK * sizeof(int32_t)));
        CHECK(ds4_gpu_begin_commands() &&
              ds4_gpu_core_quantize_pack(comp_f32[r], D, COMP_ROWS, DS4_GPU_ACT_FP4_E4M3, comp_fp4[r], 0) &&
              ds4_gpu_end_commands());
    }

    {
        const uint32_t mix_n = 4u;
        const uint32_t pos_m[4] = {0u, 15u, 200u, 20001u};
        const uint32_t nraw_m[4] = {1u, 16u, 128u, 128u};
        const uint32_t start_m[4] = {0u, 0u, (201u - 128u) % 128u, (20002u - 128u) % 128u};
        const uint32_t ncomp_m[4] = {0u, 8u, 100u, 512u};
        const uint32_t cr_m[4] = {0u, COMP_ROWS, COMP_ROWS, COMP_ROWS};
        const uint32_t brow_m[4] = {0u, 1u, 2u, 3u};
        ds4_gpu_tensor *ckv_m[4] = {NULL, comp_fp4[1], comp_fp4[2], comp_fp4[3]};
        ds4_gpu_tensor *cid_m[4] = {NULL, ids[1], ids[2], ids[3]};

        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < mix_n; r++) {
            ds4_gpu_tensor *qv = ds4_gpu_tensor_view(q, (uint64_t)r * NH * D * 4u, (uint64_t)NH * D * 4u);
            ds4_gpu_tensor *rv = ds4_gpu_tensor_view(out_ref, (uint64_t)r * NH * D * 4u, (uint64_t)NH * D * 4u);
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(out_one, (uint64_t)r * NH * D * 4u, (uint64_t)NH * D * 4u);
            CHECK(qv && rv && ov);
            CHECK(ds4_gpu_dsv41_reduce_heads_back(D, NH, pos_m[r], true));
            if (ncomp_m[r] > 0u) {
                CHECK(ds4_gpu_attention_decode_heads_gather_tensor(rv, model, model_bytes, 0,
                    qv, raw[r], nraw_m[r], RAW_CAP, start_m[r], ckv_m[r], DS4_GPU_COMP_KV_FP4_E4M3,
                    cr_m[r], cid_m[r], ncomp_m[r], NH, D));
            } else {
                CHECK(ds4_gpu_attention_decode_heads_tensor(rv, model, model_bytes, 0,
                    qv, raw[r], nraw_m[r], RAW_CAP, start_m[r], NULL, 0, 0, NULL, 0, NH, D));
            }
            const bool used = ds4_gpu_attention_decode_reduce_epilogue_used() != 0;
            ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
            if (!used) CHECK(ds4_gpu_dsv41_heads_round_unrope(rv, D, NH, pos_m[r], true));

            ds4_gpu_tensor *r1[1] = {raw[r]}, *c1[1] = {ckv_m[r]}, *i1[1] = {cid_m[r]};
            const uint32_t nr1[1] = {nraw_m[r]}, st1[1] = {start_m[r]}, cr1[1] = {cr_m[r]};
            const uint32_t nc1[1] = {ncomp_m[r]}, br1[1] = {0u}, p1[1] = {pos_m[r]};
            CHECK(ds4_gpu_dsv41_attention_nax_sessions(ov, model, model_bytes, 0, qv,
                r1, nr1, RAW_CAP, st1, c1, DS4_GPU_COMP_KV_FP4_E4M3, cr1, i1, nc1,
                NULL, NULL, br1, p1, NH, 1u, true, true) == 1);
            ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(rv); ds4_gpu_tensor_free(ov);
        }
        CHECK(ds4_gpu_dsv41_attention_nax_sessions(out_nax, model, model_bytes, 0, q,
            raw, nraw_m, RAW_CAP, start_m, ckv_m, DS4_GPU_COMP_KV_FP4_E4M3, cr_m, cid_m, ncomp_m,
            NULL, NULL, brow_m, pos_m, NH, mix_n, true, true) == 1);
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(out_ref, 0, ref_h, (uint64_t)mix_n * NH * D * 4u) &&
              ds4_gpu_tensor_read(out_nax, 0, got_h, (uint64_t)mix_n * NH * D * 4u) &&
              ds4_gpu_tensor_read(out_one, 0, one_h, (uint64_t)mix_n * NH * D * 4u));
        CHECK(memcmp(got_h, one_h, (size_t)mix_n * NH * D * 4u) == 0);
        double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < (size_t)mix_n * NH * D; i++) {
            const double d = fabs((double)got_h[i] - (double)ref_h[i]);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
            ref_sq += (double)ref_h[i] * (double)ref_h[i];
        }
        const double rel_rms = sqrt(sum_sq / (ref_sq + 1e-18));
        fprintf(stderr, "V4.1 NAX MLA mixed-4 parity: solo==batch bit-exact, vs flash_vec rel_rms=%.3e max_abs=%.3e\n",
                rel_rms, max_abs);
        CHECK(rel_rms < 1.5e-3 && max_abs < 5e-3);

        const uint32_t tp_nh = 32u;
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t r = 0; r < 2u; r++) {
            ds4_gpu_tensor *qv = ds4_gpu_tensor_view(q, (uint64_t)r * tp_nh * D * 4u, (uint64_t)tp_nh * D * 4u);
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(out_one, (uint64_t)r * tp_nh * D * 4u, (uint64_t)tp_nh * D * 4u);
            CHECK(qv && ov);
            ds4_gpu_tensor *r1[1] = {raw[r]}, *c1[1] = {comp_f32[r]}, *i1[1] = {ids[r]};
            const uint32_t nr1[1] = {128u}, st1[1] = {r * 7u}, cr1[1] = {COMP_ROWS};
            const uint32_t nc1[1] = {512u}, br1[1] = {0u}, p1[1] = {2000u + r};
            CHECK(ds4_gpu_dsv41_attention_nax_sessions(ov, model, model_bytes, 32u * sizeof(float), qv,
                r1, nr1, RAW_CAP, st1, c1, DS4_GPU_COMP_KV_F32, cr1, i1, nc1,
                NULL, NULL, br1, p1, tp_nh, 1u, false, false) == 1);
            ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(ov);
        }
        const uint32_t nr2[2] = {128u, 128u}, st2[2] = {0u, 7u}, cr2[2] = {COMP_ROWS, COMP_ROWS};
        const uint32_t nc2[2] = {512u, 512u}, br2[2] = {0u, 1u}, p2[2] = {2000u, 2001u};
        CHECK(ds4_gpu_dsv41_attention_nax_sessions(out_nax, model, model_bytes, 32u * sizeof(float), q,
            raw, nr2, RAW_CAP, st2, comp_f32, DS4_GPU_COMP_KV_F32, cr2, ids, nc2,
            NULL, NULL, br2, p2, tp_nh, 2u, false, false) == 1);
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(out_nax, 0, got_h, (uint64_t)2u * tp_nh * D * 4u) &&
              ds4_gpu_tensor_read(out_one, 0, one_h, (uint64_t)2u * tp_nh * D * 4u));
        CHECK(memcmp(got_h, one_h, (size_t)2u * tp_nh * D * 4u) == 0);

        const uint32_t vn = 4u, pos0 = 200u;
        ds4_gpu_tensor *nkv = ds4_gpu_tensor_alloc((uint64_t)vn * D * sizeof(float));
        ds4_gpu_tensor *wcopy = ds4_gpu_tensor_alloc((uint64_t)RAW_CAP * D * sizeof(float));
        CHECK(nkv && wcopy);
        CHECK(ds4_gpu_tensor_write(nkv, 0, rawh, (uint64_t)vn * D * sizeof(float)));
        CHECK(ds4_gpu_begin_commands() &&
              ds4_gpu_tensor_copy(wcopy, 0, raw[0], 0, (uint64_t)RAW_CAP * D * 4u) &&
              ds4_gpu_end_commands());
        ds4_gpu_tensor *vr[4], *vc[4], *vi[4];
        uint32_t vnr[4], vst[4], vcr[4], vnc[4], vnkc[4], vbr[4], vp[4];
        for (uint32_t i = 0; i < vn; i++) {
            vr[i] = raw[0]; vc[i] = comp_fp4[0]; vi[i] = ids[i];
            vnr[i] = 128u; vst[i] = (pos0 + i + 1u) % 128u; vcr[i] = COMP_ROWS;
            vnc[i] = 512u; vnkc[i] = i + 1u; vbr[i] = i; vp[i] = pos0 + i;
        }
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_dsv41_attention_nax_sessions(out_nax, model, model_bytes, 0, q,
            vr, vnr, RAW_CAP, vst, vc, DS4_GPU_COMP_KV_FP4_E4M3, vcr, vi, vnc,
            nkv, vnkc, vbr, vp, NH, vn, true, true) == 1);
        for (uint32_t i = 0; i < vn; i++) {
            const uint32_t slot = (pos0 + i) % 128u;
            CHECK(ds4_gpu_tensor_copy(wcopy, (uint64_t)slot * D * 4u, nkv, (uint64_t)i * D * 4u, D * 4u));
            ds4_gpu_tensor *qv = ds4_gpu_tensor_view(q, (uint64_t)i * NH * D * 4u, (uint64_t)NH * D * 4u);
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(out_one, (uint64_t)i * NH * D * 4u, (uint64_t)NH * D * 4u);
            CHECK(qv && ov);
            ds4_gpu_tensor *r1[1] = {wcopy}, *c1[1] = {comp_fp4[0]}, *i1[1] = {ids[i]};
            const uint32_t nr1[1] = {128u}, st1[1] = {vst[i]}, cr1[1] = {COMP_ROWS};
            const uint32_t nc1[1] = {512u}, br1[1] = {0u}, p1[1] = {vp[i]};
            CHECK(ds4_gpu_dsv41_attention_nax_sessions(ov, model, model_bytes, 0, qv,
                r1, nr1, RAW_CAP, st1, c1, DS4_GPU_COMP_KV_FP4_E4M3, cr1, i1, nc1,
                NULL, NULL, br1, p1, NH, 1u, true, true) == 1);
            ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(ov);
        }
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(out_nax, 0, got_h, (uint64_t)vn * NH * D * 4u) &&
              ds4_gpu_tensor_read(out_one, 0, one_h, (uint64_t)vn * NH * D * 4u));
        CHECK(memcmp(got_h, one_h, (size_t)vn * NH * D * 4u) == 0);
        ds4_gpu_tensor_free(nkv); ds4_gpu_tensor_free(wcopy);

        CHECK(ds4_gpu_dsv41_attention_nax_sessions(out_nax, model, model_bytes, 0, q,
            raw, nraw_m, RAW_CAP, start_m, ckv_m, DS4_GPU_COMP_KV_FP4_E4M3, cr_m, cid_m, ncomp_m,
            NULL, NULL, brow_m, pos_m, 0u, mix_n, true, true) == 0);
        CHECK(ds4_gpu_dsv41_attention_nax_sessions(out_nax, model, model_bytes, 0, q,
            raw, nraw_m, RAW_CAP, start_m, ckv_m, DS4_GPU_COMP_KV_FP4_E4M3, cr_m, cid_m, ncomp_m,
            NULL, NULL, brow_m, pos_m, 65u, mix_n, true, true) == 0);
        CHECK(ds4_gpu_dsv41_attention_nax_sessions(out_nax, model, model_bytes, 0, q,
            raw, nraw_m, RAW_CAP, start_m, ckv_m, DS4_GPU_COMP_KV_FP4_E4M3, cr_m, cid_m, ncomp_m,
            NULL, NULL, brow_m, pos_m, NH, 0u, true, true) == 0);
        CHECK(ds4_gpu_dsv41_attention_nax_sessions(out_nax, model, model_bytes, 0, q,
            raw, nraw_m, RAW_CAP, start_m, ckv_m, DS4_GPU_COMP_KV_FP4_E4M3, cr_m, cid_m, ncomp_m,
            NULL, NULL, brow_m, pos_m, NH, 17u, true, true) == 0);
    }

    uint32_t b_nr[R], b_st[R], b_cr[R], b_nc[R], b_br[R], b_pos[R];
    for (uint32_t r = 0; r < R; r++) {
        b_nr[r] = 128u; b_st[r] = (r * 13u) % 128u; b_cr[r] = COMP_ROWS;
        b_nc[r] = 512u; b_br[r] = r; b_pos[r] = 2000u + r * 7u;
    }
    static const uint32_t bs[] = {1u, 4u, 8u, 16u};
    for (size_t bi = 0; bi < sizeof(bs) / sizeof(bs[0]); bi++) {
        const uint32_t n = bs[bi];
        const int CALLS = 20, REPS = 3;
        double best_flash = 1e30, best_nax = 1e30;
        for (int rep = 0; rep < REPS; rep++) {
            double t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < CALLS; c++) {
                uint32_t groups = 0;
                CHECK(ds4_gpu_dsv41_reduce_heads_back_sessions(D, NH, b_pos, n, true));
                CHECK(ds4_gpu_attention_decode_heads_gather_sessions_tensor(out_ref, model, model_bytes, 0,
                    q, raw, b_nr, RAW_CAP, b_st, comp_fp4, DS4_GPU_COMP_KV_FP4_E4M3, b_cr, ids, b_nc,
                    b_br, NH, D, n, &groups) == 1);
                ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            double us = (monotonic_seconds() - t0) * 1e6 / CALLS;
            if (us < best_flash) best_flash = us;

            t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < CALLS; c++)
                CHECK(ds4_gpu_dsv41_attention_nax_sessions(out_nax, model, model_bytes, 0, q,
                    raw, b_nr, RAW_CAP, b_st, comp_fp4, DS4_GPU_COMP_KV_FP4_E4M3, b_cr, ids, b_nc,
                    NULL, NULL, b_br, b_pos, NH, n, true, true) == 1);
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            us = (monotonic_seconds() - t0) * 1e6 / CALLS;
            if (us < best_nax) best_nax = us;
        }
        fprintf(stderr, "V4.1 MLA attn bench B=%u (64H, 640K FP4): flash_vec=%.1f us, nax=%.1f us (%.2fx)\n",
                n, best_flash, best_nax, best_flash / best_nax);
    }

    for (uint32_t r = 0; r < R; r++) {
        ds4_gpu_tensor_free(raw[r]); ds4_gpu_tensor_free(comp_f32[r]);
        ds4_gpu_tensor_free(comp_fp4[r]); ds4_gpu_tensor_free(ids[r]);
    }
    ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(out_ref);
    ds4_gpu_tensor_free(out_nax); ds4_gpu_tensor_free(out_one);
    free(qh); free(rawh); free(comph); free(idsh); free(ref_h); free(got_h); free(one_h);
    free(model);
    fprintf(stderr, "PASS V4.1 NAX MLA decode parity (mixed-4, TP, causal new_kv, bounds, B=1..16)\n");
    return 1;
#endif
}

#ifdef __APPLE__
static int check_wave5_kernels(void) {
    enum { N_EMBD = 5120u, N_HC = 4u, MIX_DIM = 24u, ROT = 64u };
    const uint64_t page = 16384u;
    const uint64_t mix_w_bytes = (uint64_t)N_EMBD * N_HC * MIX_DIM * sizeof(uint16_t);
    const uint64_t scale_bytes = 64u;
    const uint64_t base_bytes = 256u;
    const uint64_t norm_w_bytes = (uint64_t)N_EMBD * sizeof(float);
    const uint64_t off_scale = (mix_w_bytes + 255u) & ~UINT64_C(255);
    const uint64_t off_base = off_scale + scale_bytes;
    const uint64_t off_norm = (off_base + base_bytes + 255u) & ~UINT64_C(255);
    const uint64_t model_bytes = ((off_norm + norm_w_bytes + page - 1u) / page) * page;
    uint8_t *model = NULL;
    CHECK(posix_memalign((void **)&model, page, model_bytes) == 0);
    memset(model, 0, model_bytes);
    uint32_t rng = 0x51a70005u;
    float *nw = (float *)(model + off_norm);
    for (uint32_t i = 0; i < N_EMBD; i++) {
        rng = rng * 1664525u + 1013904223u;
        nw[i] = 0.5f + (float)(rng >> 8) * (1.0f / 16777216.0f);
    }
    CHECK(ds4_gpu_set_model_map(model, model_bytes));

    const uint64_t res_stride = (uint64_t)N_EMBD * N_HC * sizeof(float);
    ds4_gpu_tensor *res_rot = ds4_gpu_tensor_alloc(ROT * res_stride);
    ds4_gpu_tensor *res_views[ROT];
    ds4_gpu_tensor *pre_t = ds4_gpu_tensor_alloc(24u * sizeof(float));
    ds4_gpu_tensor *mix_t = ds4_gpu_tensor_alloc(24u * sizeof(float));
    ds4_gpu_tensor *split_t = ds4_gpu_tensor_alloc(24u * sizeof(float));
    ds4_gpu_tensor *out_ref = ds4_gpu_tensor_alloc((uint64_t)N_EMBD * sizeof(float));
    ds4_gpu_tensor *norm_ref = ds4_gpu_tensor_alloc((uint64_t)N_EMBD * sizeof(float));
    ds4_gpu_tensor *out_got = ds4_gpu_tensor_alloc((uint64_t)N_EMBD * sizeof(float));
    ds4_gpu_tensor *norm_got = ds4_gpu_tensor_alloc((uint64_t)N_EMBD * sizeof(float));
    CHECK(res_rot && pre_t && mix_t && split_t && out_ref && norm_ref && out_got && norm_got);
    float *res_h = malloc((size_t)(ROT * res_stride));
    float *ref_x = malloc(N_EMBD * sizeof(float)), *got_x = malloc(N_EMBD * sizeof(float));
    float *ref_n = malloc(N_EMBD * sizeof(float)), *got_n = malloc(N_EMBD * sizeof(float));
    CHECK(res_h && ref_x && got_x && ref_n && got_n);
    for (size_t i = 0; i < (size_t)(ROT * N_EMBD * N_HC); i++) {
        rng = rng * 1664525u + 1013904223u;
        res_h[i] = bf16(((float)(rng >> 8) * (2.0f / 16777216.0f) - 1.0f) * 1.75f);
    }
    CHECK(ds4_gpu_tensor_write(res_rot, 0, res_h, ROT * res_stride));
    for (uint32_t i = 0; i < ROT; i++) {
        res_views[i] = ds4_gpu_tensor_view(res_rot, (uint64_t)i * res_stride, res_stride);
        CHECK(res_views[i] != NULL);
    }
    const float pre_vals[4] = { 0.41f, 0.19f, 0.27f, 0.13f };
    CHECK(ds4_gpu_tensor_write(pre_t, 0, pre_vals, sizeof(pre_vals)));

    for (uint32_t slot = 0; slot < 4u; slot++) {
        CHECK(ds4_gpu_begin_commands() &&
              ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mix_t, out_ref, norm_ref, split_t,
                  res_views[slot], pre_t, model, model_bytes, 0u, off_scale, off_base, off_norm,
                  N_EMBD, N_HC, 4u, 1e-6f, 1e-6f, 1e-6f, 1) > 0 &&
              ds4_gpu_dsv41_hc_prev_pre_collapse_rbf16(out_got, norm_got, res_views[slot], pre_t,
                  model, model_bytes, off_norm, N_EMBD, N_HC, 1e-6f) == 1 &&
              ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(out_ref, 0, ref_x, N_EMBD * sizeof(float)) &&
              ds4_gpu_tensor_read(out_got, 0, got_x, N_EMBD * sizeof(float)) &&
              ds4_gpu_tensor_read(norm_ref, 0, ref_n, N_EMBD * sizeof(float)) &&
              ds4_gpu_tensor_read(norm_got, 0, got_n, N_EMBD * sizeof(float)));
        CHECK(memcmp(ref_x, got_x, N_EMBD * sizeof(float)) == 0);
        CHECK(memcmp(ref_n, got_n, N_EMBD * sizeof(float)) == 0);
    }

    ds4_gpu_tensor *mis_out = ds4_gpu_tensor_view(res_rot, 4u, N_EMBD * sizeof(float));
    CHECK(mis_out != NULL);
    CHECK(ds4_gpu_dsv41_hc_prev_pre_collapse_rbf16(mis_out, norm_got, res_views[0], pre_t,
              model, model_bytes, off_norm, N_EMBD, N_HC, 1e-6f) == 0);
    CHECK(ds4_gpu_dsv41_hc_prev_pre_collapse_rbf16(out_got, norm_got, res_views[0], pre_t,
              model, model_bytes, off_norm + 4u, N_EMBD, N_HC, 1e-6f) == 0);
    ds4_gpu_tensor_free(mis_out);

    CHECK(ds4_gpu_begin_commands());
    for (int w = 0; w < 200; w++) {
        CHECK(ds4_gpu_dsv41_hc_prev_pre_collapse_rbf16(out_got, norm_got, res_views[w & (ROT - 1u)], pre_t,
                  model, model_bytes, off_norm, N_EMBD, N_HC, 1e-6f) == 1);
    }
    CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());

    double best_core = 1e30, best_fast = 1e30;
    for (int rep = 0; rep < 4; rep++) {
        double t0 = monotonic_seconds();
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t c = 0; c < ROT; c++)
            CHECK(ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(mix_t, out_ref, norm_ref, split_t,
                      res_views[c], pre_t, model, model_bytes, 0u, off_scale, off_base, off_norm,
                      N_EMBD, N_HC, 4u, 1e-6f, 1e-6f, 1e-6f, 1) > 0);
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        double us = (monotonic_seconds() - t0) * 1e6 / ROT;
        if (us < best_core) best_core = us;

        t0 = monotonic_seconds();
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t c = 0; c < ROT; c++)
            CHECK(ds4_gpu_dsv41_hc_prev_pre_collapse_rbf16(out_got, norm_got, res_views[c], pre_t,
                      model, model_bytes, off_norm, N_EMBD, N_HC, 1e-6f) == 1);
        CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        us = (monotonic_seconds() - t0) * 1e6 / ROT;
        if (us < best_fast) best_fast = us;
    }
    const double hc_bytes = (double)(res_stride + 3u * N_EMBD * sizeof(float) + 16u);
    fprintf(stderr, "PASS V4.1 fast HC collapse 0-ULP: core=%.2f us -> fast=%.2f us (%.2fx, %.1f GB/s)\n",
            best_core, best_fast, best_core / best_fast, hc_bytes / (best_fast * 1e3));

    {
        const uint32_t W = 5120u, O = 512u, R_SMALL = 16u, R_BIG = 2048u;
        const uint64_t f16_bytes = ((uint64_t)W * O * sizeof(uint16_t) + page - 1u) / page * page;
        uint16_t *fw = NULL;
        CHECK(posix_memalign((void **)&fw, page, f16_bytes) == 0);
        for (size_t i = 0; i < (size_t)W * O; i++) {
            rng = rng * 1664525u + 1013904223u;
            const int val = (int)((rng >> 16) % 2048u) - 1024;
            fw[i] = (uint16_t)(0x2400u | ((unsigned)abs(val) & 1023u) | (val < 0 ? 0x8000u : 0u));
        }
        CHECK(ds4_gpu_set_model_map(fw, f16_bytes));
        ds4_gpu_tensor *pin = upload(NULL, (size_t)R_BIG * W * sizeof(float));
        ds4_gpu_tensor *pexact = upload(NULL, (size_t)R_BIG * O * sizeof(float));
        ds4_gpu_tensor *pnax = upload(NULL, (size_t)R_BIG * O * sizeof(float));
        CHECK(pin && pexact && pnax);
        float *px = ds4_gpu_tensor_contents(pin);
        for (size_t i = 0; i < (size_t)R_BIG * W; i++) {
            rng = rng * 1664525u + 1013904223u;
            px[i] = bf16(((float)(rng >> 8) * (2.0f / 16777216.0f) - 1.0f));
        }
        CHECK(ds4_gpu_dsv41_projection_rows(pexact, fw, f16_bytes, 0u, W, O, R_SMALL, pin) &&
              ds4_gpu_dsv41_projection_prefill_rows(pnax, fw, f16_bytes, 0u, W, O, R_SMALL, pin) &&
              ds4_gpu_synchronize());
        CHECK(memcmp(ds4_gpu_tensor_contents(pexact), ds4_gpu_tensor_contents(pnax),
                     (size_t)R_SMALL * O * sizeof(float)) == 0);

        double t_ex = 1e30, t_pf = 1e30;
        for (int rep = 0; rep < 3; rep++) {
            double t0 = monotonic_seconds();
            CHECK(ds4_gpu_dsv41_projection_rows(pexact, fw, f16_bytes, 0u, W, O, R_BIG, pin) &&
                  ds4_gpu_synchronize());
            double ms = (monotonic_seconds() - t0) * 1e3;
            if (ms < t_ex) t_ex = ms;

            t0 = monotonic_seconds();
            CHECK(ds4_gpu_dsv41_projection_prefill_rows(pnax, fw, f16_bytes, 0u, W, O, R_BIG, pin) &&
                  ds4_gpu_synchronize());
            ms = (monotonic_seconds() - t0) * 1e3;
            if (ms < t_pf) t_pf = ms;
        }
        const float *ye = ds4_gpu_tensor_contents(pexact);
        const float *yn = ds4_gpu_tensor_contents(pnax);
        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < (size_t)R_BIG * O; i++) {
            CHECK(isfinite(yn[i]));
            const double d = (double)yn[i] - (double)ye[i];
            err2 += d * d;
            ref2 += (double)ye[i] * (double)ye[i];
        }
        const double rel = sqrt(err2 / (ref2 + 1e-30));
        const double tf = (2.0 * (double)R_BIG * W * O) / (t_pf * 1e9);
        fprintf(stderr, "PASS V4.1 prefill F16 projection (5120->512, R=2048): exact=%.3f ms -> prefill=%.3f ms (%.2fx, %.1f TF, rel_rms=%.3e)\n",
                t_ex, t_pf, t_ex / t_pf, tf, rel);
        CHECK(rel < 1e-3);
        ds4_gpu_tensor_free(pnax);
        ds4_gpu_tensor_free(pexact);
        ds4_gpu_tensor_free(pin);
        free(fw);
    }

    for (uint32_t i = 0; i < ROT; i++) ds4_gpu_tensor_free(res_views[i]);
    ds4_gpu_tensor_free(res_rot);
    ds4_gpu_tensor_free(pre_t);
    ds4_gpu_tensor_free(mix_t);
    ds4_gpu_tensor_free(split_t);
    ds4_gpu_tensor_free(out_ref);
    ds4_gpu_tensor_free(norm_ref);
    ds4_gpu_tensor_free(out_got);
    ds4_gpu_tensor_free(norm_got);
    free(res_h); free(ref_x); free(got_x); free(ref_n); free(got_n);
    free(model);
    return 1;
}

static int check_w10_exact_u32(const char *label, const void *got, const void *want, size_t words) {
    const uint32_t *g = (const uint32_t *)got;
    const uint32_t *w = (const uint32_t *)want;
    for (size_t i = 0; i < words; i++) {
        if (g[i] != w[i]) {
            float gf = 0.0f, wf = 0.0f;
            memcpy(&gf, &g[i], 4);
            memcpy(&wf, &w[i], 4);
            fprintf(stderr, "FAIL W10 0-ULP %s at [%zu]: got 0x%08x (%.9g) want 0x%08x (%.9g)\n",
                    label, i, g[i], gf, w[i], wf);
            return 0;
        }
    }
    return 1;
}

static int check_wave10_kernels(void) {
    unsetenv("DS4_DSV41_W10");
    enum { E = 384, S = 6, RMAX = 16, K = 5120, F = 2304 };
    const uint64_t page = (uint64_t)getpagesize();

    {
        const uint64_t bias_bytes = E * sizeof(float);
        const uint64_t mbytes = (bias_bytes + page - 1u) & ~(page - 1u);
        uint8_t *rmap = NULL;
        CHECK(posix_memalign((void **)&rmap, (size_t)page, (size_t)mbytes) == 0);
        float *bh = (float *)rmap;
        for (int i = 0; i < E; i++) bh[i] = 0.05f * sinf((float)i * 0.17f);
        CHECK(ds4_gpu_set_model_map(rmap, mbytes));

        ds4_gpu_tensor *logits = upload(NULL, (uint64_t)RMAX * E * 4u);
        ds4_gpu_tensor *probs_ref = upload(NULL, (uint64_t)RMAX * E * 4u);
        ds4_gpu_tensor *probs_got = upload(NULL, (uint64_t)RMAX * E * 4u);
        ds4_gpu_tensor *sel_ref = upload(NULL, (uint64_t)RMAX * S * 4u);
        ds4_gpu_tensor *sel_got = upload(NULL, (uint64_t)RMAX * S * 4u);
        ds4_gpu_tensor *wts_ref = upload(NULL, (uint64_t)RMAX * S * 4u);
        ds4_gpu_tensor *wts_got = upload(NULL, (uint64_t)RMAX * S * 4u);
        float *lh = malloc((size_t)RMAX * E * sizeof(float));
        CHECK(logits && probs_ref && probs_got && sel_ref && sel_got && wts_ref && wts_got && lh);

        for (uint32_t r = 0; r < RMAX; r++) {
            for (int c = 0; c < E; c++) {
                float v = random_value() * 4.0f;
                if (r == 1u) v = -12.0f + 0.02f * (float)c;
                else if (r == 2u) v = 18.0f + 0.05f * (float)(c % 97);
                else if (r == 3u) {
                    const int grp = c % 12;
                    v = (float)grp * 0.5f - bh[c];
                } else if (r == 4u) {
                    v = 1.25f - bh[c];
                } else if (r == 5u) {
                    v = (c < 4) ? (3.0f + 0.1f * (float)c) : (c < 14 ? (1.5f - bh[c]) : -4.0f);
                }
                lh[(size_t)r * E + (size_t)c] = v;
            }
        }
        for (int c = 0; c < E; c++) {
            lh[3u * E + (uint32_t)c] = (float)(c % 7) * 0.75f;
            lh[4u * E + (uint32_t)c] = 0.5f;
            lh[5u * E + (uint32_t)c] = (c == 17 || c == 93 || c == 211 || c == 305) ? 4.0f
                                     : (c >= 40 && c < 56) ? 1.25f : -2.0f;
        }
        CHECK(ds4_gpu_tensor_write(logits, 0, lh, (uint64_t)RMAX * E * sizeof(float)));

        static const uint32_t rcounts[] = {1u, 2u, 3u, 5u, 6u, 8u, 16u};
        for (int hb = 0; hb < 2; hb++) {
            for (size_t ci = 0; ci < sizeof(rcounts) / sizeof(rcounts[0]); ci++) {
                const uint32_t n = rcounts[ci];
                CHECK(ds4_gpu_tensor_fill_f32(probs_ref, NAN, (uint64_t)RMAX * E) &&
                      ds4_gpu_tensor_fill_f32(probs_got, NAN, (uint64_t)RMAX * E) &&
                      ds4_gpu_tensor_fill_f32(wts_ref, NAN, (uint64_t)RMAX * S) &&
                      ds4_gpu_tensor_fill_f32(wts_got, NAN, (uint64_t)RMAX * S));
                memset(ds4_gpu_tensor_contents(sel_ref), 0x7f, (size_t)RMAX * S * 4u);
                memset(ds4_gpu_tensor_contents(sel_got), 0x7f, (size_t)RMAX * S * 4u);
                CHECK(ds4_gpu_begin_commands());
                CHECK(ds4_gpu_router_select_rows_tensor(sel_ref, wts_ref, probs_ref, rmap, mbytes, 0,
                                                        hb != 0, E, S, 2.5f, logits, n));
                CHECK(ds4_gpu_dsv41_router_select_rows(sel_got, wts_got, probs_got, rmap, mbytes, 0,
                                                       hb != 0, E, S, 2.5f, logits, n));
                CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
                CHECK(check_w10_exact_u32("router probs", ds4_gpu_tensor_contents(probs_got),
                                          ds4_gpu_tensor_contents(probs_ref), (size_t)RMAX * E));
                CHECK(check_w10_exact_u32("router selected", ds4_gpu_tensor_contents(sel_got),
                                          ds4_gpu_tensor_contents(sel_ref), (size_t)RMAX * S));
                CHECK(check_w10_exact_u32("router weights", ds4_gpu_tensor_contents(wts_got),
                                          ds4_gpu_tensor_contents(wts_ref), (size_t)RMAX * S));
            }
        }
        setenv("DS4_DSV41_W10", "0", 1);
        CHECK(ds4_gpu_dsv41_router_select_rows(sel_got, wts_got, probs_got, rmap, mbytes, 0,
                                               true, E, S, 2.5f, logits, 6u) == 0);
        unsetenv("DS4_DSV41_W10");

        enum { R_ROT = 256, R_BATCH = 64 };
        const uint64_t l_step = ((uint64_t)R_BATCH * E * 4u + 255u) & ~UINT64_C(255);
        const uint64_t s_step = ((uint64_t)R_BATCH * S * 4u + 255u) & ~UINT64_C(255);
        ds4_gpu_tensor *l_pool = upload(NULL, (uint64_t)R_ROT * l_step);
        ds4_gpu_tensor *p_pool = upload(NULL, (uint64_t)R_ROT * l_step);
        ds4_gpu_tensor *s_pool = upload(NULL, (uint64_t)R_ROT * s_step);
        ds4_gpu_tensor *w_pool = upload(NULL, (uint64_t)R_ROT * s_step);
        CHECK(l_pool && p_pool && s_pool && w_pool);
        float *lph = ds4_gpu_tensor_contents(l_pool);
        for (uint64_t i = 0; i < (uint64_t)4u * (l_step / 4u); i++) lph[i] = random_value() * 3.0f;
        for (uint32_t s = 4; s < R_ROT; s++)
            memcpy((uint8_t *)lph + (uint64_t)s * l_step, (uint8_t *)lph + (uint64_t)(s & 3u) * l_step, (size_t)l_step);
        ds4_gpu_tensor *lv[R_ROT], *pv[R_ROT], *sv[R_ROT], *wv2[R_ROT];
        for (uint32_t i = 0; i < R_ROT; i++) {
            lv[i] = ds4_gpu_tensor_view(l_pool, (uint64_t)i * l_step, R_BATCH * E * 4u);
            pv[i] = ds4_gpu_tensor_view(p_pool, (uint64_t)i * l_step, R_BATCH * E * 4u);
            sv[i] = ds4_gpu_tensor_view(s_pool, (uint64_t)i * s_step, R_BATCH * S * 4u);
            wv2[i] = ds4_gpu_tensor_view(w_pool, (uint64_t)i * s_step, R_BATCH * S * 4u);
            CHECK(lv[i] && pv[i] && sv[i] && wv2[i]);
        }

        const double w_end = monotonic_seconds() + 0.16;
        while (monotonic_seconds() < w_end) {
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < R_ROT; c++)
                CHECK(ds4_gpu_dsv41_router_select_rows(sv[c], wv2[c], pv[c], rmap, mbytes, 0,
                                                       true, E, S, 2.5f, lv[c], 6u));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
        }
        double best_core6_us = 1e30, best_w10_6_us = 1e30;
        double best_core64_us = 1e30, best_w10_64_us = 1e30;
        for (int rep = 0; rep < 4; rep++) {
            double t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < R_ROT; c++)
                CHECK(ds4_gpu_router_select_rows_tensor(sv[c], wv2[c], pv[c], rmap, mbytes, 0,
                                                        true, E, S, 2.5f, lv[c], 6u));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            double us = (monotonic_seconds() - t0) * 1e6 / (double)R_ROT;
            if (us < best_core6_us) best_core6_us = us;

            t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < R_ROT; c++)
                CHECK(ds4_gpu_dsv41_router_select_rows(sv[c], wv2[c], pv[c], rmap, mbytes, 0,
                                                       true, E, S, 2.5f, lv[c], 6u));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            us = (monotonic_seconds() - t0) * 1e6 / (double)R_ROT;
            if (us < best_w10_6_us) best_w10_6_us = us;

            t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < R_ROT; c++)
                CHECK(ds4_gpu_router_select_rows_tensor(sv[c], wv2[c], pv[c], rmap, mbytes, 0,
                                                        true, E, S, 2.5f, lv[c], R_BATCH));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            us = (monotonic_seconds() - t0) * 1e6 / (double)R_ROT;
            if (us < best_core64_us) best_core64_us = us;

            t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < R_ROT; c++)
                CHECK(ds4_gpu_dsv41_router_select_rows(sv[c], wv2[c], pv[c], rmap, mbytes, 0,
                                                       true, E, S, 2.5f, lv[c], R_BATCH));
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            us = (monotonic_seconds() - t0) * 1e6 / (double)R_ROT;
            if (us < best_w10_64_us) best_w10_64_us = us;
        }
        const double bytes6 = 6.0 * (double)(2 * E + 2 * S) * 4.0 + (double)bias_bytes;
        const double bytes64 = (double)R_BATCH * (double)(2 * E + 2 * S) * 4.0 + (double)bias_bytes;
        const double gbs6 = (bytes6 / (best_w10_6_us * 1e-6)) / 1e9;
        const double gbs64 = (bytes64 / (best_w10_64_us * 1e-6)) / 1e9;
        fprintf(stderr, "PASS W10 router_select_top6_rows (0-ULP + ties, cold-DRAM >50 MiB): B=6 core=%.2f us -> W10=%.2f us (%.2f ms/40L, %.1f GB/s [%.1f%% Max / %.1f%% Ultra], %.2fx); B=64 core=%.2f us -> W10=%.2f us (%.1f GB/s [%.1f%% Max / %.1f%% Ultra], %.2fx)\n",
                best_core6_us, best_w10_6_us, best_w10_6_us * 0.04, gbs6,
                100.0 * gbs6 / 614.4, 100.0 * gbs6 / 1228.8, best_core6_us / best_w10_6_us,
                best_core64_us, best_w10_64_us, gbs64,
                100.0 * gbs64 / 614.4, 100.0 * gbs64 / 1228.8, best_core64_us / best_w10_64_us);

        for (uint32_t i = 0; i < R_ROT; i++) {
            ds4_gpu_tensor_free(lv[i]); ds4_gpu_tensor_free(pv[i]);
            ds4_gpu_tensor_free(sv[i]); ds4_gpu_tensor_free(wv2[i]);
        }
        ds4_gpu_tensor_free(l_pool); ds4_gpu_tensor_free(p_pool);
        ds4_gpu_tensor_free(s_pool); ds4_gpu_tensor_free(w_pool);
        ds4_gpu_tensor_free(logits); ds4_gpu_tensor_free(probs_ref); ds4_gpu_tensor_free(probs_got);
        ds4_gpu_tensor_free(sel_ref); ds4_gpu_tensor_free(sel_got);
        ds4_gpu_tensor_free(wts_ref); ds4_gpu_tensor_free(wts_got);
        free(lh); free(rmap);
    }

    if (ds4_gpu_dsv41_tensor_ops_available()) {
        enum { H = 64, D = 512, VROWS = 6, WCAP = 128, A_ROT = 160 };
        const uint64_t sink_bytes = H * sizeof(float);
        const uint64_t mbytes = (sink_bytes + page - 1u) & ~(page - 1u);
        uint8_t *amap = NULL;
        CHECK(posix_memalign((void **)&amap, (size_t)page, (size_t)mbytes) == 0);
        float *sinks = (float *)amap;
        for (int i = 0; i < H; i++) sinks[i] = -2.0f + 0.05f * (float)i;
        CHECK(ds4_gpu_set_model_map(amap, mbytes));

        const uint64_t q_bytes = (uint64_t)VROWS * H * D * 4u;
        const uint64_t kv_bytes = (uint64_t)VROWS * D * 4u;
        const uint64_t win_bytes = (uint64_t)WCAP * D * 4u;
        ds4_gpu_tensor *q_pool = upload(NULL, (uint64_t)A_ROT * q_bytes);
        ds4_gpu_tensor *q_ref = upload(NULL, q_bytes);
        ds4_gpu_tensor *q_got = upload(NULL, q_bytes);
        ds4_gpu_tensor *kv_in = upload(NULL, kv_bytes);
        ds4_gpu_tensor *kv_ref = upload(NULL, kv_bytes);
        ds4_gpu_tensor *kv_got = upload(NULL, kv_bytes);
        ds4_gpu_tensor *win_pool = upload(NULL, (uint64_t)A_ROT * win_bytes);
        ds4_gpu_tensor *win_ref = upload(NULL, win_bytes);
        ds4_gpu_tensor *win_got = upload(NULL, win_bytes);
        ds4_gpu_tensor *h_ref = upload(NULL, q_bytes);
        ds4_gpu_tensor *h_got = upload(NULL, q_bytes);
        CHECK(q_pool && q_ref && q_got && kv_in && kv_ref && kv_got && win_pool && win_ref && win_got && h_ref && h_got);

        float *qph = ds4_gpu_tensor_contents(q_pool);
        for (uint64_t i = 0; i < (uint64_t)4u * VROWS * H * D; i++) qph[i] = random_value() * 0.25f;
        for (uint32_t s = 4; s < A_ROT; s++)
            memcpy(qph + (uint64_t)s * VROWS * H * D, qph + (uint64_t)(s & 3u) * VROWS * H * D, (size_t)q_bytes);
        float *kvh = ds4_gpu_tensor_contents(kv_in);
        for (uint64_t i = 0; i < (uint64_t)VROWS * D; i++) kvh[i] = random_value() * 0.25f;
        float *wph = ds4_gpu_tensor_contents(win_pool);
        for (uint64_t i = 0; i < (uint64_t)4u * WCAP * D; i++) wph[i] = random_value() * 0.25f;
        for (uint32_t s = 4; s < A_ROT; s++)
            memcpy(wph + (uint64_t)s * WCAP * D, wph + (uint64_t)(s & 3u) * WCAP * D, (size_t)win_bytes);

        static const uint32_t pos_cases[] = {10u, 200u};
        for (size_t pi = 0; pi < 2; pi++) {
            const uint32_t pos0 = pos_cases[pi];
            CHECK(ds4_gpu_begin_commands() &&
                  ds4_gpu_tensor_copy(q_ref, 0, q_pool, 0, q_bytes) &&
                  ds4_gpu_tensor_copy(q_got, 0, q_pool, 0, q_bytes) &&
                  ds4_gpu_tensor_copy(kv_ref, 0, kv_in, 0, kv_bytes) &&
                  ds4_gpu_tensor_copy(kv_got, 0, kv_in, 0, kv_bytes) &&
                  ds4_gpu_tensor_copy(win_ref, 0, win_pool, 0, win_bytes) &&
                  ds4_gpu_tensor_copy(win_got, 0, win_pool, 0, win_bytes) &&
                  ds4_gpu_tensor_fill_f32(h_ref, NAN, (uint64_t)VROWS * H * D) &&
                  ds4_gpu_tensor_fill_f32(h_got, NAN, (uint64_t)VROWS * H * D));
            for (uint32_t r = 0; r < VROWS; r++) {
                const uint32_t p_i = pos0 + r;
                const uint32_t nr = p_i + 1u < WCAP ? p_i + 1u : WCAP;
                const uint32_t rs = (p_i + 1u - nr) % WCAP;
                ds4_gpu_tensor *qr = ds4_gpu_tensor_view(q_ref, (uint64_t)r * H * D * 4u, (uint64_t)H * D * 4u);
                ds4_gpu_tensor *kr = ds4_gpu_tensor_view(kv_ref, (uint64_t)r * D * 4u, (uint64_t)D * 4u);
                ds4_gpu_tensor *hr = ds4_gpu_tensor_view(h_ref, (uint64_t)r * H * D * 4u, (uint64_t)H * D * 4u);
                ds4_gpu_tensor *raw1[1] = { win_ref }, *comp1[1] = { NULL }, *ids1[1] = { NULL };
                const uint32_t nr1[1] = { nr }, rs1[1] = { rs }, cr1[1] = { 0u }, nc1[1] = { 0u };
                const uint32_t br1[1] = { 0u }, pos1[1] = { p_i };
                CHECK(qr && kr && hr &&
                      ds4_gpu_dsv41_rope_qkv_fp8_store(qr, H, kr, win_ref, (uint64_t)(p_i % WCAP) * D * 4u, D, p_i, false) > 0 &&
                      ds4_gpu_dsv41_attention_nax_sessions(hr, amap, mbytes, 0, qr, raw1, nr1, WCAP, rs1,
                                                           comp1, DS4_GPU_COMP_KV_FP4_E4M3_SPLIT, cr1, ids1, nc1,
                                                           NULL, NULL, br1, pos1, H, 1u, false, true) == 1);
                ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(kr); ds4_gpu_tensor_free(hr);
            }
            CHECK(ds4_gpu_dsv41_rope_qkv_fp8_rows(q_got, H, kv_got, NULL, D, pos0, VROWS, false) > 0);
            ds4_gpu_tensor *raw6[VROWS], *comp6[VROWS], *ids6[VROWS];
            uint32_t nr6[VROWS], rs6[VROWS], cr6[VROWS], nc6[VROWS], nkc6[VROWS], br6[VROWS], pos6[VROWS];
            for (uint32_t r = 0; r < VROWS; r++) {
                const uint32_t p_i = pos0 + r;
                raw6[r] = win_got; comp6[r] = win_got; ids6[r] = win_got;
                nr6[r] = p_i + 1u < WCAP ? p_i + 1u : WCAP;
                rs6[r] = p_i + 1u <= WCAP ? 0u : ((p_i + 1u) % WCAP);
                cr6[r] = 0u; nc6[r] = 0u; nkc6[r] = r + 1u; br6[r] = r; pos6[r] = p_i;
            }
            CHECK(ds4_gpu_dsv41_attention_nax_sessions(h_got, amap, mbytes, 0, q_got, raw6, nr6, WCAP, rs6,
                                                       comp6, DS4_GPU_COMP_KV_FP4_E4M3_SPLIT, cr6, ids6, nc6,
                                                       kv_got, nkc6, br6, pos6, H, VROWS, false, true) == 1);
            for (uint32_t r = 0; r < VROWS; r++) {
                const uint32_t slot = (pos0 + r) % WCAP;
                CHECK(ds4_gpu_tensor_copy(win_got, (uint64_t)slot * D * 4u, kv_got, (uint64_t)r * D * 4u, D * 4u));
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            CHECK(check_w10_exact_u32("ratio=0 verify q", ds4_gpu_tensor_contents(q_got),
                                      ds4_gpu_tensor_contents(q_ref), (size_t)VROWS * H * D));
            CHECK(check_w10_exact_u32("ratio=0 verify kv", ds4_gpu_tensor_contents(kv_got),
                                      ds4_gpu_tensor_contents(kv_ref), (size_t)VROWS * D));
            CHECK(check_w10_exact_u32("ratio=0 verify heads", ds4_gpu_tensor_contents(h_got),
                                      ds4_gpu_tensor_contents(h_ref), (size_t)VROWS * H * D));
            CHECK(check_w10_exact_u32("ratio=0 verify window", ds4_gpu_tensor_contents(win_got),
                                      ds4_gpu_tensor_contents(win_ref), (size_t)WCAP * D));
        }

        ds4_gpu_tensor *qv[A_ROT], *wv[A_ROT];
        for (uint32_t i = 0; i < A_ROT; i++) {
            qv[i] = ds4_gpu_tensor_view(q_pool, (uint64_t)i * q_bytes, q_bytes);
            wv[i] = ds4_gpu_tensor_view(win_pool, (uint64_t)i * win_bytes, win_bytes);
            CHECK(qv[i] && wv[i]);
        }
        double best_loop_us = 1e30, best_rows_us = 1e30;
        const uint32_t pos0 = 200u;
        for (int rep = 0; rep < 3; rep++) {
            double t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < A_ROT; c++) {
                for (uint32_t r = 0; r < VROWS; r++) {
                    const uint32_t p_i = pos0 + r;
                    ds4_gpu_tensor *qr = ds4_gpu_tensor_view(qv[c], (uint64_t)r * H * D * 4u, (uint64_t)H * D * 4u);
                    ds4_gpu_tensor *kr = ds4_gpu_tensor_view(kv_ref, (uint64_t)r * D * 4u, (uint64_t)D * 4u);
                    ds4_gpu_tensor *hr = ds4_gpu_tensor_view(h_ref, (uint64_t)r * H * D * 4u, (uint64_t)H * D * 4u);
                    ds4_gpu_tensor *raw1[1] = { wv[c] }, *comp1[1] = { NULL }, *ids1[1] = { NULL };
                    const uint32_t nr1[1] = { WCAP }, rs1[1] = { (p_i + 1u) % WCAP }, cr1[1] = { 0u }, nc1[1] = { 0u };
                    const uint32_t br1[1] = { 0u }, pos1[1] = { p_i };
                    CHECK(qr && kr && hr &&
                          ds4_gpu_dsv41_rope_qkv_fp8_store(qr, H, kr, wv[c], (uint64_t)(p_i % WCAP) * D * 4u, D, p_i, false) > 0 &&
                          ds4_gpu_dsv41_attention_nax_sessions(hr, amap, mbytes, 0, qr, raw1, nr1, WCAP, rs1,
                                                               comp1, DS4_GPU_COMP_KV_FP4_E4M3_SPLIT, cr1, ids1, nc1,
                                                               NULL, NULL, br1, pos1, H, 1u, false, true) == 1);
                    ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(kr); ds4_gpu_tensor_free(hr);
                }
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            double us = (monotonic_seconds() - t0) * 1e6 / (double)A_ROT;
            if (us < best_loop_us) best_loop_us = us;

            t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            for (int c = 0; c < A_ROT; c++) {
                ds4_gpu_tensor *raw6[VROWS], *comp6[VROWS], *ids6[VROWS];
                uint32_t nr6[VROWS], rs6[VROWS], cr6[VROWS], nc6[VROWS], nkc6[VROWS], br6[VROWS], pos6[VROWS];
                for (uint32_t r = 0; r < VROWS; r++) {
                    const uint32_t p_i = pos0 + r;
                    raw6[r] = wv[c]; comp6[r] = wv[c]; ids6[r] = wv[c];
                    nr6[r] = WCAP; rs6[r] = (p_i + 1u) % WCAP; cr6[r] = 0u; nc6[r] = 0u;
                    nkc6[r] = r + 1u; br6[r] = r; pos6[r] = p_i;
                }
                CHECK(ds4_gpu_dsv41_rope_qkv_fp8_rows(qv[c], H, kv_got, NULL, D, pos0, VROWS, false) > 0 &&
                      ds4_gpu_dsv41_attention_nax_sessions(h_got, amap, mbytes, 0, qv[c], raw6, nr6, WCAP, rs6,
                                                           comp6, DS4_GPU_COMP_KV_FP4_E4M3_SPLIT, cr6, ids6, nc6,
                                                           kv_got, nkc6, br6, pos6, H, VROWS, false, true) == 1);
            }
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            us = (monotonic_seconds() - t0) * 1e6 / (double)A_ROT;
            if (us < best_rows_us) best_rows_us = us;
        }
        const double attn_bytes = (double)(3ull * q_bytes + 2ull * kv_bytes + win_bytes + sink_bytes);
        const double gbs_rows = (attn_bytes / (best_rows_us * 1e-6)) / 1e9;
        fprintf(stderr, "PASS W10 ratio=0 verify NAX MLA rows (0-ULP, cold-DRAM >165 MiB, T=6): loop=%.2f us -> W10=%.2f us (%.2f ms/2L, %.1f GB/s [%.1f%% Max / %.1f%% Ultra], %.2fx)\n",
                best_loop_us, best_rows_us, best_rows_us * 0.002, gbs_rows,
                100.0 * gbs_rows / 614.4, 100.0 * gbs_rows / 1228.8, best_loop_us / best_rows_us);

        for (uint32_t i = 0; i < A_ROT; i++) { ds4_gpu_tensor_free(qv[i]); ds4_gpu_tensor_free(wv[i]); }
        ds4_gpu_tensor *aa[] = {q_pool, q_ref, q_got, kv_in, kv_ref, kv_got, win_pool, win_ref, win_got, h_ref, h_got};
        for (unsigned i = 0; i < sizeof(aa) / sizeof(aa[0]); i++) ds4_gpu_tensor_free(aa[i]);
        free(amap);
    }

    {
        enum { R_PF = 2048 };
        typedef struct { uint16_t d; int8_t qs[32]; } q8_b;
        const uint64_t nw_bytes = K * sizeof(float);
        const uint64_t rtr_bytes = (uint64_t)E * K * sizeof(float);
        const uint64_t sg_bytes = (uint64_t)F * (K / 32u) * sizeof(q8_b);
        const uint64_t su_bytes = sg_bytes;
        const uint64_t ck_bytes = 512ull * K * sizeof(uint16_t);
        const uint64_t cg_bytes = ck_bytes;
        const uint64_t off_nw = 0u;
        const uint64_t off_rtr = (nw_bytes + page - 1u) & ~(page - 1u);
        const uint64_t off_sg = (off_rtr + rtr_bytes + page - 1u) & ~(page - 1u);
        const uint64_t off_su = (off_sg + sg_bytes + page - 1u) & ~(page - 1u);
        const uint64_t off_ck = (off_su + su_bytes + page - 1u) & ~(page - 1u);
        const uint64_t off_cg = (off_ck + ck_bytes + page - 1u) & ~(page - 1u);
        const uint64_t mbytes = (off_cg + cg_bytes + page - 1u) & ~(page - 1u);
        uint8_t *pmap = NULL;
        CHECK(posix_memalign((void **)&pmap, (size_t)page, (size_t)mbytes) == 0);
        float *nw = (float *)(pmap + off_nw);
        for (int i = 0; i < K; i++) nw[i] = 0.8f + 0.2f * random_input();
        float *rw = (float *)(pmap + off_rtr);
        for (uint64_t i = 0; i < (uint64_t)E * K; i++) rw[i] = 0.02f * random_input();
        q8_b *qb = (q8_b *)(pmap + off_sg);
        for (uint64_t i = 0; i < (sg_bytes + su_bytes) / sizeof(q8_b); i++) {
            qb[i].d = 0x2000;
            for (int j = 0; j < 32; j++) qb[i].qs[j] = (int8_t)((int)((i + (uint64_t)j * 7u) % 63u) - 31);
        }
        __fp16 *fw = (__fp16 *)(pmap + off_ck);
        for (uint64_t i = 0; i < (ck_bytes + cg_bytes) / 2u; i++) fw[i] = (__fp16)(0.02f * sinf((float)i * 0.01f));
        CHECK(ds4_gpu_set_model_map(pmap, mbytes));

        ds4_gpu_tensor *xin = upload(NULL, (uint64_t)R_PF * K * 4u);
        ds4_gpu_tensor *xnorm_a = upload(NULL, (uint64_t)R_PF * K * 4u);
        ds4_gpu_tensor *xnorm_b = upload(NULL, (uint64_t)R_PF * K * 4u);
        ds4_gpu_tensor *xnorm_h = upload(NULL, (uint64_t)R_PF * K * 2u);
        ds4_gpu_tensor *r_a = upload(NULL, (uint64_t)R_PF * E * 4u);
        ds4_gpu_tensor *r_b = upload(NULL, (uint64_t)R_PF * E * 4u);
        ds4_gpu_tensor *g_a = upload(NULL, (uint64_t)R_PF * F * 4u);
        ds4_gpu_tensor *g_b = upload(NULL, (uint64_t)R_PF * F * 4u);
        ds4_gpu_tensor *u_a = upload(NULL, (uint64_t)R_PF * F * 4u);
        ds4_gpu_tensor *u_b = upload(NULL, (uint64_t)R_PF * F * 4u);
        ds4_gpu_tensor *ck_a = upload(NULL, (uint64_t)R_PF * 512u * 4u);
        ds4_gpu_tensor *ck_b = upload(NULL, (uint64_t)R_PF * 512u * 4u);
        ds4_gpu_tensor *cg_a = upload(NULL, (uint64_t)R_PF * 512u * 4u);
        ds4_gpu_tensor *cg_b = upload(NULL, (uint64_t)R_PF * 512u * 4u);
        CHECK(xin && xnorm_a && xnorm_b && xnorm_h && r_a && r_b && g_a && g_b && u_a && u_b &&
              ck_a && ck_b && cg_a && cg_b);
        float *xih = ds4_gpu_tensor_contents(xin);
        for (uint64_t i = 0; i < (uint64_t)R_PF * K; i++) xih[i] = random_input();

        double best_old_ms = 1e30, best_w10_ms = 1e30;
        for (int rep = 0; rep < 4; rep++) {
            double t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            ds4_gpu_core_store_bf16_begin();
            CHECK(ds4_gpu_rms_norm_weight_rows_tensor(xnorm_a, xin, pmap, mbytes, off_nw, K, R_PF, 1e-6f));
            CHECK(ds4_gpu_core_store_bf16_end());
            CHECK(ds4_gpu_matmul_f16_tensor(ck_a, pmap, mbytes, off_ck, K, 512u, xnorm_a, R_PF));
            CHECK(ds4_gpu_matmul_f16_tensor(cg_a, pmap, mbytes, off_cg, K, 512u, xnorm_a, R_PF));
            CHECK(ds4_gpu_matmul_f32_tensor(r_a, pmap, mbytes, off_rtr, K, E, xnorm_a, R_PF));
            ds4_gpu_core_mm_same_input(1);
            ds4_gpu_core_store_bf16_begin();
            CHECK(ds4_gpu_matmul_q8_0_tensor(g_a, pmap, mbytes, off_sg, K, F, xnorm_a, R_PF) &&
                  ds4_gpu_core_store_bf16_end());
            ds4_gpu_core_store_bf16_begin();
            CHECK(ds4_gpu_matmul_q8_0_tensor(u_a, pmap, mbytes, off_su, K, F, xnorm_a, R_PF) &&
                  ds4_gpu_core_store_bf16_end());
            ds4_gpu_core_mm_same_input(0);
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            double ms = (monotonic_seconds() - t0) * 1e3;
            if (ms < best_old_ms) best_old_ms = ms;

            t0 = monotonic_seconds();
            CHECK(ds4_gpu_begin_commands());
            ds4_gpu_core_store_bf16_begin();
            CHECK(ds4_gpu_rms_norm_weight_rows_half_tensor(xnorm_b, xnorm_h, xin, pmap, mbytes, off_nw, K, R_PF, 1e-6f));
            CHECK(ds4_gpu_core_store_bf16_end());
            CHECK(ds4_gpu_core_mm_rows_have_half(xnorm_b, xnorm_h, (uint64_t)R_PF * K));
            CHECK(ds4_gpu_matmul_f16_tensor(ck_b, pmap, mbytes, off_ck, K, 512u, xnorm_b, R_PF));
            CHECK(ds4_gpu_matmul_f16_tensor(cg_b, pmap, mbytes, off_cg, K, 512u, xnorm_b, R_PF));
            CHECK(ds4_gpu_matmul_f32_tensor(r_b, pmap, mbytes, off_rtr, K, E, xnorm_b, R_PF));
            ds4_gpu_core_store_bf16_begin();
            CHECK(ds4_gpu_matmul_q8_0_tensor(g_b, pmap, mbytes, off_sg, K, F, xnorm_b, R_PF) &&
                  ds4_gpu_core_store_bf16_end());
            ds4_gpu_core_store_bf16_begin();
            CHECK(ds4_gpu_matmul_q8_0_tensor(u_b, pmap, mbytes, off_su, K, F, xnorm_b, R_PF) &&
                  ds4_gpu_core_store_bf16_end());
            ds4_gpu_core_mm_same_input(0);
            CHECK(ds4_gpu_end_commands() && ds4_gpu_synchronize());
            ms = (monotonic_seconds() - t0) * 1e3;
            if (ms < best_w10_ms) best_w10_ms = ms;
        }
        CHECK(check_w10_exact_u32("prefill ffn_norm", ds4_gpu_tensor_contents(xnorm_b),
                                  ds4_gpu_tensor_contents(xnorm_a), (size_t)R_PF * K));
        CHECK(check_w10_exact_u32("prefill comp_kv", ds4_gpu_tensor_contents(ck_b),
                                  ds4_gpu_tensor_contents(ck_a), (size_t)R_PF * 512u));
        CHECK(check_w10_exact_u32("prefill comp_gate", ds4_gpu_tensor_contents(cg_b),
                                  ds4_gpu_tensor_contents(cg_a), (size_t)R_PF * 512u));
        CHECK(check_w10_exact_u32("prefill router", ds4_gpu_tensor_contents(r_b),
                                  ds4_gpu_tensor_contents(r_a), (size_t)R_PF * E));
        CHECK(check_w10_exact_u32("prefill shared_gate", ds4_gpu_tensor_contents(g_b),
                                  ds4_gpu_tensor_contents(g_a), (size_t)R_PF * F));
        CHECK(check_w10_exact_u32("prefill shared_up", ds4_gpu_tensor_contents(u_b),
                                  ds4_gpu_tensor_contents(u_a), (size_t)R_PF * F));
        const double flops = 2.0 * (double)R_PF * (double)K * (double)(1024 + E + 2 * F);
        const double tf_old = flops / (best_old_ms * 1e9);
        const double tf_w10 = flops / (best_w10_ms * 1e9);
        fprintf(stderr, "PASS W10 prefill norm_h shared-input NAX GEMM (0-ULP, R=2048): old=%.3f ms (%.1f TF) -> W10=%.3f ms (%.1f TF, %.1f%% of 121.2 TF NAX peak, %.2fx)\n",
                best_old_ms, tf_old, best_w10_ms, tf_w10, 100.0 * tf_w10 / 121.2, best_old_ms / best_w10_ms);

        ds4_gpu_tensor *pa[] = {xin, xnorm_a, xnorm_b, xnorm_h, r_a, r_b, g_a, g_b, u_a, u_b, ck_a, ck_b, cg_a, cg_b};
        for (unsigned i = 0; i < sizeof(pa) / sizeof(pa[0]); i++) ds4_gpu_tensor_free(pa[i]);
        free(pmap);
    }

    return 1;
}
#endif

static int arm_exit(int argc, char **argv, int ok) {
    if (!ok) fprintf(stderr, "FAIL V4.1 Metal %s\n", argc == 2 ? argv[1] : "default checks");
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--index-decode")) {
        const int ok = ds4_gpu_init() && check_index_decode();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--index-verify-rows")) {
        const int ok = ds4_gpu_init() && check_index_verify_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--bf16w-shapes")) {
        const int ok = ds4_gpu_init() && check_bf16w_shapes();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--held-embed")) {
        const int ok = ds4_gpu_init() && check_held_embed();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--router-bf16w")) {
        const int ok = ds4_gpu_init() && check_router_bf16w();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--e4m3-matvec")) {
        const int ok = ds4_gpu_init() && check_e4m3_matvec();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--prefill-candidates")) {
        const int ok = ds4_gpu_init() && check_prefill_candidates();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--topk-select")) {
        const int ok = ds4_gpu_init() && check_topk_select();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--embedding")) {
        const int ok = ds4_gpu_init() && check_embedding();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--norm-half")) {
        const int ok = ds4_gpu_init() && check_norm_half();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--carry-mask-bound")) {
        const int ok = ds4_gpu_init() && check_carry_mask_bound();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--topk-rows")) {
        const int ok = ds4_gpu_init() && check_topk_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--embedding-rows")) {
        const int ok = ds4_gpu_init() && check_embedding_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--router")) {
        const int ok = ds4_gpu_init() && check_router();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && (!strcmp(argv[1], "--tp-attention") || !strcmp(argv[1], "--nax-attention"))) {
        const int ok = ds4_gpu_init() &&
            (!strcmp(argv[1], "--tp-attention") ? check_tp_attention() : check_nax_attention());
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && (!strcmp(argv[1], "--attention-output") ||
                      !strcmp(argv[1], "--attention-output-large"))) {
        const int ok = ds4_gpu_init() && check_attention_output(
            !strcmp(argv[1], "--attention-output-large"));
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
#ifdef __APPLE__
    if (argc == 2 && !strcmp(argv[1], "--hc-scaled")) {
        const int ok = ds4_gpu_init() && check_hc_scaled();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
#endif
    if (argc == 2 && !strcmp(argv[1], "--router-shared")) {
        const int ok = ds4_gpu_init() && check_router_shared_fused();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--rope-front")) {
        const int ok = ds4_gpu_init() && check_rope_front();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--engram")) {
        const int ok = ds4_gpu_init() && check_engram() && check_engram_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--decode-matvecs")) {
        const int ok = ds4_gpu_init() && check_decode_matvecs();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--kvpack")) {
        const int ok = ds4_gpu_init() && check_kvpack() && check_kvpack_v4();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--q8-tok-rows")) {
        const int ok = ds4_gpu_init() && check_q8_tok_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--q8-pair-rows")) {
        const int ok = ds4_gpu_init() && check_q8_pair_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--qwen-router-rows")) {
        const int ok = ds4_gpu_init() && check_qwen_router_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--q6-tok-rows")) {
        const int ok = ds4_gpu_init() && check_q6_tok_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--shared-q8-tok-rows")) {
        const int ok = ds4_gpu_init() && check_shared_q8_tok_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--qkv-norm-rows")) {
        const int ok = ds4_gpu_init() && check_qkv_norm_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--seam-rows")) {
        const int ok = ds4_gpu_init() && check_seam_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--e4m3-rows")) {
        const int ok = ds4_gpu_init() && check_e4m3_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--attn-rows")) {
        const int ok = ds4_gpu_init() && check_attn_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--attn-sessions")) {
        const int ok = ds4_gpu_init() && check_attn_sessions();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--seam-w32")) {
        const int ok = ds4_gpu_init() && check_seam_w32();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--router-rows")) {
        const int ok = ds4_gpu_init() && check_router_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--routed-rows-tp")) {
        const int ok = ds4_gpu_init() && check_routed_rows_tp();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--routed-rows")) {
        const int ok = ds4_gpu_init() && check_routed_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--dspark-markov")) {
        const int ok = ds4_gpu_init() && check_dspark_markov_bf16();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--formp-bench")) {
        const int ok = ds4_gpu_init() && check_formp_bench();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--tp-rows")) {
        const int ok = ds4_gpu_init() && check_tp_rows_out();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--outb-rows")) {
        const int ok = ds4_gpu_init() && check_outb_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--expand-seam")) {
        const int ok = ds4_gpu_init() && check_seam_v4() && check_expand_seam();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--seam-overlap")) {
        const int ok = ds4_gpu_init() && check_seam_overlap();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--seam")) {
        const int ok = ds4_gpu_init() && check_seam_prev_pre() && check_seam_fold() && check_router_seam_fold();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--router-wide")) {
        const int ok = ds4_gpu_init() && check_router_wide();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--gate-expand")) {
        const int ok = ds4_gpu_init() && check_gate_into_expand();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--attention-gather")) {
        const int ok = ds4_gpu_init() && check_attention_gather();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--routed-spair")) {
        const int ok = ds4_gpu_init() && check_routed_spair();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--router-plan")) {
        const int ok = ds4_gpu_init() && check_router_plan();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--routed-bw")) {
        const int ok = ds4_gpu_init() && check_routed_bw();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--routed-pack2")) {
        const int ok = ds4_gpu_init() && check_routed_pack2();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--decode-fusions")) {
        const int ok = ds4_gpu_init() && check_decode_fusions();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--store-bf16")) {
        const int ok = ds4_gpu_init() && check_store_bf16() && check_store_bf16_qb();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--bf16-linear")) {
        const int ok = ds4_gpu_init() && check_bf16_linear();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--compact-carry")) {
        const int ok = ds4_gpu_init() && check_compact_carry();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--index-pack")) {
        const int ok = ds4_gpu_init() && check_index_keys_packed() && check_comp_kv_packed();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--index-scores")) {
        const int ok = ds4_gpu_init() && check_indexer_batch();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--index-topk")) {
        const int ok = ds4_gpu_init() && check_causal_topk();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--general-topk")) {
        const int ok = ds4_gpu_init() && check_general_topk();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--index-projection")) {
        const int ok = ds4_gpu_init() && check_index_projection();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--overlapped-commit")) {
        const int ok = ds4_gpu_init() && check_overlapped_commit();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--rows-loops")) {
        const int ok = ds4_gpu_init() && check_rows_loops();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--draft-rows")) {
        const int ok = ds4_gpu_init() && check_draft_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--router-shared-rows")) {
        const int ok = ds4_gpu_init() && check_router_shared_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--routed-spair-rows")) {
        const int ok = ds4_gpu_init() && check_routed_spair_rows() && time_routed_spair_rows();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--dfly2")) {
        const int ok = ds4_gpu_init() && check_dfly2_kernels();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--upstream-ports")) {
        const int ok = ds4_gpu_init() && check_upstream_ports();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
#ifdef __APPLE__
    if (argc == 2 && !strcmp(argv[1], "--engram-gather")) {
        const int ok = ds4_gpu_init() && check_engram_gather();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--b8-opt")) {
        const int ok = ds4_gpu_init() && check_batch_opt_parity_and_bench();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--nax-mla")) {
        const int ok = ds4_gpu_init() && check_nax_mla_decode();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--wave5")) {
        const int ok = ds4_gpu_init() && check_wave5_kernels();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
    if (argc == 2 && !strcmp(argv[1], "--w10")) {
        const int ok = ds4_gpu_init() && check_wave10_kernels();
        ds4_gpu_cleanup();
        return arm_exit(argc, argv, ok);
    }
#endif
    if (argc != 1) return 2;
    int ok = ds4_gpu_init() && check_router() && check_quantization() && check_engram() &&
#ifdef __APPLE__
             check_engram_gather() && check_batch_opt_parity_and_bench() && check_nax_mla_decode() &&
             check_wave5_kernels() && check_wave10_kernels() &&
#endif
             check_engram_rows() && check_rope_stride() && check_pool() &&
             check_candidates() && check_sparse_gather() && check_indexer_batch() &&
             check_embedding() && check_embedding_rows() && check_topk_rows() && check_index_projection() && check_general_topk() && check_causal_topk() && check_compact_carry() && check_carry_mask_bound() && check_norm_half() && check_attention_output(false) &&
             check_tp_attention() && check_nax_attention() && check_store_bf16() && check_store_bf16_qb() && check_routed_pack2() && check_attention_gather() && check_gate_into_expand() &&
             check_decode_fusions() && check_router_wide() && check_seam_prev_pre() && check_seam_fold() && check_router_seam_fold() && check_rope_front() && check_router_shared_fused() &&
             check_index_decode() && check_index_keys_packed() && check_comp_kv_packed() && check_topk_select() && check_prefill_candidates() && check_index_verify_rows() && check_e4m3_matvec() && check_router_bf16w() && check_bf16w_shapes() &&
             check_overlapped_commit() && check_held_embed() && check_router_shared_rows() && check_routed_spair_rows() &&
             check_rows_loops() && check_draft_rows() && check_dfly2_kernels() && check_upstream_ports() && time_routed_spair_rows();
    ds4_gpu_cleanup();
    return arm_exit(argc, argv, ok);
}
