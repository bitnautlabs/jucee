#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

#define OUT 24u
#define SENTINEL 12345.0f
#define SENTINEL_FLOATS 64u
#define EPS 1.0e-6f

static int g_failures;
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static float rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((double)(g_rng >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}
static uint16_t f32_to_bf16(float v) {
    uint32_t u; memcpy(&u, &v, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }

static const uint32_t g_dims[] = {16384u, 20480u, 28672u};
#define N_DIMS (sizeof(g_dims) / sizeof(g_dims[0]))
static uint8_t *g_map;
static uint64_t g_map_bytes, g_off[N_DIMS][2];

static float weight_at(uint32_t d, int f16, uint32_t n, uint32_t k) {
    const uint16_t *w = (const uint16_t *)(g_map + g_off[d][f16]);
    const uint64_t i = (uint64_t)n * g_dims[d] + k;
    if (!f16) return bf16_to_f32(w[i]);
    __fp16 h; memcpy(&h, &w[i], 2); return (float)h;
}

static void build(void) {
    uint64_t total = 0;
    for (uint32_t d = 0; d < N_DIMS; d++) for (int f = 0; f < 2; f++) {
        g_off[d][f] = total; total += ((uint64_t)g_dims[d] * OUT * 2u + 4095u) & ~4095ull;
    }
    g_map_bytes = (total + 16383u) & ~16383ull;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); exit(1); }
    for (uint32_t d = 0; d < N_DIMS; d++) {
        const float sc = 4.0f / sqrtf((float)g_dims[d]);
        uint16_t *wb = (uint16_t *)(g_map + g_off[d][0]);
        __fp16 *wh = (__fp16 *)(g_map + g_off[d][1]);
        for (uint64_t i = 0; i < (uint64_t)g_dims[d] * OUT; i++) {
            const float v = rnd() * sc;
            wb[i] = f32_to_bf16(v); wh[i] = (__fp16)v;
        }
    }
}

static bool checked_row(uint32_t r, uint32_t rows) { return r < 16u || r + 40u >= rows || r % 97u == 0u; }

static float *run(uint32_t d, int f16, uint32_t rows, float **xs_out) {
    const uint32_t K = g_dims[d];
    const uint64_t xn = (uint64_t)rows * K, on = (uint64_t)rows * OUT;
    float *xs = malloc(xn * sizeof(float));
    for (uint32_t r = 0; r < rows; r++) {
        const float mag = ldexpf(1.0f, (int)(r % 13u) - 6);
        for (uint32_t k = 0; k < K; k++) xs[(uint64_t)r * K + k] = rnd() * mag;
    }
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(xn * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((on + SENTINEL_FLOATS) * sizeof(float));
    float *got = malloc((on + SENTINEL_FLOATS) * sizeof(float));
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < on; i++) got[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
    int ok = tx && to && ds4_gpu_tensor_write(tx, 0, xs, xn * sizeof(float)) &&
             ds4_gpu_tensor_write(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
    const int took = ok && ds4_gpu_hc_rms_project_rows_tensor(to, tx, g_map, g_map_bytes, g_off[d][f16], !f16,
                                                             K, OUT, rows, EPS);
    if (took) ok = ds4_gpu_tensor_read(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
    if (!ok) { printf("FAIL K %u %s rows %u: a buffer call failed\n", K, f16 ? "f16" : "bf16", rows); g_failures++; }
    ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(to);
    if (!took) { free(got); free(xs); return NULL; }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (got[on + i] != SENTINEL) {
        printf("FAIL K %u %s rows %u: wrote past the output\n", K, f16 ? "f16" : "bf16", rows); g_failures++; break;
    }
    *xs_out = xs;
    return got;
}

static void check(uint32_t d, int f16, uint32_t rows, const float *xs, const float *got) {
    const uint32_t K = g_dims[d];
    uint32_t bad = 0;
    for (uint32_t r = 0; r < rows; r++) {
        if (!checked_row(r, rows)) continue;
        const float *x = xs + (uint64_t)r * K;
        double ss = 0.0;
        for (uint32_t k = 0; k < K; k++) ss += (double)x[k] * x[k];
        const double scale = 1.0 / sqrt(ss / K + EPS);
        for (uint32_t n = 0; n < OUT; n++) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < K; k++) { const double p = (double)x[k] * weight_at(d, f16, n, k); ref += p; mag += fabs(p); }
            ref *= scale; mag *= scale;
            const float g = got[(uint64_t)r * OUT + n];
            if (!isfinite(g) || fabs((double)g - ref) > 1.0e-6 * mag + 1.0e-9) {
                if (bad++ < 3) printf("FAIL K %u %s rows %u: row %u col %u got %.9g, fp64 %.9g (mag %.3g)\n",
                                      K, f16 ? "f16" : "bf16", rows, r, n, g, ref, mag);
            }
        }
    }
    if (bad) g_failures++;
}

int main(void) {
    build();
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) { printf("FAIL: GPU init\n"); return 1; }
    const char *sw = getenv("DS4_HC_PROJECT_ROWS");
    const bool on = !(sw && strcmp(sw, "0") == 0);
    static const uint32_t rows_list[] = {4096, 32, 2048, 33, 3400, 64, 968, 901, 2500};
    uint32_t cases = 0;
    for (uint32_t d = 0; d < N_DIMS; d++) for (int f16 = 0; f16 < 2; f16++) {
        for (uint32_t ri = 0; ri < sizeof(rows_list) / sizeof(rows_list[0]); ri++) {
            const uint32_t rows = rows_list[ri];
            float *xs = NULL, *got = run(d, f16, rows, &xs);
            if (!on) {
                if (got) { printf("FAIL K %u rows %u: taken with DS4_HC_PROJECT_ROWS=0\n", g_dims[d], rows); g_failures++; }
                free(got); free(xs); cases++; continue;
            }
            if (!got) { printf("FAIL K %u %s rows %u: refused\n", g_dims[d], f16 ? "f16" : "bf16", rows); g_failures++; continue; }
            check(d, f16, rows, xs, got);
            free(got); free(xs); cases++;
        }
    }
    if (on) {
        float *xs = NULL, *a = run(0, 0, 15360, &xs);
        if (a) check(0, 0, 15360, xs, a); else { printf("FAIL rows 15360: refused\n"); g_failures++; }
        free(xs); free(a); cases++;
        g_rng = 77; float *x1 = NULL, *b1 = run(0, 1, 968, &x1);
        g_rng = 77; float *x2 = NULL, *b2 = run(0, 1, 968, &x2);
        if (!b1 || !b2 || memcmp(b1, b2, (uint64_t)968 * OUT * sizeof(float)) != 0) {
            printf("FAIL: two calls on the same inputs part in their bits\n"); g_failures++;
        }
        free(x1); free(b1); free(x2); free(b2); cases++;
    }
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)64 * 16448 * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)64 * 32 * sizeof(float));
    const struct { uint32_t k, out, rows; } bad[] = {{16384, 23, 64}, {16384, 32, 64}, {16384, 24, 31}, {16400, 24, 64}};
    for (uint32_t i = 0; i < 4; i++) {
        if (ds4_gpu_hc_rms_project_rows_tensor(to, tx, g_map, g_map_bytes, g_off[0][0], 1, bad[i].k, bad[i].out, bad[i].rows, EPS)) {
            printf("FAIL: took K %u out %u rows %u\n", bad[i].k, bad[i].out, bad[i].rows); g_failures++;
        }
        cases++;
    }
    ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(to);
    printf("%s: %u cases, switch %s\n", g_failures ? "FAILED" : "ok", cases, on ? "on" : "off (every call refused)");
    return g_failures ? 1 : 0;
}
