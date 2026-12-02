#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

#define SENTINEL 12345.0f
static int g_failures;
static uint64_t g_rng = 0x2545f4914f6cdd1dull;
static float rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((double)(g_rng >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}

static void run_case(uint32_t rows, uint32_t heads, uint32_t D, float spread) {
    const uint64_t n = (uint64_t)rows * heads * D;
    float *q = malloc(n * 4), *k = malloc(n * 4), *v = malloc(n * 4), *o = malloc((n + 64) * 4);
    for (uint64_t i = 0; i < n; i++) { q[i] = rnd() * spread; k[i] = rnd() * spread; v[i] = rnd(); }
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < n; i++) o[i] = pf;
    for (uint32_t i = 0; i < 64; i++) o[n + i] = SENTINEL;
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(n * 4), *tk = ds4_gpu_tensor_alloc(n * 4), *tv = ds4_gpu_tensor_alloc(n * 4),
                   *to = ds4_gpu_tensor_alloc((n + 64) * 4);
    const float scale = 1.0f / sqrtf((float)D);
    if (!ds4_gpu_tensor_write(tq, 0, q, n * 4) || !ds4_gpu_tensor_write(tk, 0, k, n * 4) ||
        !ds4_gpu_tensor_write(tv, 0, v, n * 4) || !ds4_gpu_tensor_write(to, 0, o, (n + 64) * 4) ||
        !ds4_gpu_vision_attention_tensor(to, tq, tk, tv, rows, heads, D, scale) ||
        !ds4_gpu_tensor_read(to, 0, o, (n + 64) * 4)) {
        printf("FAIL rows %u D %u: the call failed\n", rows, D); g_failures++;
        goto done;
    }
    for (uint32_t i = 0; i < 64; i++) if (o[n + i] != SENTINEL) { printf("FAIL rows %u D %u: wrote past the output\n", rows, D); g_failures++; break; }
    for (uint64_t i = 0; i < n; i++) if (!isfinite(o[i])) { printf("FAIL rows %u D %u: element %llu unwritten or not finite\n", rows, D, (unsigned long long)i); g_failures++; goto done; }
    double worst = 0.0;
    uint32_t bad = 0;
    double *sc = malloc((uint64_t)rows * sizeof(double));
    for (uint32_t r = 0; r < rows; r = r < 40u ? r + 1u : (r + 40u >= rows ? r + 1u : r + 997u)) {
        for (uint32_t h = 0; h < heads; h++) {
            const float *qr = q + ((uint64_t)r * heads + h) * D;
            double mx = -INFINITY, den = 0.0;
            for (uint32_t key = 0; key < rows; key++) {
                const float *kr = k + ((uint64_t)key * heads + h) * D;
                double s = 0.0; for (uint32_t d = 0; d < D; d++) s += (double)qr[d] * kr[d];
                sc[key] = s * scale; if (sc[key] > mx) mx = sc[key];
            }
            for (uint32_t key = 0; key < rows; key++) { sc[key] = exp(sc[key] - mx); den += sc[key]; }
            for (uint32_t d = 0; d < D; d++) {
                double acc = 0.0;
                for (uint32_t key = 0; key < rows; key++) acc += sc[key] * v[((uint64_t)key * heads + h) * D + d];
                acc /= den;
                const double err = fabs((double)o[((uint64_t)r * heads + h) * D + d] - acc);
                if (err > worst) worst = err;
                if (err > 2.0e-5 + 1.0e-5 * fabs(acc) && bad++ < 3)
                    printf("FAIL rows %u D %u: row %u head %u dim %u got %.9g, fp64 %.9g\n", rows, D, r, h, d,
                           o[((uint64_t)r * heads + h) * D + d], acc);
            }
        }
    }
    if (bad) g_failures++;
    printf("  rows %5u heads %2u D %u spread %.0f: worst |err| %.2e%s\n", rows, heads, D, spread, worst, bad ? "  FAIL" : "");
    free(sc);
done:
    ds4_gpu_tensor_free(tq); ds4_gpu_tensor_free(tk); ds4_gpu_tensor_free(tv); ds4_gpu_tensor_free(to);
    free(q); free(k); free(v); free(o);
}

static void bench(void) {
    const uint32_t rows = 12560, heads = 16, D = 64;
    const uint64_t n = (uint64_t)rows * heads * D;
    float *x = malloc(n * 4); for (uint64_t i = 0; i < n; i++) x[i] = rnd();
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n * 4), *o = ds4_gpu_tensor_alloc(n * 4);
    ds4_gpu_tensor_write(t, 0, x, n * 4);
    double best = 1e9;
    for (int i = 0; i < 6; i++) {
        (void)ds4_gpu_take_busy_ms();
        ds4_gpu_begin_commands();
        ds4_gpu_vision_attention_tensor(o, t, t, t, rows, heads, D, 0.125f);
        ds4_gpu_end_commands();
        const double ms = ds4_gpu_take_busy_ms();
        if (i > 0 && ms < best) best = ms;
    }
    const double flop = 4.0 * rows * (double)rows * heads * D;
    printf("bench: %u rows x %u heads x %u: %.2f ms (%.1f TFLOPS); 24 layers %.0f ms\n", rows, heads, D, best, flop / (best * 1e-3) / 1e12, 24 * best);
}

int main(int argc, char **argv) {
    if (!ds4_gpu_init()) { printf("FAIL: GPU init\n"); return 1; }
    if (argc > 1 && !strcmp(argv[1], "--bench")) { bench(); return 0; }
    const uint32_t rows[] = {1, 7, 8, 31, 32, 33, 100, 1024, 4097, 12545};
    for (uint32_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        run_case(rows[i], 16, 64, 1.0f);
        run_case(rows[i], 16, 72, 1.0f);
    }
    run_case(300, 4, 64, 6.0f);
    run_case(300, 4, 72, 6.0f);
    printf("%s\n", g_failures ? "FAILED" : "ok");
    return g_failures ? 1 : 0;
}
