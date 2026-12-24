#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum { H = 32, D = 128, POOL = 4, SENTINEL_FLOATS = 64 };
#define SENTINEL 12345.0f

static int g_failures;
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static float rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((double)(g_rng >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}
static float as_half(float v) { return (float)(__fp16)v; }
static uint64_t fnv1a(const void *p, uint64_t n) {
    const unsigned char *b = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint64_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

static void check(uint32_t T, uint32_t rows, uint32_t pos0) {
    const uint64_t qn = (uint64_t)T * H * D, wn = (uint64_t)T * H, kn = (uint64_t)rows * D, sn = (uint64_t)T * rows;
    float *q = malloc(qn * 4), *w = malloc(wn * 4), *k = malloc(kn * 4), *s = malloc((sn + SENTINEL_FLOATS) * 4);
    __fp16 *kh = malloc(kn * 2);
    for (uint64_t i = 0; i < qn; i++) q[i] = rnd();
    for (uint64_t i = 0; i < wn; i++) w[i] = rnd();
    for (uint64_t i = 0; i < kn; i++) { k[i] = rnd(); kh[i] = (__fp16)k[i]; }
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < sn; i++) s[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) s[sn + i] = SENTINEL;
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(qn * 4), *tw = ds4_gpu_tensor_alloc(wn * 4);
    ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc(kn * 2), *ts = ds4_gpu_tensor_alloc((sn + SENTINEL_FLOATS) * 4);
    const float scale = 1.0f / sqrtf((float)D);
    if (!tq || !tw || !tk || !ts ||
        !ds4_gpu_tensor_write(tq, 0, q, qn * 4) || !ds4_gpu_tensor_write(tw, 0, w, wn * 4) ||
        !ds4_gpu_tensor_write(tk, 0, kh, kn * 2) || !ds4_gpu_tensor_write(ts, 0, s, (sn + SENTINEL_FLOATS) * 4) ||
        !ds4_gpu_core_indexer_scores_batch_tensor(ts, tq, tw, tk, rows, T, pos0, POOL, H, D, scale, true) ||
        !ds4_gpu_tensor_read(ts, 0, s, (sn + SENTINEL_FLOATS) * 4)) {
        printf("FAIL T=%u rows=%u: the call failed\n", T, rows); g_failures++; return;
    }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (s[sn + i] != SENTINEL) {
        printf("FAIL T=%u rows=%u: wrote past the scores\n", T, rows); g_failures++; break;
    }
    uint32_t bad = 0;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t visible = (pos0 + t + 1u) / POOL; if (visible > rows) visible = rows;
        const bool full = t < 8u || t + 8u >= T || t % 61u == 0u;
        for (uint32_t r = 0; r < rows; r++) {
            const float got = s[(uint64_t)t * rows + r];
            if (r >= visible) {
                if (!(isinf(got) && got < 0.0f)) { if (bad++ < 3) printf("FAIL T=%u: token %u row %u should be -inf, got %g\n", T, t, r, got); }
                continue;
            }
            if (!full && r % 7u != 0u && r + 1u != visible) continue;
            double ref = 0.0, mag = 0.0;
            for (uint32_t h = 0; h < H; h++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; d++)
                    dot += (double)as_half(q[((uint64_t)t * H + h) * D + d]) * (double)(float)kh[(uint64_t)r * D + d];
                const double term = fmax(dot * scale, 0.0) * w[(uint64_t)t * H + h];
                ref += term; mag += fabs(dot * scale * w[(uint64_t)t * H + h]);
            }
            if (!isfinite(got) || fabs((double)got - ref) > mag / 1024.0 + 1e-6) {
                if (bad++ < 3) printf("FAIL T=%u rows=%u: token %u row %u got %.7g, fp64 %.7g (mag %.3g)\n", T, rows, t, r, got, ref, mag);
            }
        }
    }
    if (bad) g_failures++;
    else printf("  T=%u rows=%u pos0=%u ok, scores %016llx\n", T, rows, pos0,
                (unsigned long long)fnv1a(s, sn * 4));
    ds4_gpu_tensor_free(tq); ds4_gpu_tensor_free(tw); ds4_gpu_tensor_free(tk); ds4_gpu_tensor_free(ts);
    free(q); free(w); free(k); free(kh); free(s);
}

static void check_rows(uint32_t T, uint32_t rows, uint32_t pos0) {
    const uint64_t qn = (uint64_t)T * H * D, wn = (uint64_t)T * H, kn = (uint64_t)rows * D, sn = (uint64_t)T * rows;
    float *q = malloc(qn * 4), *w = malloc(wn * 4), *s = malloc((sn + SENTINEL_FLOATS) * 4), *one = malloc((uint64_t)rows * 4);
    __fp16 *kh = malloc(kn * 2);
    for (uint64_t i = 0; i < qn; i++) q[i] = rnd();
    for (uint64_t i = 0; i < wn; i++) w[i] = rnd();
    for (uint64_t i = 0; i < kn; i++) kh[i] = (__fp16)rnd();
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < sn; i++) s[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) s[sn + i] = SENTINEL;
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(qn * 4), *tw = ds4_gpu_tensor_alloc(wn * 4);
    ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc(kn * 2), *ts = ds4_gpu_tensor_alloc((sn + SENTINEL_FLOATS) * 4);
    ds4_gpu_tensor *tq1 = ds4_gpu_tensor_alloc((uint64_t)H * D * 4), *tw1 = ds4_gpu_tensor_alloc(H * 4);
    ds4_gpu_tensor *t1 = ds4_gpu_tensor_alloc((uint64_t)rows * 4);
    const float scale = 1.0f / sqrtf((float)(D * H));
    if (!tq || !tw || !tk || !ts || !tq1 || !tw1 || !t1 ||
        !ds4_gpu_tensor_write(tq, 0, q, qn * 4) || !ds4_gpu_tensor_write(tw, 0, w, wn * 4) ||
        !ds4_gpu_tensor_write(tk, 0, kh, kn * 2) || !ds4_gpu_tensor_write(ts, 0, s, (sn + SENTINEL_FLOATS) * 4) ||
        !ds4_gpu_core_indexer_scores_batch_tensor(ts, tq, tw, tk, rows, T, pos0, POOL, H, D, scale, true) ||
        !ds4_gpu_tensor_read(ts, 0, s, (sn + SENTINEL_FLOATS) * 4)) {
        printf("FAIL rows T=%u rows=%u: the call failed\n", T, rows); g_failures++; return;
    }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (s[sn + i] != SENTINEL) {
        printf("FAIL rows T=%u rows=%u: wrote past the scores\n", T, rows); g_failures++; break;
    }
    uint32_t bad = 0;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t visible = (pos0 + t + 1u) / POOL; if (visible > rows) visible = rows;
        if (visible == 0 ||
            !ds4_gpu_tensor_write(tq1, 0, q + (uint64_t)t * H * D, (uint64_t)H * D * 4) ||
            !ds4_gpu_tensor_write(tw1, 0, w + (uint64_t)t * H, H * 4) ||
            !ds4_gpu_core_indexer_score_one_tensor(t1, tq1, tw1, tk, visible, H, D, scale, true) ||
            !ds4_gpu_tensor_read(t1, 0, one, (uint64_t)visible * 4)) {
            printf("FAIL rows T=%u: one-row decode's call failed for token %u\n", T, t); g_failures++; return;
        }
        for (uint32_t r = 0; r < rows; r++) {
            const float got = s[(uint64_t)t * rows + r];
            if (r >= visible) {
                if (!(isinf(got) && got < 0.0f) && bad++ < 3) printf("FAIL rows T=%u: token %u row %u should be -inf, got %g\n", T, t, r, got);
                continue;
            }
            if (memcmp(&got, &one[r], 4) != 0 && bad++ < 3)
                printf("FAIL rows T=%u rows=%u: token %u row %u got %.9g, one-row decode %.9g\n", T, rows, t, r, got, one[r]);
        }
    }
    if (bad) g_failures++;
    else printf("  rows T=%u rows=%u pos0=%u: one-row decode's bits\n", T, rows, pos0);
    ds4_gpu_tensor_free(tq); ds4_gpu_tensor_free(tw); ds4_gpu_tensor_free(tk); ds4_gpu_tensor_free(ts);
    ds4_gpu_tensor_free(tq1); ds4_gpu_tensor_free(tw1); ds4_gpu_tensor_free(t1);
    free(q); free(w); free(kh); free(s); free(one);
}

static bool score_arm(bool skip, ds4_gpu_tensor *ts, ds4_gpu_tensor *tq, ds4_gpu_tensor *tw, ds4_gpu_tensor *tk,
                      float *s, uint64_t sn, uint32_t T, uint32_t rows, uint32_t pos0) {
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < sn; i++) s[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) s[sn + i] = SENTINEL;
    if (skip) unsetenv("DS4_METAL_DISABLE_INDEXER_SCORES_SKIP");
    else setenv("DS4_METAL_DISABLE_INDEXER_SCORES_SKIP", "1", 1);
    const float scale = 1.0f / sqrtf((float)(D * H));
    const bool ok = ds4_gpu_tensor_write(ts, 0, s, (sn + SENTINEL_FLOATS) * 4) &&
                    ds4_gpu_core_indexer_scores_batch_tensor(ts, tq, tw, tk, rows, T, pos0, POOL, H, D, scale, true) &&
                    ds4_gpu_tensor_read(ts, 0, s, (sn + SENTINEL_FLOATS) * 4);
    unsetenv("DS4_METAL_DISABLE_INDEXER_SCORES_SKIP");
    return ok;
}

static void check_skip(uint32_t T, uint32_t rows, uint32_t pos0) {
    const uint64_t qn = (uint64_t)T * H * D, wn = (uint64_t)T * H, kn = (uint64_t)rows * D, sn = (uint64_t)T * rows;
    float *q = malloc(qn * 4), *w = malloc(wn * 4);
    float *got = malloc((sn + SENTINEL_FLOATS) * 4), *want = malloc((sn + SENTINEL_FLOATS) * 4);
    __fp16 *kh = malloc(kn * 2);
    for (uint64_t i = 0; i < qn; i++) q[i] = rnd();
    for (uint64_t i = 0; i < wn; i++) w[i] = rnd();
    for (uint64_t i = 0; i < kn; i++) kh[i] = (__fp16)rnd();
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(qn * 4), *tw = ds4_gpu_tensor_alloc(wn * 4);
    ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc(kn * 2), *ts = ds4_gpu_tensor_alloc((sn + SENTINEL_FLOATS) * 4);
    if (!q || !w || !got || !want || !kh || !tq || !tw || !tk || !ts ||
        !ds4_gpu_tensor_write(tq, 0, q, qn * 4) || !ds4_gpu_tensor_write(tw, 0, w, wn * 4) ||
        !ds4_gpu_tensor_write(tk, 0, kh, kn * 2) ||
        !score_arm(false, ts, tq, tw, tk, want, sn, T, rows, pos0) ||
        !score_arm(true, ts, tq, tw, tk, got, sn, T, rows, pos0)) {
        printf("FAIL skip T=%u rows=%u pos0=%u: the call failed\n", T, rows, pos0); exit(1);
    }
    for (uint64_t i = 0; i < sn + SENTINEL_FLOATS; i++) {
        uint32_t g, v; memcpy(&g, &got[i], 4); memcpy(&v, &want[i], 4);
        if (g != v || (i < sn && g == 0x7fc0deadu)) {
            printf("FAIL skip T=%u rows=%u pos0=%u: token %llu row %llu got 0x%08x, want 0x%08x\n", T, rows, pos0,
                   (unsigned long long)(i / rows), (unsigned long long)(i % rows), g, v);
            exit(1);
        }
    }
    printf("  skip T=%u rows=%u pos0=%u: the full scorer's bits\n", T, rows, pos0);
    ds4_gpu_tensor_free(tq); ds4_gpu_tensor_free(tw); ds4_gpu_tensor_free(tk); ds4_gpu_tensor_free(ts);
    free(q); free(w); free(got); free(want); free(kh);
}

int main(void) {
    if (!ds4_gpu_init()) { printf("FAIL: GPU init\n"); return 1; }
    check(40, 620, 2397);
    check(300, 1090, 3998);
    check(4113, 1041, 2);
    check_rows(1, 2047, 8187);
    check_rows(2, 2047, 8186);
    check_rows(3, 8190, 32757);
    check_rows(5, 8190, 32758);
    check_rows(7, 2047, 8180);
    check_skip(4096, 1024, 0);
    check_skip(4096, 2048, 4096);
    check_skip(4096, 8192, 28672);
    check_skip(3300, 7993, 28672);
    check_skip(4096, 16384, 61440);
    check_skip(100, 2050, 8100);
    check_skip(33, 1041, 4131);
    printf("%s: glm indexer scores on the tensor units and for verify rows\n", g_failures ? "FAILED" : "ok");
    return g_failures ? 1 : 0;
}
