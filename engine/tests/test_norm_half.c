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

#define SENTINEL 12345.0f
#define SENTINEL_HALVES 128u

static int g_failures;
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static float rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((double)(g_rng >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}

int main(void) {
    static const uint32_t widths[] = {4096u, 6144u, 7168u};
    static const uint32_t rows_list[] = {1u, 9u, 32u, 33u, 901u, 2048u, 3400u, 4096u};
    const uint64_t map_bytes = 16384;
    float *wmap = mmap(NULL, map_bytes * 4u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (wmap == MAP_FAILED) { perror("mmap"); return 1; }
    for (uint32_t i = 0; i < 7168u; i++) wmap[i] = 0.5f + rnd();
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(wmap, map_bytes * 4u)) { printf("FAIL: GPU init\n"); return 1; }
    uint32_t cases = 0;
    for (uint32_t wi = 0; wi < 3; wi++) for (uint32_t ri = 0; ri < 8; ri++) {
        const uint32_t n = widths[wi], rows = rows_list[ri];
        const uint64_t ne = (uint64_t)n * rows;
        float *xs = malloc(ne * sizeof(float));
        for (uint64_t i = 0; i < ne; i++) xs[i] = rnd() * ldexpf(1.0f, (int)((i / n) % 9u) - 4);
        float *ref = malloc((ne + 64u) * sizeof(float)), *got = malloc((ne + 64u) * sizeof(float));
        uint16_t *gh = malloc((ne + SENTINEL_HALVES) * sizeof(uint16_t));
        const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
        for (uint64_t i = 0; i < ne; i++) { ref[i] = pf; got[i] = pf; gh[i] = 0x7e01u; }
        for (uint32_t i = 0; i < 64u; i++) { ref[ne + i] = SENTINEL; got[ne + i] = SENTINEL; }
        for (uint32_t i = 0; i < SENTINEL_HALVES; i++) gh[ne + i] = 0x1234u;
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(ne * sizeof(float));
        ds4_gpu_tensor *tr = ds4_gpu_tensor_alloc((ne + 64u) * sizeof(float));
        ds4_gpu_tensor *tg = ds4_gpu_tensor_alloc((ne + 64u) * sizeof(float));
        ds4_gpu_tensor *th = ds4_gpu_tensor_alloc((ne + SENTINEL_HALVES) * sizeof(uint16_t));
        int ok = tx && tr && tg && th &&
                 ds4_gpu_tensor_write(tx, 0, xs, ne * sizeof(float)) &&
                 ds4_gpu_tensor_write(tr, 0, ref, (ne + 64u) * sizeof(float)) &&
                 ds4_gpu_tensor_write(tg, 0, got, (ne + 64u) * sizeof(float)) &&
                 ds4_gpu_tensor_write(th, 0, gh, (ne + SENTINEL_HALVES) * sizeof(uint16_t)) &&
                 ds4_gpu_rms_norm_weight_rows_tensor(tr, tx, wmap, map_bytes * 4u, 0, n, rows, 1.0e-6f) &&
                 ds4_gpu_rms_norm_weight_rows_half_tensor(tg, th, tx, wmap, map_bytes * 4u, 0, n, rows, 1.0e-6f) &&
                 ds4_gpu_tensor_read(tr, 0, ref, (ne + 64u) * sizeof(float)) &&
                 ds4_gpu_tensor_read(tg, 0, got, (ne + 64u) * sizeof(float)) &&
                 ds4_gpu_tensor_read(th, 0, gh, (ne + SENTINEL_HALVES) * sizeof(uint16_t));
        if (!ok) { printf("FAIL n %u rows %u: a call failed\n", n, rows); g_failures++; }
        uint64_t bad_f = 0, bad_h = 0, first_f = ne, first_h = ne;
        for (uint64_t i = 0; i < ne; i++) {
            uint32_t a, b; memcpy(&a, &ref[i], 4); memcpy(&b, &got[i], 4);
            if (a != b || !isfinite(got[i])) { if (!bad_f++) first_f = i; }
            const __fp16 want = (__fp16)got[i]; uint16_t wb; memcpy(&wb, &want, 2);
            if (gh[i] != wb) { if (!bad_h++) first_h = i; }
        }
        if (bad_f) { printf("FAIL n %u rows %u: %llu floats part from the weighted kernel's (first at row %llu col %llu)\n",
                            n, rows, (unsigned long long)bad_f, (unsigned long long)(first_f / n), (unsigned long long)(first_f % n)); g_failures++; }
        if (bad_h) { printf("FAIL n %u rows %u: %llu halves are not the floats converted (first at row %llu col %llu)\n",
                            n, rows, (unsigned long long)bad_h, (unsigned long long)(first_h / n), (unsigned long long)(first_h % n)); g_failures++; }
        for (uint32_t i = 0; i < 64u; i++) if (got[ne + i] != SENTINEL) { printf("FAIL n %u rows %u: wrote past the floats\n", n, rows); g_failures++; break; }
        for (uint32_t i = 0; i < SENTINEL_HALVES; i++) if (gh[ne + i] != 0x1234u) { printf("FAIL n %u rows %u: wrote past the halves\n", n, rows); g_failures++; break; }
        ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(tr); ds4_gpu_tensor_free(tg); ds4_gpu_tensor_free(th);
        free(xs); free(ref); free(got); free(gh);
        cases++;
    }
    printf("%s: %u cases, the floats and their halves bit for bit\n", g_failures ? "FAILED" : "ok", cases);
    return g_failures ? 1 : 0;
}
