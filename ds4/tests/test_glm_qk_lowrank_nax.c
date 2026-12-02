#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) { (void)fp; return false; }

#define ROLLBACK_ENV "DS4_METAL_DISABLE_GLM_QK_LOWRANK_NAX"
enum { H = 64, LORA = 512, NOPE = 192, Q8 = 8 };
static int g_failures;
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static float rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((g_rng >> 40) & 0xffffffu) / 16777216.0f * 2.0f - 1.0f;
}

static uint8_t *g_map;
static uint64_t g_map_bytes;
static const uint64_t g_row_bytes = (NOPE / 32) * 34;

static void build_map(void) {
    g_map_bytes = ((uint64_t)H * LORA * g_row_bytes + 16384 + 16383) / 16384 * 16384;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); exit(1); }
    uint8_t *p = g_map + 16384;
    for (uint64_t b = 0; b < (uint64_t)H * LORA * (NOPE / 32); b++, p += 34) {
        __fp16 d = (__fp16)(0.002f * (1.0f + 0.5f * rnd()));
        memcpy(p, &d, 2);
        for (int i = 0; i < 32; i++) p[2 + i] = (uint8_t)(int8_t)(127.0f * rnd());
    }
}

static float *run(uint32_t T, uint32_t qk_dim, const float *q, bool rollback) {
    if (rollback) setenv(ROLLBACK_ENV, "1", 1); else unsetenv(ROLLBACK_ENV);
    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc((uint64_t)T * H * qk_dim * 4);
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)T * H * LORA * 4);
    ds4_gpu_tensor_write(tq, 0, q, (uint64_t)T * H * qk_dim * 4);
    float *o = NULL;
    if (ds4_gpu_glm_qk_lowrank_typed_batch_tensor(to, tq, g_map, g_map_bytes, 16384, Q8,
                                                  T, H, LORA, NOPE, qk_dim)) {
        o = malloc((size_t)T * H * LORA * 4);
        ds4_gpu_tensor_read(to, 0, o, (uint64_t)T * H * LORA * 4);
    }
    ds4_gpu_tensor_free(tq);
    ds4_gpu_tensor_free(to);
    unsetenv(ROLLBACK_ENV);
    return o;
}

static void check(uint32_t T, uint32_t qk_dim, bool expect_tensor, const char *what) {
    float *q = malloc((size_t)T * H * qk_dim * 4);
    for (uint64_t i = 0; i < (uint64_t)T * H * qk_dim; i++) q[i] = rnd();
    float *ref = run(T, qk_dim, q, true), *got = run(T, qk_dim, q, false);
    if (!ref || !got) { fprintf(stderr, "FAIL %s: a call errored\n", what); g_failures++; goto done; }
    bool differs = false;
    for (uint64_t r = 0; r < (uint64_t)T * H; r++) {
        double mag = 0, err = 0;
        for (uint32_t j = 0; j < LORA; j++) {
            const float a = ref[r * LORA + j], g = got[r * LORA + j];
            if (!isfinite(g)) { err = INFINITY; break; }
            mag = fmax(mag, fabs(a));
            err = fmax(err, fabs((double)g - a));
            if (a != g) differs = true;
        }
        if (!(err <= 1e-3 * mag + 1e-6)) {
            fprintf(stderr, "FAIL %s: token %llu head %llu error %.3g against magnitude %.3g\n",
                    what, (unsigned long long)(r / H), (unsigned long long)(r % H), err, mag);
            g_failures++;
            break;
        }
    }
    if (expect_tensor && !differs) {
        fprintf(stderr, "FAIL %s: the tensor path did not run: bit for bit the simdgroup kernel\n", what);
        g_failures++;
    }
done:
    free(q); free(ref); free(got);
}

static void verify_rows_equal(uint32_t qk_dim) {
    for (uint32_t T = 1; T <= 8; T++) {
        float *q = malloc((size_t)T * H * qk_dim * 4);
        for (uint64_t i = 0; i < (uint64_t)T * H * qk_dim; i++) q[i] = rnd();
        ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc((uint64_t)T * H * qk_dim * 4);
        ds4_gpu_tensor *tr = ds4_gpu_tensor_alloc((uint64_t)T * H * LORA * 4);
        ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)H * LORA * 4);
        ds4_gpu_tensor_write(tq, 0, q, (uint64_t)T * H * qk_dim * 4);
        float *rows = malloc((size_t)T * H * LORA * 4), *one = malloc((size_t)H * LORA * 4);
        for (uint64_t i = 0; i < (uint64_t)T * H * LORA; i++) { uint32_t nan = 0x7fc00001u; memcpy(&rows[i], &nan, 4); }
        ds4_gpu_tensor_write(tr, 0, rows, (uint64_t)T * H * LORA * 4);
        int equal = ds4_gpu_glm_qk_lowrank_rows_typed_tensor(tr, tq, g_map, g_map_bytes, 16384, Q8,
                                                              H, LORA, NOPE, qk_dim, T) != 0;
        if (equal) ds4_gpu_tensor_read(tr, 0, rows, (uint64_t)T * H * LORA * 4);
        for (uint32_t r = 0; equal && r < T; r++) {
            ds4_gpu_tensor *qv = ds4_gpu_tensor_view(tq, (uint64_t)r * H * qk_dim * 4, (uint64_t)H * qk_dim * 4);
            if (!qv || !ds4_gpu_glm_qk_lowrank_typed_tensor(to, qv, g_map, g_map_bytes, 16384, Q8,
                                                             H, LORA, NOPE, qk_dim)) equal = 0;
            if (qv) ds4_gpu_tensor_free(qv);
            ds4_gpu_tensor_read(to, 0, one, (uint64_t)H * LORA * 4);
            if (equal && memcmp(one, rows + (uint64_t)r * H * LORA, (size_t)H * LORA * 4) != 0) equal = 0;
        }
        if (!equal) {
            fprintf(stderr, "FAIL verify rows: %u rows in one dispatch are not the one-row call's bits\n", T);
            g_failures++;
        }
        free(q); free(rows); free(one);
        ds4_gpu_tensor_free(tq); ds4_gpu_tensor_free(tr); ds4_gpu_tensor_free(to);
    }
    if (!g_failures) printf("verify rows 1-8 in one dispatch: each row the one-row call's bits, ok\n");
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    build_map();
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) return 1;
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        const uint32_t T = 2048, qd = NOPE;
        ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc((uint64_t)T * H * qd * 4);
        ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)T * H * LORA * 4);
        for (int m = 0; m < 2; m++) {
            if (m) unsetenv(ROLLBACK_ENV); else setenv(ROLLBACK_ENV, "1", 1);
            ds4_gpu_glm_qk_lowrank_typed_batch_tensor(to, tq, g_map, g_map_bytes, 16384, Q8, T, H, LORA, NOPE, qd);
            ds4_gpu_begin_commands();
            const double t0 = now_s();
            for (int i = 0; i < 5; i++)
                ds4_gpu_glm_qk_lowrank_typed_batch_tensor(to, tq, g_map, g_map_bytes, 16384, Q8, T, H, LORA, NOPE, qd);
            ds4_gpu_end_commands();
            printf("bench %-10s 2048 tokens x 64 heads: %7.2f ms\n", m ? "tensor" : "simdgroup",
                   (now_s() - t0) / 5 * 1e3);
        }
        unsetenv(ROLLBACK_ENV);
        return 0;
    }
    check(2048, NOPE, true, "2048 tokens, qk_dim 192");
    check(256, 256, true, "256 tokens, qk_dim 256 with a rope tail");
    check(300, NOPE, true, "300 tokens (9 tiles and 12 more)");
    check(17, NOPE, false, "17 tokens (no whole tile)");
    verify_rows_equal(256);
    if (g_failures) { fprintf(stderr, "%d failure(s)\n", g_failures); return 1; }
    printf("glm qk low-rank on the tensor units: matches the simdgroup kernel, ok\n");
    return 0;
}
