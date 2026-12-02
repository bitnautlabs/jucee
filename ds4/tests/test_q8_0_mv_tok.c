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

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

#define ROLLBACK_ENV "DS4_METAL_DISABLE_Q8_MV_TOK"
#define SENTINEL 12345.0f
#define TYPE_Q8_0 8u

static int g_failures;
static uint64_t g_rng = 0x2545f4914f6cdd1dull;

static float rnd(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((g_rng >> 40) & 0xffffffu) / 16777216.0f * 2.0f - 1.0f;
}

static uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static float f16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

typedef struct { uint32_t in, out; const char *name; } shape;

static const shape g_shapes[] = {
    {4096, 8192, "kda_q/k/v"},
    {8192, 4096, "kda_output"},
    {4096, 154880, "output head"},
    {4096, 2048, "shared expert"},
    {96, 5, "three blocks, odd rows"},
    {4128, 7, "129 blocks, odd rows"},
};
#define N_SHAPES (sizeof(g_shapes) / sizeof(g_shapes[0]))

static uint8_t *g_map;
static uint64_t g_map_bytes;
static uint64_t g_off[N_SHAPES];

static void build_map(void) {
    uint64_t off = 4096;
    for (uint32_t s = 0; s < N_SHAPES; s++) {
        off = (off + 4095) / 4096 * 4096;
        g_off[s] = off;
        off += (uint64_t)g_shapes[s].out * (g_shapes[s].in / 32u) * 34u;
    }
    g_map_bytes = (off + 4096 + 16383) / 16384 * 16384;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); exit(1); }
    for (uint32_t s = 0; s < N_SHAPES; s++) {
        uint8_t *p = g_map + g_off[s];
        const uint64_t blocks = (uint64_t)g_shapes[s].out * (g_shapes[s].in / 32u);
        for (uint64_t b = 0; b < blocks; b++, p += 34) {
            const uint16_t d = f32_to_f16(0.0004f * (1.0f + 0.5f * rnd()));
            memcpy(p, &d, 2);
            for (int i = 0; i < 32; i++) p[2 + i] = (uint8_t)(int8_t)(127.0f * rnd());
        }
    }
}

static double weight(uint32_t s, uint32_t row, uint32_t k) {
    const uint8_t *b = g_map + g_off[s] + ((uint64_t)row * (g_shapes[s].in / 32u) + k / 32u) * 34u;
    uint16_t d;
    memcpy(&d, b, 2);
    return (double)f16_to_f32(d) * (double)(int8_t)b[2 + k % 32u];
}

static int call(uint32_t s, const float *x, uint32_t rows, float *out) {
    const shape *sh = &g_shapes[s];
    const uint64_t out_floats = (uint64_t)rows * sh->out;
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * sh->in * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((out_floats + 64) * sizeof(float));
    for (uint64_t i = 0; i < out_floats + 64; i++) out[i] = SENTINEL;
    int ok = tx && to &&
        ds4_gpu_tensor_write(tx, 0, x, (uint64_t)rows * sh->in * sizeof(float)) &&
        ds4_gpu_tensor_write(to, 0, out, (out_floats + 64) * sizeof(float)) &&
        ds4_gpu_matmul_quant_tensor(to, g_map, g_map_bytes, g_off[s], TYPE_Q8_0,
                                    sh->in, sh->out, tx, rows) &&
        ds4_gpu_tensor_read(to, 0, out, (out_floats + 64) * sizeof(float));
    ds4_gpu_tensor_free(tx);
    ds4_gpu_tensor_free(to);
    return ok;
}

static void check(uint32_t s, uint32_t rows, bool rollback) {
    const shape *sh = &g_shapes[s];
    const char *mode = rollback ? "rollback" : "tok";
    float *x = malloc((size_t)rows * sh->in * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)rows * sh->in; i++) x[i] = rnd();
    float *got = malloc(((size_t)rows * sh->out + 64) * sizeof(float));
    float *one = malloc(((size_t)sh->out + 64) * sizeof(float));
    if (!call(s, x, rows, got)) {
        fprintf(stderr, "FAIL %s rows=%u (%s): the call returned an error\n", sh->name, rows, mode);
        g_failures++;
        goto done;
    }
    for (uint32_t i = 0; i < 64; i++) {
        if (got[(uint64_t)rows * sh->out + i] != SENTINEL) {
            fprintf(stderr, "FAIL %s rows=%u (%s): wrote past the last output\n", sh->name, rows, mode);
            g_failures++;
            break;
        }
    }
    const bool full = sh->out <= 8192u;
    for (uint32_t t = 0; t < rows; t++) {
        if (!rollback && rows > 1) {
            unsetenv(ROLLBACK_ENV);
            if (!call(s, x + (uint64_t)t * sh->in, 1, one) ||
                memcmp(one, got + (uint64_t)t * sh->out, (size_t)sh->out * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL %s rows=%u: token %u is not bit for bit the one-token call\n",
                        sh->name, rows, t);
                g_failures++;
                goto done;
            }
        }
        for (uint32_t o = 0; o < sh->out; o += full ? 1u : 997u) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < sh->in; k++) {
                const double p = weight(s, o, k) * (double)x[(uint64_t)t * sh->in + k];
                ref += p;
                mag += fabs(p);
            }
            const float g = got[(uint64_t)t * sh->out + o];
            const double rel = rollback && (sh->in % 128u) != 0u ? 2e-3 : 1e-5;
            if (!isfinite(g) || fabs((double)g - ref) > rel * mag + 1e-6) {
                fprintf(stderr, "FAIL %s rows=%u (%s): token %u row %u got %.9g, fp64 %.9g\n",
                        sh->name, rows, mode, t, o, g, ref);
                g_failures++;
                goto done;
            }
        }
    }
done:
    free(x);
    free(got);
    free(one);
}

static void check_strided(uint32_t s, uint32_t rows) {
    const shape *sh = &g_shapes[s];
    const uint32_t stride = sh->out + 37u;
    const uint64_t k_off = sh->in >= 128u ? 32u : 0u;
    const uint64_t k_cnt = sh->in - 2u * k_off;
    const uint64_t floats = (uint64_t)(rows - 1u) * stride + sh->out + 64u;
    const uint64_t one_floats = (uint64_t)sh->out + 64u;
    float *x = malloc((size_t)rows * sh->in * sizeof(float));
    float *got = malloc(floats * sizeof(float));
    float *one = malloc(one_floats * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)rows * sh->in; i++) x[i] = rnd();
    for (uint64_t i = 0; i < floats; i++) got[i] = SENTINEL;
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * sh->in * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc(floats * sizeof(float));
    ds4_gpu_tensor *t1 = ds4_gpu_tensor_alloc(one_floats * sizeof(float));
    int ok = tx && to && t1 &&
        ds4_gpu_tensor_write(tx, 0, x, (uint64_t)rows * sh->in * sizeof(float)) &&
        ds4_gpu_tensor_write(to, 0, got, floats * sizeof(float)) &&
        ds4_gpu_matmul_q8_0_kslice_tok_strided_tensor(to, g_map, g_map_bytes, g_off[s], sh->in,
                                                       k_off, k_cnt, sh->out, tx, k_off, sh->in,
                                                       stride, rows) &&
        ds4_gpu_tensor_read(to, 0, got, floats * sizeof(float));
    if (!ok) {
        fprintf(stderr, "FAIL %s rows=%u (strided): the call returned an error\n", sh->name, rows);
        g_failures++;
        goto done;
    }
    for (uint32_t t = 0; t < rows; t++) {
        ds4_gpu_tensor *xt = ds4_gpu_tensor_view(tx, (uint64_t)t * sh->in * sizeof(float),
                                                 (uint64_t)sh->in * sizeof(float));
        for (uint64_t i = 0; i < one_floats; i++) one[i] = SENTINEL;
        ok = xt && ds4_gpu_tensor_write(t1, 0, one, one_floats * sizeof(float)) &&
            ds4_gpu_matmul_q8_0_kslice_tensor(t1, g_map, g_map_bytes, g_off[s], sh->in,
                                              k_off, k_cnt, sh->out, xt, k_off) &&
            ds4_gpu_tensor_read(t1, 0, one, one_floats * sizeof(float));
        ds4_gpu_tensor_free(xt);
        if (!ok) {
            fprintf(stderr, "FAIL %s rows=%u (strided): the one-row K-slice call returned an error\n",
                    sh->name, rows);
            g_failures++;
            goto done;
        }
        if (memcmp(one, got + (uint64_t)t * stride, (size_t)sh->out * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL %s rows=%u (strided): row %u is not bit for bit the one-row K-slice call\n",
                    sh->name, rows, t);
            g_failures++;
            goto done;
        }
        const uint64_t gap_end = t + 1u < rows ? (uint64_t)(t + 1u) * stride : floats;
        for (uint64_t i = (uint64_t)t * stride + sh->out; i < gap_end; i++) {
            if (got[i] != SENTINEL) {
                fprintf(stderr, "FAIL %s rows=%u (strided): row %u wrote past its outputs (float %llu)\n",
                        sh->name, rows, t, (unsigned long long)i);
                g_failures++;
                goto done;
            }
        }
    }
done:
    ds4_gpu_tensor_free(tx);
    ds4_gpu_tensor_free(to);
    ds4_gpu_tensor_free(t1);
    free(x);
    free(got);
    free(one);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void bench(void) {
    const uint32_t which[] = {0, 1, 2, 3};
    for (uint32_t k = 0; k < 4; k++) {
        const shape *sh = &g_shapes[which[k]];
        for (uint32_t mode = 0; mode < 3; mode++) {
            const uint32_t rows = mode == 0 ? 1u : 2u;
            if (mode == 2) setenv(ROLLBACK_ENV, "1", 1); else unsetenv(ROLLBACK_ENV);
            ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * sh->in * sizeof(float));
            ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)rows * sh->out * sizeof(float));
            for (int w = 0; w < 3; w++)
                ds4_gpu_matmul_quant_tensor(to, g_map, g_map_bytes, g_off[which[k]], TYPE_Q8_0,
                                            sh->in, sh->out, tx, rows);
            const uint32_t iters = 20;
            ds4_gpu_begin_commands();
            const double t0 = now_s();
            for (uint32_t i = 0; i < iters; i++)
                ds4_gpu_matmul_quant_tensor(to, g_map, g_map_bytes, g_off[which[k]], TYPE_Q8_0,
                                            sh->in, sh->out, tx, rows);
            ds4_gpu_end_commands();
            const double dt = (now_s() - t0) / iters;
            const double bytes = (double)sh->out * (sh->in / 32u) * 34.0;
            printf("bench %-13s %-14s rows=%u %9.1f us %7.1f GB/s of weights\n",
                   mode == 0 ? "one token" : mode == 1 ? "tok kernel" : "rollback",
                   sh->name, rows, dt * 1e6, bytes / dt / 1e9);
            ds4_gpu_tensor_free(tx);
            ds4_gpu_tensor_free(to);
        }
    }
    unsetenv(ROLLBACK_ENV);
}

int main(int argc, char **argv) {
    build_map();
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) {
        fprintf(stderr, "GPU initialization failed\n");
        return 1;
    }
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        bench();
        return 0;
    }
    for (int rb = 0; rb < 2; rb++) {
        if (rb) setenv(ROLLBACK_ENV, "1", 1); else unsetenv(ROLLBACK_ENV);
        for (uint32_t s = 0; s < N_SHAPES; s++) {
            for (uint32_t rows = 1; rows <= 8; rows++) {
                if (g_shapes[s].out > 8192u && rows > 2) continue;
                check(s, rows, rb != 0);
            }
        }
    }
    unsetenv(ROLLBACK_ENV);
    for (uint32_t s = 0; s < N_SHAPES; s++) {
        for (uint32_t rows = 2; rows <= 8; rows++) {
            if (g_shapes[s].out > 8192u && rows > 2) continue;
            check_strided(s, rows);
        }
    }
    if (g_failures) {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("q8_0 matvec, 1..8 tokens: bit-equal to one-token calls, strided rows too, right against fp64, ok\n");
    return 0;
}
