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
    {2560, 6144, "qwen38 gate"},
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

static void check_unaligned_kslice(uint32_t s, uint32_t rows) {
    const shape *sh = &g_shapes[s];
    const uint64_t x_off = 3u;
    const uint64_t x_stride = (uint64_t)sh->in + 5u;
    const uint64_t x_floats = x_off + (uint64_t)rows * x_stride;
    const uint64_t out_floats = (uint64_t)rows * sh->out + 64u;
    const uint64_t one_floats = (uint64_t)sh->out + 64u;
    float *x = malloc(x_floats * sizeof(float));
    float *got = malloc(out_floats * sizeof(float));
    float *one = malloc(one_floats * sizeof(float));
    for (uint64_t i = 0; i < x_floats; i++) x[i] = rnd();
    for (uint64_t i = 0; i < out_floats; i++) got[i] = SENTINEL;
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(x_floats * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc(out_floats * sizeof(float));
    ds4_gpu_tensor *t1 = ds4_gpu_tensor_alloc(one_floats * sizeof(float));
    int ok = tx && to && t1 &&
        ds4_gpu_tensor_write(tx, 0, x, x_floats * sizeof(float)) &&
        ds4_gpu_tensor_write(to, 0, got, out_floats * sizeof(float)) &&
        ds4_gpu_matmul_q8_0_kslice_tok_tensor(to, g_map, g_map_bytes, g_off[s], sh->in,
                                              0u, sh->in, sh->out, tx, x_off, x_stride, rows) &&
        ds4_gpu_tensor_read(to, 0, got, out_floats * sizeof(float));
    if (!ok) {
        fprintf(stderr, "FAIL %s rows=%u (unaligned kslice): the call returned an error\n", sh->name, rows);
        g_failures++;
        goto done;
    }
    for (uint32_t i = 0; i < 64u; i++) {
        if (got[(uint64_t)rows * sh->out + i] != SENTINEL) {
            fprintf(stderr, "FAIL %s rows=%u (unaligned kslice): wrote past output\n", sh->name, rows);
            g_failures++;
            goto done;
        }
    }
    for (uint32_t t = 0; t < rows; t++) {
        for (uint64_t i = 0; i < one_floats; i++) one[i] = SENTINEL;
        ok = ds4_gpu_tensor_write(t1, 0, one, one_floats * sizeof(float)) &&
            ds4_gpu_matmul_q8_0_kslice_tensor(t1, g_map, g_map_bytes, g_off[s], sh->in,
                                              0u, sh->in, sh->out, tx, x_off + (uint64_t)t * x_stride) &&
            ds4_gpu_tensor_read(t1, 0, one, one_floats * sizeof(float));
        if (!ok || memcmp(one, got + (uint64_t)t * sh->out, (size_t)sh->out * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL %s rows=%u (unaligned kslice): row %u differs from one-row call\n",
                    sh->name, rows, t);
            g_failures++;
            goto done;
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

static void check_b16_fallbacks(void) {
    const uint32_t b16_rows[] = {9u, 12u, 16u};
    const shape *s0 = &g_shapes[3];
    const uint32_t in_dim = s0->in, out_dim = s0->out;
    float *x = malloc((size_t)16u * in_dim * sizeof(float));
    float *o0 = malloc((size_t)16u * out_dim * sizeof(float));
    float *o1 = malloc((size_t)16u * out_dim * sizeof(float));
    float *o2 = malloc((size_t)16u * out_dim * sizeof(float));
    float *r0 = malloc((size_t)16u * out_dim * sizeof(float));
    float *r1 = malloc((size_t)16u * out_dim * sizeof(float));
    float *r2 = malloc((size_t)16u * out_dim * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)16u * in_dim; i++) x[i] = rnd();
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)16u * in_dim * sizeof(float));
    ds4_gpu_tensor *t0 = ds4_gpu_tensor_alloc((uint64_t)16u * out_dim * sizeof(float));
    ds4_gpu_tensor *t1 = ds4_gpu_tensor_alloc((uint64_t)16u * out_dim * sizeof(float));
    ds4_gpu_tensor *t2 = ds4_gpu_tensor_alloc((uint64_t)16u * out_dim * sizeof(float));
    ds4_gpu_tensor_write(tx, 0, x, (uint64_t)16u * in_dim * sizeof(float));
    for (size_t ri = 0; ri < sizeof(b16_rows) / sizeof(b16_rows[0]); ri++) {
        const uint32_t rows = b16_rows[ri];
        const size_t ob = (size_t)rows * out_dim * sizeof(float);
        int ok = 1;
        for (uint32_t r = 0; ok && r < rows; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(tx, (uint64_t)r * in_dim * sizeof(float), (uint64_t)in_dim * sizeof(float));
            ds4_gpu_tensor *y0 = ds4_gpu_tensor_view(t0, (uint64_t)r * out_dim * sizeof(float), (uint64_t)out_dim * sizeof(float));
            ds4_gpu_tensor *y1 = ds4_gpu_tensor_view(t1, (uint64_t)r * out_dim * sizeof(float), (uint64_t)out_dim * sizeof(float));
            ok = xr && y0 && y1 &&
                 ds4_gpu_matmul_q8_0_tensor(y0, g_map, g_map_bytes, g_off[3], in_dim, out_dim, xr, 1) &&
                 ds4_gpu_matmul_q8_0_tensor(y1, g_map, g_map_bytes, g_off[0], in_dim, out_dim, xr, 1);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(y0); ds4_gpu_tensor_free(y1);
        }
        if (ok) ok = ds4_gpu_tensor_read(t0, 0, r0, ob) && ds4_gpu_tensor_read(t1, 0, r1, ob);
        if (!ok ||
            !ds4_gpu_matmul_q8_0_pair_rows_tensor(t0, t1, g_map, g_map_bytes, g_off[3], g_off[0],
                                                  in_dim, out_dim, out_dim, tx, rows) ||
            !ds4_gpu_tensor_read(t0, 0, o0, ob) || !ds4_gpu_tensor_read(t1, 0, o1, ob) ||
            memcmp(r0, o0, ob) != 0 || memcmp(r1, o1, ob) != 0) {
            fprintf(stderr, "FAIL q8_0 pair_rows rows=%u\n", rows);
            g_failures++;
        }
        if (!ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(t0, g_map, g_map_bytes, g_off[3],
                                                          in_dim, out_dim, tx, rows) ||
            !ds4_gpu_tensor_read(t0, 0, o0, ob) || memcmp(r0, o0, ob) != 0) {
            fprintf(stderr, "FAIL q8_0 decode_rows_exact rows=%u\n", rows);
            g_failures++;
        }
        ok = 1;
        for (uint32_t r = 0; ok && r < rows; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(tx, (uint64_t)r * in_dim * sizeof(float), (uint64_t)in_dim * sizeof(float));
            ds4_gpu_tensor *yg = ds4_gpu_tensor_view(t0, (uint64_t)r * out_dim * sizeof(float), (uint64_t)out_dim * sizeof(float));
            ds4_gpu_tensor *yu = ds4_gpu_tensor_view(t1, (uint64_t)r * out_dim * sizeof(float), (uint64_t)out_dim * sizeof(float));
            ds4_gpu_tensor *ym = ds4_gpu_tensor_view(t2, (uint64_t)r * out_dim * sizeof(float), (uint64_t)out_dim * sizeof(float));
            ok = xr && yg && yu && ym &&
                 ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(yg, yu, ym, g_map, g_map_bytes,
                                                           g_off[3], g_off[0], in_dim, out_dim, xr, 0.0f);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(yg); ds4_gpu_tensor_free(yu); ds4_gpu_tensor_free(ym);
        }
        if (ok) ok = ds4_gpu_tensor_read(t0, 0, r0, ob) && ds4_gpu_tensor_read(t1, 0, r1, ob) &&
                     ds4_gpu_tensor_read(t2, 0, r2, ob);
        if (!ok ||
            !ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(t0, t1, t2, g_map, g_map_bytes,
                                                                   g_off[3], g_off[0], in_dim, out_dim, tx, rows, 0.0f) ||
            !ds4_gpu_tensor_read(t0, 0, o0, ob) || !ds4_gpu_tensor_read(t1, 0, o1, ob) ||
            !ds4_gpu_tensor_read(t2, 0, o2, ob) ||
            memcmp(r0, o0, ob) != 0 || memcmp(r1, o1, ob) != 0 || memcmp(r2, o2, ob) != 0) {
            fprintf(stderr, "FAIL q8_0 shared_gate_up_swiglu_rows_scalar rows=%u\n", rows);
            g_failures++;
        }
        ok = 1;
        for (uint32_t r = 0; ok && r < rows; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(tx, (uint64_t)r * in_dim * sizeof(float), (uint64_t)in_dim * sizeof(float));
            ds4_gpu_tensor *ym = ds4_gpu_tensor_view(t2, (uint64_t)r * out_dim * sizeof(float), (uint64_t)out_dim * sizeof(float));
            ok = xr && ym &&
                 ds4_gpu_shared_mid_swiglu_q8_0_rbf16_tensor(ym, g_map, g_map_bytes,
                                                             g_off[3], g_off[0], in_dim, out_dim, xr, 0.0f);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ym);
        }
        if (ok) ok = ds4_gpu_tensor_read(t2, 0, r2, ob);
        if (!ok ||
            !ds4_gpu_shared_mid_swiglu_q8_0_rbf16_rows_tensor(t2, g_map, g_map_bytes,
                                                              g_off[3], g_off[0], in_dim, out_dim, tx, 0.0f, rows) ||
            !ds4_gpu_tensor_read(t2, 0, o2, ob) || memcmp(r2, o2, ob) != 0) {
            fprintf(stderr, "FAIL q8_0 shared_mid_swiglu_rbf16_rows rows=%u\n", rows);
            g_failures++;
        }
        {
            const uint32_t n_groups = 4u, gdim = 256u, rank = 128u;
            const size_t lb = (size_t)rows * n_groups * rank * sizeof(float);
            ok = 1;
            for (uint32_t r = 0; ok && r < rows; r++) {
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(tx, (uint64_t)r * n_groups * gdim * sizeof(float),
                                                         (uint64_t)n_groups * gdim * sizeof(float));
                ds4_gpu_tensor *yr = ds4_gpu_tensor_view(t0, (uint64_t)r * n_groups * rank * sizeof(float),
                                                         (uint64_t)n_groups * rank * sizeof(float));
                for (uint32_t g = 0; ok && g < n_groups; g++) {
                    ds4_gpu_tensor *xg = ds4_gpu_tensor_view(xr, (uint64_t)g * gdim * sizeof(float), (uint64_t)gdim * sizeof(float));
                    ds4_gpu_tensor *yg = ds4_gpu_tensor_view(yr, (uint64_t)g * rank * sizeof(float), (uint64_t)rank * sizeof(float));
                    const uint64_t woff = g_off[3] + (uint64_t)g * rank * (gdim / 32u) * 34u;
                    ok = xg && yg && ds4_gpu_matmul_q8_0_tensor(yg, g_map, g_map_bytes, woff, gdim, rank, xg, 1);
                    ds4_gpu_tensor_free(xg); ds4_gpu_tensor_free(yg);
                }
                ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(yr);
            }
            if (ok) ok = ds4_gpu_tensor_read(t0, 0, r0, lb);
            if (!ok ||
                !ds4_gpu_attention_output_low_q8_rows_tensor(t0, g_map, g_map_bytes, g_off[3],
                                                             gdim, rank, n_groups, tx, rows) ||
                !ds4_gpu_tensor_read(t0, 0, o0, lb) || memcmp(r0, o0, lb) != 0) {
                fprintf(stderr, "FAIL q8_0 attn_out_low_rows rows=%u\n", rows);
                g_failures++;
            }
        }
    }
    ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(t0); ds4_gpu_tensor_free(t1); ds4_gpu_tensor_free(t2);
    free(x); free(o0); free(o1); free(o2); free(r0); free(r1); free(r2);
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
        if (g_shapes[s].out <= 8192u) {
            check(s, 9u, false);
            check(s, 12u, false);
            check(s, 16u, false);
            check_strided(s, 9u);
            check_strided(s, 12u);
            check_strided(s, 16u);
        }
    }
    check(2u, 16u, false);
    check_unaligned_kslice(N_SHAPES - 2u, 5u);
    check_unaligned_kslice(N_SHAPES - 2u, 8u);
    check_unaligned_kslice(N_SHAPES - 2u, 9u);
    check_unaligned_kslice(N_SHAPES - 2u, 16u);
    check_b16_fallbacks();
    ds4_gpu_cleanup();
    setenv("DS4_METAL_DISABLE_Q8_TOK_VEC", "1", 1);
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) {
        fprintf(stderr, "FAIL vec rollback: GPU re-init failed\n");
        g_failures++;
    } else {
        check(4u, 5u, false);
        check(4u, 8u, false);
        check_unaligned_kslice(N_SHAPES - 2u, 8u);
    }
    unsetenv("DS4_METAL_DISABLE_Q8_TOK_VEC");
    ds4_gpu_cleanup();
    if (g_failures) {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("q8_0 matvec, 1..16 tokens: bit-equal to one-token calls, strided/pair/swiglu/attn_low too, right against fp64, ok\n");
    return 0;
}
