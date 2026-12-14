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

#define ROLLBACK_ENV "DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE"
#define SENTINEL 12345.0f
#define SENTINEL_FLOATS 64u

static int g_failures;

static void fail(const char *fmt, const char *what, uint32_t in, uint32_t out,
                 uint32_t rows, const char *mode) {
    fprintf(stderr, "FAIL %s in=%u out=%u rows=%u (%s): %s\n",
            what, in, out, rows, mode, fmt);
    g_failures++;
}

static uint16_t f32_to_bf16(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static float rnd(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((g_rng >> 40) & 0xffffffu) / 16777216.0f * 2.0f - 1.0f;
}

typedef struct {
    uint32_t in, out;
    uint32_t max_rows;
    uint32_t misalign;
    const char *name;
} shape;

static const shape g_shapes[] = {
    {4096, 8192, 8, 0, "kda_q/k/v"},
    {8192, 4096, 8, 0, "kda_output, nextn.eh_proj"},
    {4096, 154880, 2, 0, "output head"},
    {16384, 24, 8, 0, "hc_attn_fn/hc_ffn_fn"},
    {4096, 128, 8, 0, "kda_f_a/g_a, indexer attn_k/pool_gate"},
    {128, 8192, 8, 0, "kda_f_b/g_b"},
    {4096, 64, 8, 0, "kda_beta"},
    {1536, 4096, 8, 0, "indexer attn_q_b"},
    {4096, 32, 8, 0, "indexer proj"},
    {128, 4, 8, 0, "indexer pool_ape"},
    {8, 3, 8, 0, "smallest wide shape"},
    {136, 5, 8, 0, "tail inside one step"},
    {1544, 37, 8, 0, "tail after whole steps"},
    {100, 7, 8, 0, "width not a multiple of eight"},
    {264, 9, 8, 2, "weights off a 16-byte boundary"},
};
#define N_SHAPES (sizeof(g_shapes) / sizeof(g_shapes[0]))

static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

static uint8_t *g_map;
static uint64_t g_map_bytes;
static uint64_t g_offsets[N_SHAPES];

static void build_map(void) {
    uint64_t off = 4096;
    for (uint32_t s = 0; s < N_SHAPES; s++) {
        off = align_up(off, 4096);
        g_offsets[s] = off + g_shapes[s].misalign;
        off = g_offsets[s] + (uint64_t)g_shapes[s].in * g_shapes[s].out * 2u;
    }
    g_map_bytes = align_up(off + 4096, 16384);
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); exit(1); }
    for (uint32_t s = 0; s < N_SHAPES; s++) {
        uint16_t *w = (uint16_t *)(g_map + g_offsets[s]);
        const uint64_t n = (uint64_t)g_shapes[s].in * g_shapes[s].out;
        for (uint64_t i = 0; i < n; i++) w[i] = f32_to_bf16(0.05f * rnd());
    }
}

static float *run_case(uint32_t s, uint32_t rows, const char *mode) {
    const shape *sh = &g_shapes[s];
    const uint16_t *w = (const uint16_t *)(g_map + g_offsets[s]);
    float *x = malloc((size_t)rows * sh->in * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)rows * sh->in; i++) x[i] = rnd();

    const uint64_t out_floats = (uint64_t)rows * sh->out;
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * sh->in * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((out_floats + SENTINEL_FLOATS) * sizeof(float));
    float *got = malloc((out_floats + SENTINEL_FLOATS) * sizeof(float));
    for (uint64_t i = 0; i < out_floats + SENTINEL_FLOATS; i++) got[i] = SENTINEL;
    if (!tx || !to ||
        !ds4_gpu_tensor_write(tx, 0, x, (uint64_t)rows * sh->in * sizeof(float)) ||
        !ds4_gpu_tensor_write(to, 0, got, (out_floats + SENTINEL_FLOATS) * sizeof(float))) {
        fail("allocation or write", sh->name, sh->in, sh->out, rows, mode);
        exit(1);
    }
    if (!ds4_gpu_core_matmul_bf16(to, g_map, g_map_bytes, g_offsets[s],
                                   sh->in, sh->out, tx, rows)) {
        fail("the call returned an error", sh->name, sh->in, sh->out, rows, mode);
        exit(1);
    }
    ds4_gpu_tensor_read(to, 0, got, (out_floats + SENTINEL_FLOATS) * sizeof(float));

    for (uint32_t t = 0; t < rows; t++) {
        const float *xt = x + (uint64_t)t * sh->in;
        for (uint32_t o = 0; o < sh->out; o++) {
            const uint16_t *wr = w + (uint64_t)o * sh->in;
            double ref = 0.0, mag = 0.0;
            for (uint32_t i = 0; i < sh->in; i++) {
                const double p = (double)bf16_to_f32(wr[i]) * (double)xt[i];
                ref += p;
                mag += fabs(p);
            }
            const float g = got[(uint64_t)t * sh->out + o];
            const double tol = 1e-5 * mag + 1e-6;
            if (!isfinite(g) || fabs((double)g - ref) > tol) {
                char msg[160];
                snprintf(msg, sizeof(msg), "token %u row %u: got %.9g, fp64 %.9g, tolerance %.3g",
                         t, o, g, ref, tol);
                fail(msg, sh->name, sh->in, sh->out, rows, mode);
                goto done;
            }
        }
    }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) {
        if (got[out_floats + i] != SENTINEL) {
            fail("wrote past the last output", sh->name, sh->in, sh->out, rows, mode);
            break;
        }
    }
done:
    ds4_gpu_tensor_free(tx);
    ds4_gpu_tensor_free(to);
    free(x);
    return got;
}

static void check_nan(const char *mode) {
    const uint32_t s = 10;
    const shape *sh = &g_shapes[s];
    uint16_t *w = (uint16_t *)(g_map + g_offsets[s]);
    const uint16_t keep = w[1u * sh->in + 3u];
    w[1u * sh->in + 3u] = 0x7fc0u;
    float x[8], out[3];
    for (uint32_t i = 0; i < 8; i++) x[i] = 1.0f;
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(sizeof(x));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc(sizeof(out));
    ds4_gpu_tensor_write(tx, 0, x, sizeof(x));
    ds4_gpu_core_matmul_bf16(to, g_map, g_map_bytes, g_offsets[s], sh->in, sh->out, tx, 1);
    ds4_gpu_tensor_read(to, 0, out, sizeof(out));
    if (!isnan(out[1]) || isnan(out[0]) || isnan(out[2]))
        fail("a NaN weight must make its own row NaN and no other", sh->name,
             sh->in, sh->out, 1, mode);
    w[1u * sh->in + 3u] = keep;
    ds4_gpu_tensor_free(tx);
    ds4_gpu_tensor_free(to);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void bench(void) {
    const uint32_t which[] = {0, 1, 2, 3, 4, 6};
    const uint32_t iters = 40;
    for (uint32_t m = 0; m < 2; m++) {
        if (m) setenv(ROLLBACK_ENV, "1", 1); else unsetenv(ROLLBACK_ENV);
        const char *mode = m ? "original" : "wide";
        for (uint32_t k = 0; k < 6; k++) {
            const shape *sh = &g_shapes[which[k]];
            for (uint32_t rows = 1; rows <= 2; rows++) {
                ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * sh->in * sizeof(float));
                ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)rows * sh->out * sizeof(float));
                for (uint32_t warm = 0; warm < 3; warm++)
                    ds4_gpu_core_matmul_bf16(to, g_map, g_map_bytes, g_offsets[which[k]],
                                              sh->in, sh->out, tx, rows);
                ds4_gpu_begin_commands();
                const double t0 = now_s();
                for (uint32_t i = 0; i < iters; i++)
                    ds4_gpu_core_matmul_bf16(to, g_map, g_map_bytes, g_offsets[which[k]],
                                              sh->in, sh->out, tx, rows);
                ds4_gpu_end_commands();
                const double dt = (now_s() - t0) / iters;
                const double bytes = (double)sh->in * sh->out * 2.0;
                printf("bench %-9s %-26s rows=%u  %8.1f us  %6.1f GB/s of weights\n",
                       mode, sh->name, rows, dt * 1e6, bytes / dt / 1e9);
                ds4_gpu_tensor_free(tx);
                ds4_gpu_tensor_free(to);
            }
        }
        const uint32_t kda[2][2] = {{4096, 8192}, {8192, 4096}};
        const uint64_t slice = 4096ull * 8192ull * 2ull;
        for (uint32_t k = 0; k < 2; k++) {
            for (uint32_t rows = 1; rows <= 2; rows++) {
                ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * kda[k][0] * sizeof(float));
                ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)rows * kda[k][1] * sizeof(float));
                const uint32_t n = 18u * 4u;
                ds4_gpu_begin_commands();
                const double t0 = now_s();
                for (uint32_t i = 0; i < n; i++)
                    ds4_gpu_core_matmul_bf16(to, g_map, g_map_bytes,
                                              g_offsets[2] + (uint64_t)(i % 18u) * slice,
                                              kda[k][0], kda[k][1], tx, rows);
                ds4_gpu_end_commands();
                const double dt = (now_s() - t0) / n;
                printf("bench %-9s %-26s rows=%u  %8.1f us  %6.1f GB/s of weights\n",
                       mode, k ? "kda_output, rotating" : "kda_q/k/v, rotating",
                       rows, dt * 1e6, (double)slice / dt / 1e9);
                ds4_gpu_tensor_free(tx);
                ds4_gpu_tensor_free(to);
            }
        }
    }
    unsetenv(ROLLBACK_ENV);
}

static void check_b16_decode_multi_pair(void) {
    const uint32_t b16_shapes[] = {0u, 2u, 3u, 4u, 12u};
    const uint32_t b16_rows[] = {9u, 12u, 16u};
    for (size_t si = 0; si < sizeof(b16_shapes) / sizeof(b16_shapes[0]); si++) {
        const uint32_t s = b16_shapes[si];
        const shape *sh = &g_shapes[s];
        for (size_t ri = 0; ri < sizeof(b16_rows) / sizeof(b16_rows[0]); ri++) {
            const uint32_t rows = b16_rows[ri];
            if (sh->out > 8192u && rows != 16u) continue;
            const uint64_t xf = (uint64_t)rows * sh->in;
            const uint64_t of = (uint64_t)rows * sh->out;
            float *x = malloc(xf * sizeof(float));
            float *ref = malloc(of * sizeof(float));
            float *got = malloc((of + SENTINEL_FLOATS) * sizeof(float));
            float *got2 = malloc((of + SENTINEL_FLOATS) * sizeof(float));
            for (uint64_t i = 0; i < xf; i++) x[i] = rnd();
            ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(xf * sizeof(float));
            ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((of + SENTINEL_FLOATS) * sizeof(float));
            ds4_gpu_tensor *to2 = ds4_gpu_tensor_alloc((of + SENTINEL_FLOATS) * sizeof(float));
            ds4_gpu_tensor_write(tx, 0, x, xf * sizeof(float));
            for (uint32_t r = 0; r < rows; r++) {
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(tx, (uint64_t)r * sh->in * sizeof(float), (uint64_t)sh->in * sizeof(float));
                ds4_gpu_tensor *yr = ds4_gpu_tensor_view(to, (uint64_t)r * sh->out * sizeof(float), (uint64_t)sh->out * sizeof(float));
                if (!xr || !yr || !ds4_gpu_core_matmul_bf16_decode_rows_tensor(yr, g_map, g_map_bytes, g_offsets[s],
                                                                                sh->in, sh->out, xr, 1u)) {
                    fail("b16 ref call failed", sh->name, sh->in, sh->out, rows, "ref");
                }
                ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(yr);
            }
            ds4_gpu_tensor_read(to, 0, ref, of * sizeof(float));
            for (int rb = 0; rb < 3; rb++) {
                if (rb == 1) {
                    setenv("DS4_METAL_DISABLE_BF16_ROWS_TOK16", "1", 1);
                    unsetenv("DS4_METAL_BF16_WIDE_SH16_MIN_BYTES");
                } else if (rb == 2) {
                    unsetenv("DS4_METAL_DISABLE_BF16_ROWS_TOK16");
                    setenv("DS4_METAL_BF16_WIDE_SH16_MIN_BYTES", "0", 1);
                } else {
                    unsetenv("DS4_METAL_DISABLE_BF16_ROWS_TOK16");
                    unsetenv("DS4_METAL_BF16_WIDE_SH16_MIN_BYTES");
                }
                const char *mode = rb == 1 ? "b16-tok8-rollback" : (rb == 2 ? "b16-wide-sh16" : "b16-default");
                for (uint64_t i = 0; i < of + SENTINEL_FLOATS; i++) got[i] = got2[i] = SENTINEL;
                ds4_gpu_tensor_write(to, 0, got, (of + SENTINEL_FLOATS) * sizeof(float));
                if (!ds4_gpu_core_matmul_bf16_decode_rows_tensor(to, g_map, g_map_bytes, g_offsets[s],
                                                                 sh->in, sh->out, tx, rows) ||
                    !ds4_gpu_tensor_read(to, 0, got, (of + SENTINEL_FLOATS) * sizeof(float)) ||
                    memcmp(ref, got, of * sizeof(float)) != 0) {
                    fail("decode_rows_tensor mismatch vs 1-row", sh->name, sh->in, sh->out, rows, mode);
                }
                for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) {
                    if (got[of + i] != SENTINEL) { fail("decode_rows overrun", sh->name, sh->in, sh->out, rows, mode); break; }
                }
                for (uint64_t i = 0; i < of + SENTINEL_FLOATS; i++) got[i] = got2[i] = SENTINEL;
                ds4_gpu_tensor_write(to, 0, got, (of + SENTINEL_FLOATS) * sizeof(float));
                ds4_gpu_tensor_write(to2, 0, got2, (of + SENTINEL_FLOATS) * sizeof(float));
                const ds4_gpu_matvec_item items[2] = {
                    {to, g_offsets[s], sh->in, sh->out, tx},
                    {to2, g_offsets[s], sh->in, sh->out, tx},
                };
                if (!ds4_gpu_core_matmul_bf16_multi_rows_tensor(items, 2, rows, g_map, g_map_bytes) ||
                    !ds4_gpu_tensor_read(to, 0, got, (of + SENTINEL_FLOATS) * sizeof(float)) ||
                    !ds4_gpu_tensor_read(to2, 0, got2, (of + SENTINEL_FLOATS) * sizeof(float)) ||
                    memcmp(ref, got, of * sizeof(float)) != 0 || memcmp(ref, got2, of * sizeof(float)) != 0) {
                    fail("multi_rows_tensor mismatch vs 1-row", sh->name, sh->in, sh->out, rows, mode);
                }
                if (sh->out < 512u) {
                    for (uint64_t i = 0; i < of + SENTINEL_FLOATS; i++) got[i] = got2[i] = SENTINEL;
                    ds4_gpu_tensor_write(to, 0, got, (of + SENTINEL_FLOATS) * sizeof(float));
                    ds4_gpu_tensor_write(to2, 0, got2, (of + SENTINEL_FLOATS) * sizeof(float));
                    if (!ds4_gpu_core_matmul_bf16_pair_rows(to, to2, g_map, g_map_bytes, g_offsets[s], g_offsets[s],
                                                            sh->in, sh->out, tx, rows) ||
                        !ds4_gpu_tensor_read(to, 0, got, (of + SENTINEL_FLOATS) * sizeof(float)) ||
                        !ds4_gpu_tensor_read(to2, 0, got2, (of + SENTINEL_FLOATS) * sizeof(float)) ||
                        memcmp(ref, got, of * sizeof(float)) != 0 || memcmp(ref, got2, of * sizeof(float)) != 0) {
                        fail("pair_rows mismatch vs 1-row", sh->name, sh->in, sh->out, rows, mode);
                    }
                }
            }
            unsetenv("DS4_METAL_DISABLE_BF16_ROWS_TOK16");
            unsetenv("DS4_METAL_BF16_WIDE_SH16_MIN_BYTES");
            ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(to); ds4_gpu_tensor_free(to2);
            free(x); free(ref); free(got); free(got2);
        }
    }
    const uint32_t timing_shapes[] = {0u, 2u, 3u};
    for (size_t ti = 0; ti < sizeof(timing_shapes) / sizeof(timing_shapes[0]); ti++) {
        const uint32_t s = timing_shapes[ti];
        const shape *sh = &g_shapes[s];
        const uint32_t rows = 16u;
        const uint32_t iters = sh->out > 8192u ? 10u : 25u;
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * sh->in * sizeof(float));
        ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)rows * sh->out * sizeof(float));
        double t8 = 0.0, t16 = 0.0;
        for (int rb = 0; rb < 2; rb++) {
            if (rb) setenv("DS4_METAL_DISABLE_BF16_ROWS_TOK16", "1", 1);
            else unsetenv("DS4_METAL_DISABLE_BF16_ROWS_TOK16");
            for (int w = 0; w < 3; w++)
                ds4_gpu_core_matmul_bf16_decode_rows_tensor(to, g_map, g_map_bytes, g_offsets[s], sh->in, sh->out, tx, rows);
            ds4_gpu_begin_commands();
            const double t0 = now_s();
            for (uint32_t i = 0; i < iters; i++)
                ds4_gpu_core_matmul_bf16_decode_rows_tensor(to, g_map, g_map_bytes, g_offsets[s], sh->in, sh->out, tx, rows);
            ds4_gpu_end_commands();
            const double us = (now_s() - t0) * 1e6 / iters;
            if (rb) t8 = us; else t16 = us;
        }
        unsetenv("DS4_METAL_DISABLE_BF16_ROWS_TOK16");
        const double bytes = (double)sh->in * sh->out * 2.0;
        printf("b16 timing bf16 %-22s (%u->%u) rows=16: tok8=%.1f us, tok16=%.1f us (%.2fx, %.1f GB/s)\n",
               sh->name, sh->in, sh->out, t8, t16, t8 / t16, bytes / (t16 * 1e-6) / 1e9);
        ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(to);
    }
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

    float *wide_out = NULL, *orig_out = NULL;
    float *narrow_new = NULL, *narrow_orig = NULL;
    for (uint32_t m = 0; m < 2; m++) {
        if (m) setenv(ROLLBACK_ENV, "1", 1); else unsetenv(ROLLBACK_ENV);
        const char *mode = m ? "original" : "wide";
        for (uint32_t s = 0; s < N_SHAPES; s++) {
            for (uint32_t rows = 1; rows <= g_shapes[s].max_rows; rows++) {
                g_rng = 0x1234567ull + s * 131u + rows;
                float *got = run_case(s, rows, mode);
                if (s == 0 && rows == 1) {
                    if (m) orig_out = got; else wide_out = got;
                } else if (s == 3 && rows == 1) {
                    if (m) narrow_orig = got; else narrow_new = got;
                } else {
                    free(got);
                }
            }
        }
        check_nan(mode);
    }
    unsetenv(ROLLBACK_ENV);

    if (wide_out && orig_out &&
        memcmp(wide_out, orig_out, (size_t)g_shapes[0].out * sizeof(float)) == 0)
        fail("the wide kernel did not run: its output is the original's bit for bit",
             g_shapes[0].name, g_shapes[0].in, g_shapes[0].out, 1, "both");

    setenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK", "1", 1);
    g_rng = 0x1234567ull + 3u * 131u + 1u;
    float *narrow_wide = run_case(3, 1, "wide without split-K");
    unsetenv("DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK");
    if (narrow_new && narrow_wide &&
        memcmp(narrow_new, narrow_wide, (size_t)g_shapes[3].out * sizeof(float)) == 0)
        fail("the split-K kernel did not run: its output is the wide kernel's bit for bit",
             g_shapes[3].name, g_shapes[3].in, g_shapes[3].out, 1, "both");
    (void)narrow_orig;

    check_b16_decode_multi_pair();

    if (g_failures) {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("glm53 bf16 matvec: every shape, 1..16 tokens, wide/splitk/multi/pair, ok\n");
    return 0;
}
