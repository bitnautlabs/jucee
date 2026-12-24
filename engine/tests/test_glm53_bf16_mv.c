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

extern int ds4_gpu_glm53_hc_expand_add_split_tensor(
        ds4_gpu_tensor *out_hc, const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add, const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split, uint32_t n_embd, uint32_t n_hc);
extern int ds4_gpu_glm53_hc_expand_pre_bf16_tensor(
        ds4_gpu_tensor *x, ds4_gpu_tensor *collapsed, ds4_gpu_tensor *normed,
        ds4_gpu_tensor *split, ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *block_out, const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_prev, const ds4_gpu_tensor *split_in,
        uint32_t rows, const void *model_map, uint64_t model_size,
        uint64_t mix_weight_offset, uint64_t scale_offset,
        uint64_t base_offset, uint64_t norm_weight_offset,
        uint32_t n_embd, uint32_t n_hc, uint32_t sinkhorn_iters,
        float eps, float hc_eps, float norm_eps);

static void check_w10_hc_expand_pre_0ulp_and_roofline(void) {
    enum { E = 4096, HC = 4, N = HC * E, MIX = 24, RING = 260 };
    const uint64_t w_bytes = (uint64_t)N * MIX * sizeof(uint16_t);
    const uint64_t stride = align_up(w_bytes, 4096u);
    const uint64_t sc_off = RING * stride;
    const uint64_t bs_off = sc_off + 4096u;
    const uint64_t nw_off = bs_off + 4096u;
    const uint64_t total = align_up(nw_off + E * sizeof(float) + 4096u, 16384u);
    uint8_t *hmap = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (hmap == MAP_FAILED) { perror("mmap"); exit(1); }
    g_rng = 0x71e52a19d3f4c8b1ull;
    for (uint32_t r = 0; r < RING; r++) {
        uint16_t *w = (uint16_t *)(hmap + (uint64_t)r * stride);
        for (uint64_t i = 0; i < (uint64_t)N * MIX; i++) w[i] = f32_to_bf16(0.05f * rnd());
    }
    float *sc = (float *)(hmap + sc_off);
    sc[0] = 0.35f; sc[1] = 0.42f; sc[2] = 0.28f;
    float *bs = (float *)(hmap + bs_off);
    for (uint32_t i = 0; i < MIX; i++) bs[i] = 0.1f * rnd();
    float *nw = (float *)(hmap + nw_off);
    for (uint32_t i = 0; i < E; i++) nw[i] = 0.8f + 0.4f * rnd();
    if (!ds4_gpu_set_model_map(hmap, total)) { fail("hc set_model_map", "hc", N, MIX, 1, "w10"); exit(1); }

    const uint32_t row_cases[] = { 1u, 2u, 3u, 6u, 8u };
    unsetenv("DS4_GLM53_W10");
    for (size_t ci = 0; ci < sizeof(row_cases) / sizeof(row_cases[0]); ci++) {
        const uint32_t R = row_cases[ci];
        for (int mode = 0; mode < 3; mode++) {
            float *hx = malloc((size_t)R * N * 4u);
            float *hb = malloc((size_t)R * E * 4u);
            float *ha = malloc((size_t)R * E * 4u);
            float *hb_sum = malloc((size_t)R * E * 4u);
            float *hp = malloc((size_t)R * N * 4u);
            float *hsi = malloc((size_t)R * MIX * 4u);
            for (uint64_t i = 0; i < (uint64_t)R * N; i++) { hx[i] = rnd(); hp[i] = rnd(); }
            for (uint64_t i = 0; i < (uint64_t)R * E; i++) {
                hb[i] = rnd(); ha[i] = rnd(); hb_sum[i] = hb[i] + ha[i];
            }
            for (uint64_t i = 0; i < (uint64_t)R * MIX; i++) hsi[i] = 0.2f * rnd();

            ds4_gpu_tensor *tx_ref = ds4_gpu_tensor_alloc((uint64_t)R * N * 4u);
            ds4_gpu_tensor *tx_got = ds4_gpu_tensor_alloc((uint64_t)R * N * 4u);
            ds4_gpu_tensor *tc_ref = ds4_gpu_tensor_alloc((uint64_t)R * E * 4u);
            ds4_gpu_tensor *tc_got = ds4_gpu_tensor_alloc((uint64_t)R * E * 4u);
            ds4_gpu_tensor *tn_ref = ds4_gpu_tensor_alloc((uint64_t)R * E * 4u);
            ds4_gpu_tensor *tn_got = ds4_gpu_tensor_alloc((uint64_t)R * E * 4u);
            ds4_gpu_tensor *ts_ref = ds4_gpu_tensor_alloc((uint64_t)R * MIX * 4u);
            ds4_gpu_tensor *ts_got = ds4_gpu_tensor_alloc((uint64_t)R * MIX * 4u);
            ds4_gpu_tensor *tm_ref = ds4_gpu_tensor_alloc((uint64_t)R * MIX * 4u);
            ds4_gpu_tensor *tm_got = ds4_gpu_tensor_alloc((uint64_t)R * MIX * 4u);
            ds4_gpu_tensor *tb = ds4_gpu_tensor_alloc((uint64_t)R * E * 4u);
            ds4_gpu_tensor *ta = ds4_gpu_tensor_alloc((uint64_t)R * E * 4u);
            ds4_gpu_tensor *tbs = ds4_gpu_tensor_alloc((uint64_t)R * E * 4u);
            ds4_gpu_tensor *tp = ds4_gpu_tensor_alloc((uint64_t)R * N * 4u);
            ds4_gpu_tensor *tsi = ds4_gpu_tensor_alloc((uint64_t)R * MIX * 4u);
            ds4_gpu_tensor_write(tx_ref, 0, hx, (uint64_t)R * N * 4u);
            ds4_gpu_tensor_write(tx_got, 0, hx, (uint64_t)R * N * 4u);
            ds4_gpu_tensor_write(tb, 0, hb, (uint64_t)R * E * 4u);
            ds4_gpu_tensor_write(ta, 0, ha, (uint64_t)R * E * 4u);
            ds4_gpu_tensor_write(tbs, 0, hb_sum, (uint64_t)R * E * 4u);
            ds4_gpu_tensor_write(tp, 0, hp, (uint64_t)R * N * 4u);
            ds4_gpu_tensor_write(tsi, 0, hsi, (uint64_t)R * MIX * 4u);

            ds4_gpu_begin_commands();
            for (uint32_t r = 0; r < R; r++) {
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(tx_ref, (uint64_t)r * N * 4u, (uint64_t)N * 4u);
                ds4_gpu_tensor *cr = ds4_gpu_tensor_view(tc_ref, (uint64_t)r * E * 4u, (uint64_t)E * 4u);
                ds4_gpu_tensor *nr = ds4_gpu_tensor_view(tn_ref, (uint64_t)r * E * 4u, (uint64_t)E * 4u);
                ds4_gpu_tensor *sr = ds4_gpu_tensor_view(ts_ref, (uint64_t)r * MIX * 4u, (uint64_t)MIX * 4u);
                ds4_gpu_tensor *mr = ds4_gpu_tensor_view(tm_ref, (uint64_t)r * MIX * 4u, (uint64_t)MIX * 4u);
                ds4_gpu_tensor *br = mode == 0 ? NULL : ds4_gpu_tensor_view(mode == 2 ? tbs : tb, (uint64_t)r * E * 4u, (uint64_t)E * 4u);
                ds4_gpu_tensor *pr = mode == 0 ? NULL : ds4_gpu_tensor_view(tp, (uint64_t)r * N * 4u, (uint64_t)N * 4u);
                ds4_gpu_tensor *sir = mode == 0 ? NULL : ds4_gpu_tensor_view(tsi, (uint64_t)r * MIX * 4u, (uint64_t)MIX * 4u);
                if (!ds4_gpu_hc_expand_pre_bf16_tensor(xr, cr, nr, sr, mr, br, pr, sir, 1u,
                        hmap, total, 0u, sc_off, bs_off, nw_off, E, HC, 20u, 1e-5f, 1e-6f, 1e-5f)) {
                    fail("core T=1 hc_expand_pre failed", "hc_expand_pre", N, MIX, R, "ref");
                }
                ds4_gpu_tensor_free(sir); ds4_gpu_tensor_free(pr); ds4_gpu_tensor_free(br);
                ds4_gpu_tensor_free(mr); ds4_gpu_tensor_free(sr); ds4_gpu_tensor_free(nr);
                ds4_gpu_tensor_free(cr); ds4_gpu_tensor_free(xr);
            }
            ds4_gpu_end_commands();

            if (!ds4_gpu_glm53_hc_expand_pre_bf16_tensor(
                    tx_got, tc_got, tn_got, ts_got, tm_got,
                    mode == 0 ? NULL : tb, mode == 2 ? ta : NULL,
                    mode == 0 ? NULL : tp, mode == 0 ? NULL : tsi,
                    R, hmap, total, 0u, sc_off, bs_off, nw_off, E, HC, 20u, 1e-5f, 1e-6f, 1e-5f)) {
                fail("w10 hc_expand_pre failed", "hc_expand_pre", N, MIX, R, "w10");
            }

            const struct { ds4_gpu_tensor *a, *b; uint64_t words; const char *what; } cmp[] = {
                { tx_ref, tx_got, (uint64_t)R * N, "x" },
                { tc_ref, tc_got, (uint64_t)R * E, "collapsed" },
                { tn_ref, tn_got, (uint64_t)R * E, "normed" },
                { ts_ref, ts_got, (uint64_t)R * MIX, "split" },
                { tm_ref, tm_got, (uint64_t)R * MIX, "mix" },
            };
            for (size_t k = 0; k < 5u; k++) {
                uint32_t *ra = malloc((size_t)cmp[k].words * 4u);
                uint32_t *gb = malloc((size_t)cmp[k].words * 4u);
                ds4_gpu_tensor_read(cmp[k].a, 0, ra, cmp[k].words * 4u);
                ds4_gpu_tensor_read(cmp[k].b, 0, gb, cmp[k].words * 4u);
                if (memcmp(ra, gb, (size_t)cmp[k].words * 4u) != 0) {
                    fail(cmp[k].what, "w10_hc_expand_pre 0-ULP mismatch", N, MIX, R,
                         mode == 0 ? "pre" : (mode == 1 ? "expand" : "expand+add"));
                }
                free(gb); free(ra);
            }

            ds4_gpu_tensor *all[] = { tx_ref, tx_got, tc_ref, tc_got, tn_ref, tn_got, ts_ref, ts_got,
                                      tm_ref, tm_got, tb, ta, tbs, tp, tsi };
            for (size_t k = 0; k < sizeof(all) / sizeof(all[0]); k++) ds4_gpu_tensor_free(all[k]);
            free(hsi); free(hp); free(hb_sum); free(ha); free(hb); free(hx);
        }
    }

    {
        const uint32_t bench_rows[] = { 1u, 3u, 6u };
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(6ull * N * 4u);
        ds4_gpu_tensor *tc = ds4_gpu_tensor_alloc(6ull * E * 4u);
        ds4_gpu_tensor *tn = ds4_gpu_tensor_alloc(6ull * E * 4u);
        ds4_gpu_tensor *ts = ds4_gpu_tensor_alloc(6ull * MIX * 4u);
        ds4_gpu_tensor *tm = ds4_gpu_tensor_alloc(6ull * MIX * 4u);
        ds4_gpu_tensor *tb = ds4_gpu_tensor_alloc(6ull * E * 4u);
        ds4_gpu_tensor *ta = ds4_gpu_tensor_alloc(6ull * E * 4u);
        ds4_gpu_tensor *tp = ds4_gpu_tensor_alloc(6ull * N * 4u);
        ds4_gpu_tensor_fill_f32(tx, 0.05f, 6ull * N);
        ds4_gpu_tensor_fill_f32(tb, 0.03f, 6ull * E);
        ds4_gpu_tensor_fill_f32(ta, 0.01f, 6ull * E);
        ds4_gpu_tensor_fill_f32(tp, 0.02f, 6ull * N);
        ds4_gpu_tensor_fill_f32(ts, 0.10f, 6ull * MIX);

        setenv("DS4_GLM53_W10", "0", 1);
        if (ds4_gpu_glm53_hc_expand_pre_bf16_tensor(tx, tc, tn, ts, tm, tb, ta, tp, ts, 1u,
                hmap, total, 0u, sc_off, bs_off, nw_off, E, HC, 20u, 1e-5f, 1e-6f, 1e-5f) != 0) {
            fail("DS4_GLM53_W10=0 did not disable w10 hc_expand_pre", "hc_expand_pre", N, MIX, 1, "toggle");
        }
        unsetenv("DS4_GLM53_W10");

        const double t0_warm = now_s();
        while ((now_s() - t0_warm) < 0.16) {
            ds4_gpu_begin_commands();
            for (uint32_t i = 0; i < 64u; i++) {
                ds4_gpu_glm53_hc_expand_pre_bf16_tensor(tx, tc, tn, ts, tm, tb, ta, tp, ts, 3u,
                    hmap, total, (uint64_t)(i % RING) * stride, sc_off, bs_off, nw_off,
                    E, HC, 20u, 1e-5f, 1e-6f, 1e-5f);
            }
            ds4_gpu_end_commands();
        }

        for (size_t bi = 0; bi < 3u; bi++) {
            const uint32_t R = bench_rows[bi];
            const uint32_t iters = RING;
            ds4_gpu_tensor *txv = ds4_gpu_tensor_view(tx, 0, (uint64_t)R * N * 4u);
            ds4_gpu_tensor *tbv = ds4_gpu_tensor_view(tb, 0, (uint64_t)R * E * 4u);
            ds4_gpu_tensor *tav = ds4_gpu_tensor_view(ta, 0, (uint64_t)R * E * 4u);
            ds4_gpu_tensor *tpv = ds4_gpu_tensor_view(tp, 0, (uint64_t)R * N * 4u);
            ds4_gpu_tensor *tsv = ds4_gpu_tensor_view(ts, 0, (uint64_t)R * MIX * 4u);
            ds4_gpu_begin_commands();
            const double t0_old = now_s();
            for (uint32_t i = 0; i < iters; i++) {
                ds4_gpu_glm53_hc_expand_add_split_tensor(txv, tbv, tav, tpv, tsv, E, HC);
                ds4_gpu_hc_expand_pre_bf16_tensor(txv, tc, tn, ts, tm, NULL, NULL, NULL, R,
                    hmap, total, (uint64_t)i * stride, sc_off, bs_off, nw_off,
                    E, HC, 20u, 1e-5f, 1e-6f, 1e-5f);
            }
            ds4_gpu_end_commands();
            const double dt_old = (now_s() - t0_old) / iters;

            ds4_gpu_begin_commands();
            const double t0_w10 = now_s();
            for (uint32_t i = 0; i < iters; i++) {
                ds4_gpu_glm53_hc_expand_pre_bf16_tensor(txv, tc, tn, ts, tm, tbv, tav, tpv, tsv, R,
                    hmap, total, (uint64_t)i * stride, sc_off, bs_off, nw_off,
                    E, HC, 20u, 1e-5f, 1e-6f, 1e-5f);
            }
            ds4_gpu_end_commands();
            const double dt_w10 = (now_s() - t0_w10) / iters;
            ds4_gpu_tensor_free(tsv); ds4_gpu_tensor_free(tpv);
            ds4_gpu_tensor_free(tav); ds4_gpu_tensor_free(tbv); ds4_gpu_tensor_free(txv);
            const double active_bytes = (double)w_bytes + (double)R * ((double)(2u * N + 4u * E) * 4.0);
            const double gbs_old = active_bytes / dt_old / 1e9;
            const double gbs_w10 = active_bytes / dt_w10 / 1e9;
            printf("w10_glm53_hc_add_expand_pre_cold_dram rows=%u (200 MiB rotated): split_2disp=%5.1f us (%5.1f GB/s), "
                   "w10_fused=%5.1f us (%5.1f GB/s, %.1f%% of 1228.8 GB/s, %.1f%% of 614.4 GB/s, %.2fx) [0-ULP PASS]\n",
                   R, dt_old * 1e6, gbs_old, dt_w10 * 1e6, gbs_w10,
                   gbs_w10 / 1228.8 * 100.0, gbs_w10 / 614.4 * 100.0, dt_old / dt_w10);
        }
        ds4_gpu_tensor *all[] = { tx, tc, tn, ts, tm, tb, ta, tp };
        for (size_t k = 0; k < 8u; k++) ds4_gpu_tensor_free(all[k]);
    }
    ds4_gpu_set_model_map(g_map, g_map_bytes);
    munmap(hmap, total);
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
    check_w10_hc_expand_pre_0ulp_and_roofline();

    if (g_failures) {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("glm53 bf16 matvec: every shape, 1..16 tokens, wide/splitk/multi/pair, ok\n");
    return 0;
}
