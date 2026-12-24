#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

#define SENTINEL 12345.0f
#define SENTINEL_FLOATS 64u

enum { T_Q4_0 = 2, T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_F16 = 1000 };
typedef struct { const char *name; uint32_t type, block_values, block_bytes; } format;
static const format g_formats[] = {
    {"q8_0", T_Q8_0, 32, 34},   {"q4_0", T_Q4_0, 32, 18},
    {"q4_K", T_Q4_K, 256, 144}, {"q5_K", T_Q5_K, 256, 176},
    {"q6_K", T_Q6_K, 256, 210}, {"f16", T_F16, 1, 2},
};
#define N_FORMATS (sizeof(g_formats) / sizeof(g_formats[0]))
typedef struct { uint32_t in, out; } shape;
static const shape g_shapes[] = { {2048, 1024}, {4096, 576}, {1536, 2048}, {512, 64}, {1024, 256} };
#define N_SHAPES (sizeof(g_shapes) / sizeof(g_shapes[0]))
static const uint32_t g_rows[] = {9, 32, 64, 96, 128, 192, 200, 1088, 4128};
#define N_ROWS (sizeof(g_rows) / sizeof(g_rows[0]))
#define MAX_ROWS 4128u
#define MAX_IN 4096u

static int g_failures;
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd32(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float rndf(void) { return (float)((double)rnd32() / 4294967296.0 * 2.0 - 1.0); }

static uint16_t f32_to_f16(float v) {
    __fp16 h = (__fp16)v; uint16_t u; memcpy(&u, &h, 2); return u;
}
static float f16_to_f32(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }

static uint8_t *g_map;
static uint64_t g_map_bytes;
static uint64_t g_off[N_FORMATS][N_SHAPES];
static float *g_x;

static uint64_t g_f32_off;
static uint64_t row_bytes(const format *f, uint32_t in) { return (uint64_t)in / f->block_values * f->block_bytes; }

static void fill_weights(const format *f, uint8_t *w, uint32_t in, uint32_t out) {
    const uint64_t bytes = row_bytes(f, in) * out;
    for (uint64_t i = 0; i < bytes; i++) w[i] = (uint8_t)rnd32();
    const float sc = 1.0f / sqrtf((float)in);
    for (uint64_t b = 0; b < bytes; b += f->block_bytes) {
        uint8_t *blk = w + b;
        const uint16_t d = f32_to_f16(sc * (0.02f + 0.01f * (float)(rnd32() % 8)));
        switch (f->type) {
        case T_Q8_0: case T_Q4_0: memcpy(blk, &d, 2); break;
        case T_Q4_K: case T_Q5_K: {
            const uint16_t dmin = f32_to_f16(sc * 0.01f);
            memcpy(blk, &d, 2); memcpy(blk + 2, &dmin, 2); break;
        }
        case T_Q6_K: memcpy(blk + 208, &d, 2); break;
        case T_F16: {
            const uint16_t v = f32_to_f16(rndf() * sc * 1.7f); memcpy(blk, &v, 2); break;
        }
        }
    }
}

static void build(void) {
    uint64_t total = 0;
    for (uint32_t f = 0; f < N_FORMATS; f++) {
        for (uint32_t s = 0; s < N_SHAPES; s++) {
            g_off[f][s] = total;
            total += (row_bytes(&g_formats[f], g_shapes[s].in) * g_shapes[s].out + 16383u) & ~16383ull;
        }
    }
    g_f32_off = total;
    total += (2048ull * 1024ull * 4ull + 16383u) & ~16383ull;
    g_map_bytes = (total + 16383u) & ~16383ull;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); exit(1); }
    for (uint32_t f = 0; f < N_FORMATS; f++)
        for (uint32_t s = 0; s < N_SHAPES; s++)
            fill_weights(&g_formats[f], g_map + g_off[f][s], g_shapes[s].in, g_shapes[s].out);
    for (uint64_t i = 0; i < 2048ull * 1024ull; i++) ((float *)(g_map + g_f32_off))[i] = rndf() * 0.1f;
    g_x = malloc((uint64_t)MAX_ROWS * MAX_IN * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)MAX_ROWS * MAX_IN; i++) g_x[i] = rndf() * 2.0f;
}

static ds4_gpu_tensor *g_tx, *g_to;

static float *run(uint32_t f, uint32_t s, uint32_t rows, const char *kernel, bool quality) {
    const format *fm = &g_formats[f];
    const shape *sh = &g_shapes[s];
    const uint64_t on = (uint64_t)rows * sh->out;
    float *xs = malloc((uint64_t)rows * sh->in * sizeof(float));
    for (uint32_t r = 0; r < rows; r++) memcpy(xs + (uint64_t)r * sh->in, g_x + (uint64_t)r * MAX_IN, sh->in * sizeof(float));
    float *got = malloc((on + SENTINEL_FLOATS) * sizeof(float));
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < on; i++) got[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
    if (kernel) setenv("DS4_CORE_MM_KERNEL", kernel, 1); else unsetenv("DS4_CORE_MM_KERNEL");
    ds4_gpu_set_quality(quality);
    int ok = ds4_gpu_tensor_write(g_tx, 0, xs, (uint64_t)rows * sh->in * sizeof(float)) &&
             ds4_gpu_tensor_write(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
    if (ok) {
        if (fm->type == T_Q8_0) ok = ds4_gpu_matmul_q8_0_tensor(g_to, g_map, g_map_bytes, g_off[f][s], sh->in, sh->out, g_tx, rows);
        else if (fm->type == T_F16) ok = ds4_gpu_matmul_f16_tensor(g_to, g_map, g_map_bytes, g_off[f][s], sh->in, sh->out, g_tx, rows);
        else ok = ds4_gpu_matmul_quant_tensor(g_to, g_map, g_map_bytes, g_off[f][s], fm->type, sh->in, sh->out, g_tx, rows);
    }
    ok = ok && ds4_gpu_tensor_read(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
    ds4_gpu_set_quality(false);
    if (!ok) { printf("FAIL %s %u->%u rows %u: the call failed\n", fm->name, sh->in, sh->out, rows); g_failures++; }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (got[on + i] != SENTINEL) {
        printf("FAIL %s %u->%u rows %u kernel %s: wrote past the output\n", fm->name, sh->in, sh->out, rows, kernel ? kernel : "auto");
        g_failures++; break;
    }
    free(xs);
    return got;
}

static void check_close(uint32_t f, uint32_t s, uint32_t rows, const float *got, const float *ref, const char *what) {
    const shape *sh = &g_shapes[s];
    uint32_t bad = 0;
    for (uint32_t r = 0; r < rows; r++) {
        double mag = 0.0;
        for (uint32_t o = 0; o < sh->out; o++) mag = fmax(mag, fabs((double)ref[(uint64_t)r * sh->out + o]));
        for (uint32_t o = 0; o < sh->out; o++) {
            const float g = got[(uint64_t)r * sh->out + o], e = ref[(uint64_t)r * sh->out + o];
            if (!isfinite(g) || !isfinite(e) || fabs((double)g - e) > mag / 1024.0 + 1.0e-6) {
                if (bad++ < 3) printf("FAIL %s %u->%u rows %u %s: row %u col %u got %.9g, simdgroup %.9g (row max %.3g)\n",
                                      g_formats[f].name, sh->in, sh->out, rows, what, r, o, g, e, mag);
            }
        }
    }
    if (bad) g_failures++;
}

static void kslice_case(uint32_t rows, uint32_t k_off, uint32_t k_cnt) {
    const uint32_t s = 0, f = 0;
    const shape *sh = &g_shapes[s];
    float *xs = malloc((uint64_t)rows * sh->in * sizeof(float));
    for (uint32_t r = 0; r < rows; r++) memcpy(xs + (uint64_t)r * sh->in, g_x + (uint64_t)r * MAX_IN, sh->in * sizeof(float));
    const uint64_t on = (uint64_t)rows * sh->out;
    float *got = malloc((on + SENTINEL_FLOATS) * sizeof(float));
    for (uint64_t i = 0; i < on; i++) got[i] = NAN;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
    unsetenv("DS4_CORE_MM_KERNEL");
    if (!ds4_gpu_tensor_write(g_tx, 0, xs, (uint64_t)rows * sh->in * sizeof(float)) ||
        !ds4_gpu_tensor_write(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float)) ||
        !ds4_gpu_matmul_q8_0_kslice_rows_tensor(g_to, g_map, g_map_bytes, g_off[f][s], sh->in, sh->out, k_off, k_cnt, g_tx, rows) ||
        !ds4_gpu_tensor_read(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float))) {
        printf("FAIL kslice rows %u k %u+%u: the call failed\n", rows, k_off, k_cnt); g_failures++;
    }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (got[on + i] != SENTINEL) { printf("FAIL kslice: wrote past the output\n"); g_failures++; break; }
    const uint8_t *w = g_map + g_off[f][s];
    const uint64_t rb = row_bytes(&g_formats[f], sh->in);
    uint32_t bad = 0;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t o = 0; o < sh->out; o++) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = k_off; k < k_off + k_cnt; k++) {
                const uint8_t *blk = w + (uint64_t)o * rb + (uint64_t)(k / 32) * 34;
                uint16_t d; memcpy(&d, blk, 2);
                const float wv = f16_to_f32(f32_to_f16((float)(int8_t)blk[2 + k % 32] * f16_to_f32(d)));
                const float xv = f16_to_f32(f32_to_f16(g_x[(uint64_t)r * MAX_IN + k]));
                ref += (double)wv * xv; mag += fabs((double)wv * xv);
            }
            const float g = got[(uint64_t)r * sh->out + o];
            if (!isfinite(g) || fabs((double)g - ref) > 1.0e-5 * mag + 1.0e-6) {
                if (bad++ < 3) printf("FAIL kslice rows %u k %u+%u: row %u col %u got %.9g, fp64 %.9g\n", rows, k_off, k_cnt, r, o, g, ref);
            }
        }
    }
    if (bad) g_failures++;
    free(xs); free(got);
}

static void attn_out_case(uint32_t n_tokens) {
    const uint32_t groups = 8, group_dim = 2048, rank = 128, out_dim = 256;
    const uint64_t hw = (uint64_t)groups * group_dim, lw = (uint64_t)groups * rank;
    float *heads = malloc((uint64_t)n_tokens * hw * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)n_tokens * hw; i++) heads[i] = rndf() * 2.0f;
    ds4_gpu_tensor *th = ds4_gpu_tensor_alloc((uint64_t)n_tokens * hw * sizeof(float));
    ds4_gpu_tensor *tl = ds4_gpu_tensor_alloc((uint64_t)n_tokens * lw * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)n_tokens * out_dim * sizeof(float));
    ds4_gpu_tensor *t1 = ds4_gpu_tensor_alloc((uint64_t)n_tokens * hw * sizeof(float));
    ds4_gpu_tensor *t2 = ds4_gpu_tensor_alloc((uint64_t)n_tokens * hw * sizeof(float));
    float *low = malloc((uint64_t)n_tokens * lw * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)n_tokens * lw; i++) low[i] = NAN;
    unsetenv("DS4_CORE_MM_KERNEL");
    if (!th || !tl || !to || !t1 || !t2 ||
        !ds4_gpu_tensor_write(th, 0, heads, (uint64_t)n_tokens * hw * sizeof(float)) ||
        !ds4_gpu_tensor_write(tl, 0, low, (uint64_t)n_tokens * lw * sizeof(float)) ||
        !ds4_gpu_attention_output_q8_batch_tensor(to, tl, t1, t2, g_map, g_map_bytes, g_off[0][0], g_off[0][4],
                                                  group_dim, rank, groups, out_dim, th, n_tokens) ||
        !ds4_gpu_tensor_read(tl, 0, low, (uint64_t)n_tokens * lw * sizeof(float))) {
        printf("FAIL attention output %u tokens: the call failed\n", n_tokens); g_failures++;
    }
    const uint8_t *w = g_map + g_off[0][0];
    const uint64_t rb = row_bytes(&g_formats[0], group_dim);
    uint32_t bad = 0;
    for (uint32_t t = 0; t < n_tokens; t++) {
        for (uint32_t r = 0; r < lw; r++) {
            const uint32_t g = r / rank;
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < group_dim; k++) {
                const uint8_t *blk = w + (uint64_t)r * rb + (uint64_t)(k / 32) * 34;
                uint16_t d; memcpy(&d, blk, 2);
                const float wv = f16_to_f32(f32_to_f16((float)(int8_t)blk[2 + k % 32] * f16_to_f32(d)));
                const float xv = f16_to_f32(f32_to_f16(heads[(uint64_t)t * hw + (uint64_t)g * group_dim + k]));
                ref += (double)wv * xv; mag += fabs((double)wv * xv);
            }
            const float got = low[(uint64_t)t * lw + r];
            if (!isfinite(got) || fabs((double)got - ref) > 1.0e-5 * mag + 1.0e-6) {
                if (bad++ < 3) printf("FAIL attention output %u tokens: token %u low %u got %.9g, fp64 %.9g\n", n_tokens, t, r, got, ref);
            }
        }
    }
    if (bad) g_failures++;
    ds4_gpu_tensor_free(th); ds4_gpu_tensor_free(tl); ds4_gpu_tensor_free(to);
    ds4_gpu_tensor_free(t1); ds4_gpu_tensor_free(t2);
    free(heads); free(low);
}

static bool attn_out_run(float *low, float *out, const float *heads, uint32_t n_tokens, uint32_t room) {
    const uint32_t groups = 8, group_dim = 2048, rank = 128, out_dim = 256;
    const uint64_t hw = (uint64_t)groups * group_dim, lw = (uint64_t)groups * rank;
    const uint64_t out_floats = (uint64_t)n_tokens * out_dim + SENTINEL_FLOATS;
    float *poison = malloc((uint64_t)room * hw * sizeof(float));
    memcpy(poison, heads, (uint64_t)n_tokens * hw * sizeof(float));
    for (uint64_t i = (uint64_t)n_tokens * hw; i < (uint64_t)room * hw; i++) poison[i] = NAN;
    for (uint64_t i = 0; i < (uint64_t)room * lw; i++) low[i] = NAN;
    for (uint64_t i = 0; i < out_floats; i++) out[i] = i < (uint64_t)n_tokens * out_dim ? NAN : SENTINEL;
    ds4_gpu_tensor *th = ds4_gpu_tensor_alloc((uint64_t)room * hw * sizeof(float));
    ds4_gpu_tensor *tl = ds4_gpu_tensor_alloc((uint64_t)room * lw * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc(out_floats * sizeof(float));
    unsetenv("DS4_CORE_MM_KERNEL");
    const bool ok = th && tl && to &&
        ds4_gpu_tensor_write(th, 0, poison, (uint64_t)room * hw * sizeof(float)) &&
        ds4_gpu_tensor_write(tl, 0, low, (uint64_t)room * lw * sizeof(float)) &&
        ds4_gpu_tensor_write(to, 0, out, out_floats * sizeof(float)) &&
        ds4_gpu_attention_output_q8_batch_tensor(to, tl, tl, tl, g_map, g_map_bytes, g_off[0][0], g_off[0][4],
                                                 group_dim, rank, groups, out_dim, th, n_tokens) &&
        ds4_gpu_tensor_read(tl, 0, low, (uint64_t)room * lw * sizeof(float)) &&
        ds4_gpu_tensor_read(to, 0, out, out_floats * sizeof(float));
    ds4_gpu_tensor_free(th); ds4_gpu_tensor_free(tl); ds4_gpu_tensor_free(to);
    free(poison);
    return ok;
}

static void attn_out_pad_case(uint32_t n_tokens, uint32_t aligned) {
    const uint32_t groups = 8, group_dim = 2048, rank = 128, out_dim = 256;
    const uint64_t hw = (uint64_t)groups * group_dim, lw = (uint64_t)groups * rank;
    float *heads = malloc((uint64_t)aligned * hw * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)aligned * hw; i++) heads[i] = rndf() * 2.0f;
    float *low_pad = malloc((uint64_t)aligned * lw * sizeof(float)), *low_al = malloc((uint64_t)aligned * lw * sizeof(float));
    float *out_pad = malloc(((uint64_t)aligned * out_dim + SENTINEL_FLOATS) * sizeof(float));
    float *out_al = malloc(((uint64_t)aligned * out_dim + SENTINEL_FLOATS) * sizeof(float));
    if (!attn_out_run(low_pad, out_pad, heads, n_tokens, aligned) || !attn_out_run(low_al, out_al, heads, aligned, aligned)) {
        printf("FAIL attention output %u tokens padded to %u: the call failed\n", n_tokens, aligned); g_failures++;
    }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++)
        if (out_pad[(uint64_t)n_tokens * out_dim + i] != SENTINEL) {
            printf("FAIL attention output %u tokens padded to %u: wrote past the output\n", n_tokens, aligned); g_failures++; break;
        }
    if (memcmp(low_pad, low_al, (uint64_t)n_tokens * lw * sizeof(float)) != 0 ||
        memcmp(out_pad, out_al, (uint64_t)n_tokens * out_dim * sizeof(float)) != 0) {
        printf("FAIL attention output %u tokens padded to %u: its rows part from the aligned call's\n", n_tokens, aligned);
        g_failures++;
    }
    uint32_t bad = 0;
    const uint8_t *w = g_map + g_off[0][0];
    const uint64_t rb = row_bytes(&g_formats[0], group_dim);
    for (uint32_t t = 0; t < n_tokens && t < 300u; t += t < 64u ? 1u : 37u) {
        for (uint32_t r = 0; r < lw; r++) {
            const uint32_t g = r / rank;
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < group_dim; k++) {
                const uint8_t *blk = w + (uint64_t)r * rb + (uint64_t)(k / 32) * 34;
                uint16_t d; memcpy(&d, blk, 2);
                const float wv = f16_to_f32(f32_to_f16((float)(int8_t)blk[2 + k % 32] * f16_to_f32(d)));
                const float xv = f16_to_f32(f32_to_f16(heads[(uint64_t)t * hw + (uint64_t)g * group_dim + k]));
                ref += (double)wv * xv; mag += fabs((double)wv * xv);
            }
            const float got = low_pad[(uint64_t)t * lw + r];
            if (!isfinite(got) || fabs((double)got - ref) > 1.0e-5 * mag + 1.0e-6) {
                if (bad++ < 3) printf("FAIL attention output %u tokens padded to %u: token %u low %u got %.9g, fp64 %.9g\n",
                                      n_tokens, aligned, t, r, got, ref);
            }
        }
    }
    if (bad) g_failures++;
    free(heads); free(low_pad); free(low_al); free(out_pad); free(out_al);
}

static void attn_out_q4k_case(uint32_t n_tokens) {
    const uint32_t groups = 8, group_dim = 2048, rank = 128, out_dim = 256;
    const uint64_t hw = (uint64_t)groups * group_dim, lw = (uint64_t)groups * rank;
    float *heads = malloc((uint64_t)n_tokens * hw * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)n_tokens * hw; i++) heads[i] = rndf() * 2.0f;
    float *low[2] = { malloc((uint64_t)n_tokens * lw * sizeof(float)), malloc((uint64_t)n_tokens * lw * sizeof(float)) };
    for (int q = 0; q < 2; q++) {
        ds4_gpu_tensor *th = ds4_gpu_tensor_alloc((uint64_t)n_tokens * hw * sizeof(float));
        ds4_gpu_tensor *tl = ds4_gpu_tensor_alloc((uint64_t)n_tokens * lw * sizeof(float));
        ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)n_tokens * out_dim * sizeof(float));
        ds4_gpu_tensor *t1 = ds4_gpu_tensor_alloc((uint64_t)n_tokens * hw * sizeof(float));
        ds4_gpu_tensor *t2 = ds4_gpu_tensor_alloc((uint64_t)n_tokens * hw * sizeof(float));
        for (uint64_t i = 0; i < (uint64_t)n_tokens * lw; i++) low[q][i] = NAN;
        ds4_gpu_set_quality(q == 0);
        if (!th || !tl || !to || !t1 || !t2 ||
            !ds4_gpu_tensor_write(th, 0, heads, (uint64_t)n_tokens * hw * sizeof(float)) ||
            !ds4_gpu_tensor_write(tl, 0, low[q], (uint64_t)n_tokens * lw * sizeof(float)) ||
            !ds4_gpu_attention_output_q4_K_batch_tensor(to, tl, t1, t2, g_map, g_map_bytes, g_off[2][0], g_off[0][4],
                                                        T_Q8_0, group_dim, rank, groups, out_dim, th, n_tokens) ||
            !ds4_gpu_tensor_read(tl, 0, low[q], (uint64_t)n_tokens * lw * sizeof(float))) {
            printf("FAIL Q4_K attention output %u tokens%s: the call failed\n", n_tokens, q ? "" : " (simdgroup)"); g_failures++;
        }
        ds4_gpu_set_quality(false);
        ds4_gpu_tensor_free(th); ds4_gpu_tensor_free(tl); ds4_gpu_tensor_free(to);
        ds4_gpu_tensor_free(t1); ds4_gpu_tensor_free(t2);
    }
    uint32_t bad = 0, same = 0;
    for (uint32_t t = 0; t < n_tokens; t++) {
        double mag = 0.0;
        for (uint32_t r = 0; r < lw; r++) mag = fmax(mag, fabs((double)low[0][(uint64_t)t * lw + r]));
        for (uint32_t r = 0; r < lw; r++) {
            const float g = low[1][(uint64_t)t * lw + r], e = low[0][(uint64_t)t * lw + r];
            if (!memcmp(&g, &e, sizeof(float))) same++;
            if (!isfinite(g) || !isfinite(e) || fabs((double)g - e) > mag / 1024.0 + 1.0e-6) {
                if (bad++ < 3) printf("FAIL Q4_K attention output %u tokens: token %u low %u got %.9g, simdgroup %.9g\n", n_tokens, t, r, g, e);
            }
        }
    }
    if (same == (uint64_t)n_tokens * lw) { printf("FAIL Q4_K attention output %u tokens: the tensor path never ran\n", n_tokens); g_failures++; }
    if (bad) g_failures++;
    free(heads); free(low[0]); free(low[1]);
}

static float *same_input_run(bool bracket, uint32_t rows) {
    const format *q8 = &g_formats[0];
    uint32_t q4k = 0, f16 = 0;
    for (uint32_t f = 0; f < N_FORMATS; f++) {
        if (g_formats[f].type == T_Q4_K) q4k = f;
        if (g_formats[f].type == T_F16) f16 = f;
    }
    const uint64_t xa = 0, xb = (uint64_t)rows * 2048u * 4u, xc = 2u * xb;
    const uint64_t on = (uint64_t)rows * 1024u;
    float *xs = malloc((uint64_t)rows * 2048u * 3u * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)rows * 2048u * 3u; i++) xs[i] = g_x[i % ((uint64_t)MAX_ROWS * MAX_IN)];
    float *outs = calloc(4u * on, sizeof(float));
    int ok = ds4_gpu_tensor_write(g_tx, 0, xs, (uint64_t)rows * 2048u * 3u * sizeof(float)) &&
             ds4_gpu_tensor_write(g_to, 0, outs, 4u * on * sizeof(float));
    ds4_gpu_tensor *va = ds4_gpu_tensor_view(g_tx, xa, (uint64_t)rows * 2048u * 4u);
    ds4_gpu_tensor *vb = ds4_gpu_tensor_view(g_tx, xb, (uint64_t)rows * 2048u * 4u);
    ds4_gpu_tensor *vc = ds4_gpu_tensor_view(g_tx, xc, (uint64_t)rows * 1536u * 4u);
    ds4_gpu_tensor *o[4];
    for (uint32_t i = 0; i < 4; i++) o[i] = ds4_gpu_tensor_view(g_to, (uint64_t)i * on * 4u, on * 4u);
    ok = ok && va && vb && vc && o[0] && o[1] && o[2] && o[3] && ds4_gpu_begin_commands();
    if (ok) {
        if (bracket) ds4_gpu_core_mm_same_input(1);
        ok = ds4_gpu_matmul_f16_tensor(o[0], g_map, g_map_bytes, g_off[f16][0], 2048, 1024, vb, rows) &&
             ds4_gpu_matmul_q8_0_tensor(o[1], g_map, g_map_bytes, g_off[0][0], 2048, 1024, va, rows) &&
             ds4_gpu_matmul_quant_tensor(o[2], g_map, g_map_bytes, g_off[q4k][0], T_Q4_K, 2048, 1024, va, rows);
        if (bracket) ds4_gpu_core_mm_same_input(0);
        ok = ok && ds4_gpu_matmul_q8_0_tensor(va, g_map, g_map_bytes, g_off[0][2], 1536, 2048, vc, rows);
        if (bracket) ds4_gpu_core_mm_same_input(1);
        ok = ok && ds4_gpu_matmul_q8_0_tensor(o[3], g_map, g_map_bytes, g_off[0][0], 2048, 1024, va, rows);
        if (bracket) ds4_gpu_core_mm_same_input(0);
        ok = ds4_gpu_end_commands() && ok;
    }
    ok = ok && ds4_gpu_tensor_read(g_to, 0, outs, 4u * on * sizeof(float));
    if (!ok) { printf("FAIL same-input %s rows %u: a call failed\n", bracket ? "bracketed" : "plain", rows); g_failures++; }
    (void)q8;
    ds4_gpu_tensor_free(va); ds4_gpu_tensor_free(vb); ds4_gpu_tensor_free(vc);
    for (uint32_t i = 0; i < 4; i++) ds4_gpu_tensor_free(o[i]);
    free(xs);
    return outs;
}

static void same_input_case(uint32_t rows) {
    const uint64_t on = (uint64_t)rows * 1024u;
    float *plain = same_input_run(false, rows), *held = same_input_run(true, rows);
    static const char *what[4] = {"F16 on other rows", "Q8_0 on the rows (at another offset than the F16's)",
                                  "Q4_K on the same rows", "Q8_0 on the rows rewritten"};
    for (uint32_t i = 0; i < 4; i++) {
        if (memcmp(plain + i * on, held + i * on, on * sizeof(float)) != 0) {
            printf("FAIL same-input rows %u: %s parts from the unbracketed run\n", rows, what[i]); g_failures++;
        }
    }
    if (memcmp(plain + on, plain + 3u * on, on * sizeof(float)) == 0) {
        printf("FAIL same-input rows %u: the rewrite left the rows as they were, so (9) checks nothing\n", rows); g_failures++;
    }
    free(plain); free(held);
}

static void f32_case(uint32_t rows) {
    const uint32_t in = 2048, out = 1024;
    const uint64_t on = (uint64_t)rows * out, expect = rows - rows % 32u;
    float *xs = malloc((uint64_t)rows * in * sizeof(float));
    for (uint32_t r = 0; r < rows; r++) memcpy(xs + (uint64_t)r * in, g_x + (uint64_t)r * MAX_IN, in * sizeof(float));
    float *got = malloc((on + SENTINEL_FLOATS) * sizeof(float));
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < on; i++) got[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
    uint64_t done = 0;
    int ok = ds4_gpu_tensor_write(g_tx, 0, xs, (uint64_t)rows * in * sizeof(float)) &&
             ds4_gpu_tensor_write(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
    if (ok) done = ds4_gpu_matmul_f32_rows_core_tensor(g_to, g_map, g_map_bytes, g_f32_off, in, out, g_tx, rows);
    ok = ok && ds4_gpu_tensor_read(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
    if (!ok || done != expect) {
        printf("FAIL f32 rows %u: encoded %llu rows, expected %llu\n", rows, (unsigned long long)done, (unsigned long long)expect);
        g_failures++;
    }
    const float *w = (const float *)(g_map + g_f32_off);
    uint32_t bad = 0;
    for (uint32_t r = 0; r < rows; r++) {
        if (r >= done) {
            for (uint32_t c = 0; c < out; c++) if (memcmp(&got[(uint64_t)r * out + c], &pf, 4)) { bad++; break; }
            continue;
        }
        double ref[1024], mx = 0.0;
        for (uint32_t c = 0; c < out; c++) {
            double a = 0.0;
            for (uint32_t k = 0; k < in; k++)
                a += (double)f16_to_f32(f32_to_f16(w[(uint64_t)c * in + k])) * (double)f16_to_f32(f32_to_f16(xs[(uint64_t)r * in + k]));
            ref[c] = a; if (fabs(a) > mx) mx = fabs(a);
        }
        for (uint32_t c = 0; c < out; c++) {
            const float g = got[(uint64_t)r * out + c];
            if (!isfinite(g) || fabs((double)g - ref[c]) > mx / 1024.0 + 1e-6) { if (bad++ < 3) printf("FAIL f32 rows %u: row %u col %u got %g, fp64 %g\n", rows, r, c, g, ref[c]); }
        }
    }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (got[on + i] != SENTINEL) { bad++; printf("FAIL f32 rows %u: wrote past the output\n", rows); break; }
    if (bad) g_failures++;
    free(xs); free(got);
}

static float *run_rows(uint32_t f, uint32_t s, uint32_t row0, uint32_t rows, uint32_t pad_to);
static uint32_t g_staged_cases;

static void staged_small_case(uint32_t f, uint32_t s, uint32_t rows) {
    const shape *sh = &g_shapes[s];
    const uint64_t on = (uint64_t)rows * sh->out;
    float *simd = run(f, s, rows, NULL, true);
    float *before = run(f, s, rows, NULL, false);
    unsetenv("DS4_CORE_MM_STAGED_SMALL");
    unsetenv("DS4_CORE_MM_SPLITK");
    float *got = run(f, s, rows, NULL, false);
    float *pad = run_rows(f, s, 0, rows, (rows + 31u) & ~31u);
    setenv("DS4_CORE_MM_STAGED_SMALL", "0", 1);
    setenv("DS4_CORE_MM_SPLITK", "0", 1);
    if (memcmp(got, pad, on * sizeof(float)) != 0) {
        printf("FAIL staged %s %u->%u rows %u: the rows are not the core kernels' on them padded\n",
               g_formats[f].name, sh->in, sh->out, rows);
        g_failures++;
    }
    if (memcmp(got, before, on * sizeof(float)) == 0) {
        printf("FAIL staged %s %u->%u rows %u: the defaults match DS4_CORE_MM_STAGED_SMALL=0 DS4_CORE_MM_SPLITK=0, so the staged tile did not take the rows\n",
               g_formats[f].name, sh->in, sh->out, rows);
        g_failures++;
    }
    check_close(f, s, rows, got, simd, "staged small");
    g_staged_cases++;
    free(simd); free(before); free(got); free(pad);
}

static void staged_split_case(uint32_t f, uint32_t s, uint32_t rows) {
    const shape *sh = &g_shapes[s];
    const uint64_t on = (uint64_t)rows * sh->out;
    float *simd = run(f, s, rows, NULL, true);
    float *whole = run(f, s, rows, NULL, false);
    unsetenv("DS4_CORE_MM_SPLITK");
    float *split = run(f, s, rows, NULL, false);
    setenv("DS4_CORE_MM_SPLITK", "0", 1);
    if (memcmp(split, whole, on * sizeof(float)) == 0) {
        printf("FAIL split %s %u->%u rows %u: the default matches DS4_CORE_MM_SPLITK=0, so the staged tile did not run\n",
               g_formats[f].name, sh->in, sh->out, rows);
        g_failures++;
    }
    check_close(f, s, rows, split, simd, "split K");
    g_staged_cases++;
    free(simd); free(whole); free(split);
}

static float *run_rows(uint32_t f, uint32_t s, uint32_t row0, uint32_t rows, uint32_t pad_to) {
    const format *fm = &g_formats[f];
    const shape *sh = &g_shapes[s];
    const uint32_t n = pad_to > rows ? pad_to : rows;
    const uint64_t on = (uint64_t)n * sh->out;
    float *xs = calloc((uint64_t)n * sh->in, sizeof(float));
    for (uint32_t r = 0; r < rows; r++) memcpy(xs + (uint64_t)r * sh->in, g_x + (uint64_t)(row0 + r) * MAX_IN, sh->in * sizeof(float));
    float *got = malloc((on + SENTINEL_FLOATS) * sizeof(float));
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < on; i++) got[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
    unsetenv("DS4_CORE_MM_KERNEL");
    int ok = ds4_gpu_tensor_write(g_tx, 0, xs, (uint64_t)n * sh->in * sizeof(float)) &&
             ds4_gpu_tensor_write(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
    if (ok) {
        if (fm->type == T_Q8_0) ok = ds4_gpu_matmul_q8_0_tensor(g_to, g_map, g_map_bytes, g_off[f][s], sh->in, sh->out, g_tx, n);
        else if (fm->type == T_F16) ok = ds4_gpu_matmul_f16_tensor(g_to, g_map, g_map_bytes, g_off[f][s], sh->in, sh->out, g_tx, n);
        else ok = ds4_gpu_matmul_quant_tensor(g_to, g_map, g_map_bytes, g_off[f][s], fm->type, sh->in, sh->out, g_tx, n);
    }
    ok = ok && ds4_gpu_tensor_read(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
    if (!ok) { printf("FAIL tail %s rows %u: the call failed\n", fm->name, n); g_failures++; }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (got[on + i] != SENTINEL) {
        printf("FAIL tail %s rows %u: wrote past the output\n", fm->name, n); g_failures++; break;
    }
    free(xs);
    return got;
}

static uint32_t g_tail_cases;

static void tail_case(uint32_t f, uint32_t s, uint32_t rows) {
    const shape *sh = &g_shapes[s];
    const uint32_t core = (uint32_t)ds4_gpu_matmul_core_rows(rows), tail = rows - core;
    setenv("DS4_CORE_MM_TAIL", "0", 1);
    float *off = run_rows(f, s, 0, rows, 0);
    float *simd = run(f, s, rows, NULL, true);
    setenv("DS4_CORE_MM_TAIL", "1", 1);
    float *on = run_rows(f, s, 0, rows, 0);
    float *pad = run_rows(f, s, core, tail, 32);
    unsetenv("DS4_CORE_MM_TAIL");
    const uint64_t oc = (uint64_t)core * sh->out, ot = (uint64_t)tail * sh->out;
    if (memcmp(off, on, oc * sizeof(float)) != 0) {
        printf("FAIL tail %s %u->%u rows %u: the core rows moved with the tail switch\n", g_formats[f].name, sh->in, sh->out, rows);
        g_failures++;
    }
    if (memcmp(on + oc, pad, ot * sizeof(float)) != 0) {
        printf("FAIL tail %s %u->%u rows %u: the %u tail rows are not the core kernel's on them padded\n",
               g_formats[f].name, sh->in, sh->out, rows, tail);
        g_failures++;
    }
    if (memcmp(off + oc, on + oc, ot * sizeof(float)) == 0) {
        printf("FAIL tail %s %u->%u rows %u: the tail rows did not change, so the tensor path did not take them\n",
               g_formats[f].name, sh->in, sh->out, rows);
        g_failures++;
    }
    check_close(f, s, rows, on, simd, "tail");
    g_tail_cases++;
    free(off); free(simd); free(on); free(pad);
}

static void producer_half_case(uint32_t rows) {
    const uint64_t n = (uint64_t)rows * 2048u, on = (uint64_t)rows * 1024u;
    float *xs = malloc(2u * n * sizeof(float));
    for (uint64_t i = 0; i < 2u * n; i++) xs[i] = g_x[i % ((uint64_t)MAX_ROWS * MAX_IN)];
    uint16_t *xh = malloc(n * sizeof(uint16_t));
    float *outs[3];
    ds4_gpu_tensor *th = ds4_gpu_tensor_alloc(n * sizeof(uint16_t));
    ds4_gpu_tensor *va = ds4_gpu_tensor_view(g_tx, 0, n * 4u), *vb = ds4_gpu_tensor_view(g_tx, n * 4u, n * 4u);
    ds4_gpu_tensor *o0 = ds4_gpu_tensor_view(g_to, 0, on * 4u), *o1 = ds4_gpu_tensor_view(g_to, on * 4u, on * 4u);
    ds4_gpu_tensor *o2 = ds4_gpu_tensor_view(g_to, 2u * on * 4u, on * 4u);
    for (int arm = 0; arm < 3; arm++) {
        for (uint64_t i = 0; i < n; i++) xh[i] = (uint16_t)(f32_to_f16(xs[i]) ^ (arm == 2 ? 1u : 0u));
        outs[arm] = calloc(3u * on, sizeof(float));
        int ok = th && va && vb && o0 && o1 && o2 &&
                 ds4_gpu_tensor_write(g_tx, 0, xs, 2u * n * sizeof(float)) &&
                 ds4_gpu_tensor_write(th, 0, xh, n * sizeof(uint16_t)) &&
                 ds4_gpu_tensor_write(g_to, 0, outs[arm], 3u * on * sizeof(float)) && ds4_gpu_begin_commands();
        if (ok) {
            if (arm) ok = ds4_gpu_core_mm_rows_have_half(va, th, n);
            ok = ok && ds4_gpu_matmul_q8_0_tensor(o0, g_map, g_map_bytes, g_off[0][0], 2048, 1024, va, rows) &&
                 ds4_gpu_matmul_q8_0_tensor(o1, g_map, g_map_bytes, g_off[0][0], 2048, 1024, va, rows - 32u) &&
                 ds4_gpu_matmul_q8_0_tensor(o2, g_map, g_map_bytes, g_off[0][0], 2048, 1024, vb, rows);
            if (arm) ds4_gpu_core_mm_same_input(0);
            ok = ds4_gpu_end_commands() && ok;
        }
        ok = ok && ds4_gpu_tensor_read(g_to, 0, outs[arm], 3u * on * sizeof(float));
        if (!ok) { printf("FAIL producer-half rows %u arm %d: a call failed\n", rows, arm); g_failures++; }
    }
    const uint64_t on1 = (uint64_t)(rows - 32u) * 1024u;
    if (memcmp(outs[0], outs[1], on * sizeof(float)) != 0 || memcmp(outs[0] + on, outs[1] + on, on1 * sizeof(float)) != 0) {
        printf("FAIL producer-half rows %u: the registered copy parts from the conversion\n", rows); g_failures++;
    }
    if (memcmp(outs[0], outs[2], on * sizeof(float)) == 0) {
        printf("FAIL producer-half rows %u: a nudged copy changed nothing, so the matmul did not read it\n", rows); g_failures++;
    }
    if (memcmp(outs[0] + 2u * on, outs[2] + 2u * on, on * sizeof(float)) != 0) {
        printf("FAIL producer-half rows %u: rows at another offset took the registered copy\n", rows); g_failures++;
    }
    for (int arm = 0; arm < 3; arm++) free(outs[arm]);
    ds4_gpu_tensor_free(th); ds4_gpu_tensor_free(va); ds4_gpu_tensor_free(vb);
    ds4_gpu_tensor_free(o0); ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(o2);
    free(xs); free(xh);
}

enum { RC_IN = 6144, RC_OUT = 25600, RC_ROWS = 8192, RC_SIMD_ROWS = 191 };

typedef struct {
    uint16_t *w;
    uint64_t wbytes;
    ds4_gpu_tensor *tx, *to;
    float *x, *xs, *got;
    uint32_t pick[RC_ROWS];
} row_class;

static void row_class_pick(row_class *c, uint32_t rows) {
    for (uint32_t i = 0; i < RC_ROWS; i++) c->pick[i] = i;
    for (uint32_t i = 0; i < rows; i++) {
        const uint32_t j = i + rnd32() % (RC_ROWS - i), t = c->pick[i];
        c->pick[i] = c->pick[j]; c->pick[j] = t;
    }
}

static int row_class_run(row_class *c, const uint32_t *pick, uint32_t rows, uint32_t class_rows) {
    const uint64_t on = (uint64_t)rows * RC_OUT;
    for (uint32_t r = 0; r < rows; r++)
        memcpy(c->xs + (uint64_t)r * RC_IN, c->x + (uint64_t)pick[r] * RC_IN, RC_IN * sizeof(float));
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < on; i++) c->got[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) c->got[on + i] = SENTINEL;
    int ok = ds4_gpu_tensor_write(c->tx, 0, c->xs, (uint64_t)rows * RC_IN * sizeof(float)) &&
             ds4_gpu_tensor_write(c->to, 0, c->got, (on + SENTINEL_FLOATS) * sizeof(float));
    if (ok) ok = class_rows ?
        ds4_gpu_matmul_f16_tensor_class(c->to, c->w, c->wbytes, 0, RC_IN, RC_OUT, c->tx, rows, class_rows) :
        ds4_gpu_matmul_f16_tensor(c->to, c->w, c->wbytes, 0, RC_IN, RC_OUT, c->tx, rows);
    ok = ok && ds4_gpu_tensor_read(c->to, 0, c->got, (on + SENTINEL_FLOATS) * sizeof(float));
    if (!ok) { printf("FAIL row class f16 %u rows (class %u): the call failed\n", rows, class_rows); g_failures++; return 0; }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (c->got[on + i] != SENTINEL) {
        printf("FAIL row class f16 %u rows (class %u): wrote past the output\n", rows, class_rows); g_failures++; return 0;
    }
    return 1;
}

static uint32_t row_class_parted(const row_class *c, const float *ref, const uint32_t *ref_row, uint32_t rows) {
    uint32_t parted = 0;
    for (uint32_t r = 0; r < rows; r++)
        parted += memcmp(c->got + (uint64_t)r * RC_OUT, ref + (uint64_t)ref_row[r] * RC_OUT, RC_OUT * sizeof(float)) != 0;
    return parted;
}

static void exact_q8_nax_case(uint32_t s, uint32_t rows) {
    const shape *sh = &g_shapes[s];
    const uint64_t on = (uint64_t)rows * sh->out;
    float *xs = malloc((uint64_t)rows * sh->in * sizeof(float));
    for (uint32_t r = 0; r < rows; r++) memcpy(xs + (uint64_t)r * sh->in, g_x + (uint64_t)r * MAX_IN, sh->in * sizeof(float));
    float *got = malloc((on + SENTINEL_FLOATS) * sizeof(float));
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < on; i++) got[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
    int ok = ds4_gpu_tensor_write(g_tx, 0, xs, (uint64_t)rows * sh->in * sizeof(float)) &&
             ds4_gpu_tensor_write(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float)) &&
             ds4_gpu_matmul_q8_0_exact_nax_tensor(g_to, g_map, g_map_bytes, g_off[0][s], sh->in, sh->out, g_tx, rows) &&
             ds4_gpu_tensor_read(g_to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
    if (!ok) { printf("FAIL exact_q8_nax %u->%u rows %u: call failed\n", sh->in, sh->out, rows); g_failures++; }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (got[on + i] != SENTINEL) {
        printf("FAIL exact_q8_nax %u->%u rows %u: wrote past output\n", sh->in, sh->out, rows); g_failures++; break;
    }
    const uint8_t *w = g_map + g_off[0][s];
    const uint64_t rb = row_bytes(&g_formats[0], sh->in);
    double err2 = 0.0, ref2 = 0.0;
    uint32_t bad = 0;
    for (uint32_t r = 0; ok && r < rows; r++) {
        for (uint32_t o = 0; o < sh->out; o++) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < sh->in; k += 32) {
                const uint8_t *blk = w + (uint64_t)o * rb + (uint64_t)(k / 32) * 34;
                uint16_t du; memcpy(&du, blk, 2);
                const double d = (double)f16_to_f32(du);
                double bs = 0.0;
                for (uint32_t i = 0; i < 32; i++) {
                    const double term = (double)(int8_t)blk[2 + i] * (double)xs[(uint64_t)r * sh->in + k + i];
                    bs += term;
                    mag += fabs(term * d);
                }
                ref += bs * d;
            }
            const float g = got[(uint64_t)r * sh->out + o];
            const double diff = (double)g - ref;
            err2 += diff * diff;
            ref2 += ref * ref;
            if (!isfinite(g) || fabs(diff) > 1.0e-5 * mag + 1.0e-6) {
                if (bad++ < 3) printf("FAIL exact_q8_nax %u->%u rows %u: row %u col %u got %.9g fp64 %.9g\n",
                                      sh->in, sh->out, rows, r, o, g, ref);
            }
        }
    }
    const double rel = ref2 > 0.0 ? sqrt(err2 / ref2) : 0.0;
    if (ok && rel > 1.0e-6) {
        printf("FAIL exact_q8_nax %u->%u rows %u: rel_l2=%.3e > 1e-6\n", sh->in, sh->out, rows, rel);
        g_failures++;
    }
    if (bad) g_failures++;
    free(xs); free(got);
}

static void row_count_case(void) {
    row_class *c = calloc(1, sizeof(*c));
    c->wbytes = (uint64_t)RC_IN * RC_OUT * sizeof(uint16_t);
    c->w = mmap(NULL, c->wbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (c->w == MAP_FAILED) { perror("mmap"); exit(1); }
    const float sc = 1.7f / sqrtf((float)RC_IN);
    for (uint64_t i = 0; i < (uint64_t)RC_IN * RC_OUT; i++) c->w[i] = f32_to_f16(rndf() * sc);
    c->x = malloc((uint64_t)RC_ROWS * RC_IN * sizeof(float));
    c->xs = malloc((uint64_t)RC_ROWS * RC_IN * sizeof(float));
    c->got = malloc(((uint64_t)RC_ROWS * RC_OUT + SENTINEL_FLOATS) * sizeof(float));
    float *ref = malloc((uint64_t)RC_ROWS * RC_OUT * sizeof(float));
    float *small = malloc((uint64_t)RC_SIMD_ROWS * RC_OUT * sizeof(float));
    c->tx = ds4_gpu_tensor_alloc((uint64_t)RC_ROWS * RC_IN * sizeof(float));
    c->to = ds4_gpu_tensor_alloc(((uint64_t)RC_ROWS * RC_OUT + SENTINEL_FLOATS) * sizeof(float));
    if (!c->x || !c->xs || !c->got || !ref || !small || !c->tx || !c->to || !ds4_gpu_add_weight_map(c->w, c->wbytes)) {
        printf("FAIL row class f16: setup\n"); g_failures++; return;
    }
    for (uint64_t i = 0; i < (uint64_t)RC_ROWS * RC_IN; i++) c->x[i] = rndf() * 2.0f;
    unsetenv("DS4_CORE_MM_KERNEL"); unsetenv("DS4_CORE_MM_TAIL");
    unsetenv("DS4_CORE_MM_STAGED_SMALL"); unsetenv("DS4_CORE_MM_SPLITK");
    uint32_t identity[RC_ROWS];
    for (uint32_t i = 0; i < RC_ROWS; i++) identity[i] = i;
    if (!row_class_run(c, identity, RC_ROWS, 0)) return;
    memcpy(ref, c->got, (uint64_t)RC_ROWS * RC_OUT * sizeof(float));
    uint32_t cases = 0, plain_small_parted = 0, plain_small_rows = 0;
    const uint32_t tensor_rows[] = {4096, 2048, 1500, 1088, 1024, 1023, 1000, 999, 200, 192, 160, 96, 64, 32};
    for (uint32_t i = 0; i < sizeof(tensor_rows) / sizeof(*tensor_rows); i++) {
        const uint32_t rows = tensor_rows[i];
        row_class_pick(c, rows);
        if (!row_class_run(c, c->pick, rows, 0)) continue;
        const uint32_t parted = row_class_parted(c, ref, c->pick, rows);
        if (parted) {
            printf("FAIL row class f16 %u->%u: %u of %u rows part from the same rows of the %u-row call\n",
                   RC_IN, RC_OUT, parted, rows, RC_ROWS);
            g_failures++;
        }
        cases++;
    }
    const char *forced[] = {"rhs", "tile", "staged"};
    const uint32_t forced_rows[] = {4096, 1088, 1024, 160, 96, 64};
    for (uint32_t k = 0; k < 3; k++) {
        setenv("DS4_CORE_MM_KERNEL", forced[k], 1);
        for (uint32_t i = 0; i < sizeof(forced_rows) / sizeof(*forced_rows); i++) {
            const uint32_t rows = forced_rows[i];
            row_class_pick(c, rows);
            if (!row_class_run(c, c->pick, rows, 0)) continue;
            const uint32_t parted = row_class_parted(c, ref, c->pick, rows);
            if (parted) {
                printf("FAIL row class f16 %u rows forced %s: %u rows part from the same rows of the %u-row call\n",
                       rows, forced[k], parted, RC_ROWS);
                g_failures++;
            }
            cases++;
        }
    }
    unsetenv("DS4_CORE_MM_KERNEL");
    const uint32_t small_rows[] = {191, 40, 33, 31, 17, 9, 8, 5, 2, 1};
    for (uint32_t i = 0; i < sizeof(small_rows) / sizeof(*small_rows); i++) {
        row_class_pick(c, small_rows[i]);
        if (!row_class_run(c, c->pick, small_rows[i], 0)) continue;
        plain_small_parted += row_class_parted(c, ref, c->pick, small_rows[i]);
        plain_small_rows += small_rows[i];
    }
    setenv("DS4_CORE_MM_STAGED_SMALL", "0", 1); setenv("DS4_CORE_MM_SPLITK", "0", 1);
    const uint32_t class_case[][2] = {
        {1, 8192}, {2, 8192}, {5, 8192}, {8, 8192}, {9, 8192}, {17, 8192}, {31, 8192}, {32, 8192}, {33, 8192},
        {40, 8192}, {191, 8192}, {200, 8192}, {1023, 8192}, {1000, 4096}, {33, 4096}, {100, 200}, {191, 1023},
    };
    for (uint32_t i = 0; i < sizeof(class_case) / sizeof(*class_case); i++) {
        const uint32_t rows = class_case[i][0], class_rows = class_case[i][1];
        row_class_pick(c, rows);
        if (!row_class_run(c, c->pick, rows, class_rows)) continue;
        const uint32_t parted = row_class_parted(c, ref, c->pick, rows);
        if (parted) {
            printf("FAIL row class f16 %u rows of class %u: %u rows part from the same rows of the %u-row call\n",
                   rows, class_rows, parted, RC_ROWS);
            g_failures++;
        }
        cases++;
    }
    const uint32_t simd_class[] = {191, 40, 33, 31, 9};
    for (uint32_t k = 0; k < sizeof(simd_class) / sizeof(*simd_class); k++) {
        const uint32_t class_rows = simd_class[k];
        uint32_t pick[RC_SIMD_ROWS], local[RC_SIMD_ROWS];
        row_class_pick(c, class_rows);
        memcpy(pick, c->pick, class_rows * sizeof(uint32_t));
        if (!row_class_run(c, pick, class_rows, 0)) continue;
        memcpy(small, c->got, (uint64_t)class_rows * RC_OUT * sizeof(float));
        const uint32_t subsets[] = {1, 4, 8, 32, class_rows - 1u};
        for (uint32_t s = 0; s < sizeof(subsets) / sizeof(*subsets); s++) {
            const uint32_t rows = subsets[s];
            if (rows >= class_rows) continue;
            uint32_t sub[RC_SIMD_ROWS];
            for (uint32_t r = 0; r < rows; r++) { local[r] = (r * 7u + s) % class_rows; sub[r] = pick[local[r]]; }
            if (!row_class_run(c, sub, rows, class_rows)) continue;
            const uint32_t parted = row_class_parted(c, small, local, rows);
            if (parted) {
                printf("FAIL row class f16 %u rows of class %u: %u rows part from the same rows of the %u-row call\n",
                       rows, class_rows, parted, class_rows);
                g_failures++;
            }
            cases++;
        }
    }
    if (ds4_gpu_matmul_f16_tensor_class(c->to, c->w, c->wbytes, 0, RC_IN, RC_OUT, c->tx, 9, 8) ||
        ds4_gpu_matmul_f16_tensor_class(c->to, c->w, c->wbytes, 0, RC_IN, RC_OUT, c->tx, 4, 8) ||
        ds4_gpu_matmul_f16_tensor_class(c->to, c->w, c->wbytes, 0, RC_IN, RC_OUT, c->tx, 0, 100) ||
        !ds4_gpu_matmul_f16_class_holds(8, 8)) {
        printf("FAIL row class f16: a class the rows cannot keep was accepted, or an equal class refused\n"); g_failures++;
    }
    setenv("DS4_CORE_MM_TAIL", "0", 1);
    if (ds4_gpu_matmul_f16_class_holds(100, 4096) || !ds4_gpu_matmul_f16_class_holds(4096, 4096)) {
        printf("FAIL row class f16: with the tail off a smaller count still claims the class\n"); g_failures++;
    }
    unsetenv("DS4_CORE_MM_TAIL");
    unsetenv("DS4_CORE_MM_STAGED_SMALL"); unsetenv("DS4_CORE_MM_SPLITK");
    if (ds4_gpu_matmul_f16_class_holds(100, 4096) || ds4_gpu_matmul_f16_class_holds(32, 191) ||
        !ds4_gpu_matmul_f16_class_holds(4096, 4096)) {
        printf("FAIL row class f16: with the K split and the small staged rows on, the defaults, a smaller count still "
               "claims the class\n"); g_failures++;
    }
    printf("row class f16 %u->%u: %u counts keep the bits of their class's call row for row; through the plain call "
           "%u of %u rows at counts outside the tensor kernels part from the %u-row call\n",
           RC_IN, RC_OUT, cases, plain_small_parted, plain_small_rows, RC_ROWS);
    ds4_gpu_tensor_free(c->tx); ds4_gpu_tensor_free(c->to);
    free(c->x); free(c->xs); free(c->got); free(ref); free(small);
    free(c);
}

static double mm_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int mm_cmp_dbl(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static uint16_t f32_to_bf16_u16(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

enum {
    SN_Q8_0 = 8,
    SN_Q2_K = 10,
    SN_Q4_K = 12,
    SN_Q6_K = 14,
    SN_IQ2_XXS = 16,
    SN_BF16 = 30,
    SN_MXFP4 = 39,
    SN_F16 = 1000,
};

typedef struct {
    const char *name;
    uint32_t type, block_values, block_bytes;
} sn_fmt;

static const sn_fmt g_sn_fmts[] = {
    {"Q8_0",    SN_Q8_0,    32,  34},
    {"Q4_K",    SN_Q4_K,    256, 144},
    {"Q6_K",    SN_Q6_K,    256, 210},
    {"Q2_K",    SN_Q2_K,    256, 84},
    {"IQ2_XXS", SN_IQ2_XXS, 256, 66},
    {"MXFP4",   SN_MXFP4,   32,  17},
    {"BF16",    SN_BF16,    1,   2},
    {"F16",     SN_F16,     1,   2},
};

static void sn_fill_weights(const sn_fmt *f, uint8_t *w, uint32_t in_dim, uint32_t out_dim) {
    const uint64_t rb = (uint64_t)(in_dim / f->block_values) * f->block_bytes;
    const uint64_t bytes = rb * out_dim;
    for (uint64_t i = 0; i < bytes; i++) w[i] = (uint8_t)rnd32();
    const float sc = 1.0f / sqrtf((float)in_dim);
    for (uint64_t b = 0; b < bytes; b += f->block_bytes) {
        uint8_t *blk = w + b;
        const uint16_t d = f32_to_f16(sc * (0.02f + 0.01f * (float)(rnd32() % 8)));
        const uint16_t dm = f32_to_f16(sc * 0.01f);
        if (f->type == SN_Q8_0 || f->type == SN_IQ2_XXS) memcpy(blk, &d, 2);
        else if (f->type == SN_Q4_K) { memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2); }
        else if (f->type == SN_Q6_K) memcpy(blk + 208, &d, 2);
        else if (f->type == SN_Q2_K) { memcpy(blk + 80, &d, 2); memcpy(blk + 82, &dm, 2); }
        else if (f->type == SN_MXFP4) blk[0] = (uint8_t)(118u + (rnd32() % 5u));
        else if (f->type == SN_BF16) { const uint16_t v = f32_to_bf16_u16(rndf() * sc * 1.7f); memcpy(blk, &v, 2); }
        else if (f->type == SN_F16) { const uint16_t v = f32_to_f16(rndf() * sc * 1.7f); memcpy(blk, &v, 2); }
    }
}

static int sn_dispatch(uint32_t type, ds4_gpu_tensor *to, const void *map, uint64_t mbytes, uint64_t off,
                       uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *tx, uint32_t rows) {
    if (type == SN_Q8_0) return ds4_gpu_matmul_q8_0_tensor(to, map, mbytes, off, in_dim, out_dim, tx, rows);
    if (type == SN_F16) return ds4_gpu_matmul_f16_tensor(to, map, mbytes, off, in_dim, out_dim, tx, rows);
    if (type == SN_BF16) return ds4_gpu_core_matmul_bf16(to, map, mbytes, off, in_dim, out_dim, tx, rows);
    return ds4_gpu_matmul_quant_tensor(to, map, mbytes, off, type, in_dim, out_dim, tx, rows);
}

static void small_nax_suite(void) {
    const uint32_t P_IN = 512u, P_OUT = 256u, B_IN = 4096u, B_OUT = 4096u, MAX_T = 64u;
    const size_t NF = sizeof(g_sn_fmts) / sizeof(g_sn_fmts[0]);
    uint64_t poff[8], boff[8], total = 0;
    for (size_t fi = 0; fi < NF; fi++) {
        const uint64_t prb = (uint64_t)(P_IN / g_sn_fmts[fi].block_values) * g_sn_fmts[fi].block_bytes;
        poff[fi] = total;
        total += (prb * P_OUT + 16383ull) & ~16383ull;
        const uint64_t brb = (uint64_t)(B_IN / g_sn_fmts[fi].block_values) * g_sn_fmts[fi].block_bytes;
        boff[fi] = total;
        total += (brb * B_OUT + 16383ull) & ~16383ull;
    }
    uint8_t *smap = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (smap == MAP_FAILED) { perror("mmap"); g_failures++; return; }
    for (size_t fi = 0; fi < NF; fi++) {
        sn_fill_weights(&g_sn_fmts[fi], smap + poff[fi], P_IN, P_OUT);
        sn_fill_weights(&g_sn_fmts[fi], smap + boff[fi], B_IN, B_OUT);
    }
    if (!ds4_gpu_add_weight_map(smap, total)) { printf("FAIL small_nax: add_weight_map\n"); g_failures++; munmap(smap, total); return; }

    float *hx = malloc((uint64_t)MAX_T * B_IN * sizeof(float));
    float *hpad = calloc((uint64_t)MAX_T * P_IN, sizeof(float));
    float *got = malloc(((uint64_t)MAX_T * B_OUT + SENTINEL_FLOATS) * sizeof(float));
    float *ref = malloc(((uint64_t)MAX_T * P_OUT + SENTINEL_FLOATS) * sizeof(float));
    float *pad = malloc(((uint64_t)MAX_T * P_OUT + SENTINEL_FLOATS) * sizeof(float));
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)MAX_T * B_IN * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc(((uint64_t)MAX_T * B_OUT + SENTINEL_FLOATS) * sizeof(float));
    if (!hx || !hpad || !got || !ref || !pad || !tx || !to) {
        printf("FAIL small_nax: alloc\n"); g_failures++;
        ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(to);
        free(hx); free(hpad); free(got); free(ref); free(pad);
        ds4_gpu_cleanup();
        munmap(smap, total);
        return;
    }
    for (uint64_t i = 0; i < (uint64_t)MAX_T * B_IN; i++) hx[i] = rndf() * 1.75f;

    unsetenv("DS4_CORE_MM_STAGED_SMALL");
    unsetenv("DS4_CORE_MM_SPLITK");
    unsetenv("DS4_CORE_MM_KERNEL");
    unsetenv("DS4_CORE_MM_TAIL");
    unsetenv("DS4_CORE_NAX_MIN_ROWS");

    const uint32_t ts[] = {7, 8, 9, 12, 13, 16, 17, 20, 24, 31, 32, 33, 47, 48};
    const bool mpp = ds4_gpu_device_is_m5_apple_silicon() != 0;
    uint32_t checked = 0;
    for (size_t fi = 0; fi < NF; fi++) {
        const sn_fmt *fm = &g_sn_fmts[fi];
        for (size_t ti = 0; ti < sizeof(ts) / sizeof(ts[0]); ti++) {
            const uint32_t T = ts[ti];
            const uint64_t on = (uint64_t)T * P_OUT;
            const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);

            for (uint64_t i = 0; i < on; i++) ref[i] = pf;
            for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) ref[on + i] = SENTINEL;
            ds4_gpu_set_quality(true);
            setenv("DS4_CORE_NAX_MIN_ROWS", "64", 1);
            int ok_ref = ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)T * P_IN * sizeof(float)) &&
                         ds4_gpu_tensor_write(to, 0, ref, (on + SENTINEL_FLOATS) * sizeof(float)) &&
                         sn_dispatch(fm->type, to, smap, total, poff[fi], P_IN, P_OUT, tx, T) &&
                         ds4_gpu_tensor_read(to, 0, ref, (on + SENTINEL_FLOATS) * sizeof(float));
            ds4_gpu_set_quality(false);
            unsetenv("DS4_CORE_NAX_MIN_ROWS");

            for (uint64_t i = 0; i < on; i++) got[i] = pf;
            for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
            int ok_got = ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)T * P_IN * sizeof(float)) &&
                         ds4_gpu_tensor_write(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float)) &&
                         sn_dispatch(fm->type, to, smap, total, poff[fi], P_IN, P_OUT, tx, T) &&
                         ds4_gpu_tensor_read(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
            if (!ok_ref || !ok_got) {
                printf("FAIL small_nax %s T=%u: dispatch failed (ref=%d got=%d)\n", fm->name, T, ok_ref, ok_got);
                g_failures++;
                continue;
            }
            for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) {
                if (got[on + i] != SENTINEL) {
                    printf("FAIL small_nax %s T=%u: sentinel overrun at +%u\n", fm->name, T, i);
                    g_failures++;
                    break;
                }
            }
            if (T == 7u) {
                if (memcmp(got, ref, on * sizeof(float)) != 0) {
                    printf("FAIL small_nax %s T=7: below default min_rows=8 took NAX\n", fm->name);
                    g_failures++;
                }
                checked++;
                continue;
            }
            const bool simt_default = ((fm->type == SN_Q8_0 || fm->type == SN_BF16) && T <= 16u) ||
                                      (fm->type == SN_Q6_K && T <= 8u);
            if (simt_default) {
                if (memcmp(got, ref, on * sizeof(float)) != 0) {
                    printf("FAIL small_nax %s T=%u: default path broke 0-ULP SIMT contract\n", fm->name, T);
                    g_failures++;
                }
                for (uint64_t i = 0; i < on; i++) got[i] = pf;
                for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
                setenv("DS4_CORE_NAX_MIN_ROWS", "8", 1);
                ok_got = ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)T * P_IN * sizeof(float)) &&
                         ds4_gpu_tensor_write(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float)) &&
                         sn_dispatch(fm->type, to, smap, total, poff[fi], P_IN, P_OUT, tx, T) &&
                         ds4_gpu_tensor_read(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float));
                unsetenv("DS4_CORE_NAX_MIN_ROWS");
                if (!ok_got) {
                    printf("FAIL small_nax %s T=%u: forced min_rows=8 dispatch failed\n", fm->name, T);
                    g_failures++;
                    continue;
                }
                for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) {
                    if (got[on + i] != SENTINEL) {
                        printf("FAIL small_nax %s T=%u: forced min_rows=8 sentinel overrun at +%u\n", fm->name, T, i);
                        g_failures++;
                        break;
                    }
                }
            }
            if (fm->type == SN_BF16 && T < 32u) {
                const uint16_t *bw = (const uint16_t *)(smap + poff[fi]);
                for (uint32_t r = 0; r < T; r++) {
                    for (uint32_t o = 0; o < P_OUT; o++) {
                        double dot = 0.0, mag = 0.0;
                        for (uint32_t k = 0; k < P_IN; k++) {
                            const double term = (double)bf16_u16_to_f32(bw[(uint64_t)o * P_IN + k]) *
                                                (double)hx[(uint64_t)r * P_IN + k];
                            dot += term;
                            mag += fabs(term);
                        }
                        const float gv = got[(uint64_t)r * P_OUT + o];
                        if (!isfinite(gv) || fabs((double)gv - dot) > 1.0e-5 * mag + 1.0e-6) {
                            printf("FAIL small_nax BF16 T=%u row %u col %u: got %.9g fp64 %.9g\n",
                                   T, r, o, gv, dot);
                            g_failures++;
                            r = T;
                            break;
                        }
                    }
                }
                if (mpp) {
                    setenv("DS4_CORE_NAX_MIN_ROWS", "64", 1);
                    int ok_g = ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)T * P_IN * sizeof(float)) &&
                               sn_dispatch(fm->type, to, smap, total, poff[fi], P_IN, P_OUT, tx, T) &&
                               ds4_gpu_tensor_read(to, 0, pad, on * sizeof(float));
                    unsetenv("DS4_CORE_NAX_MIN_ROWS");
                    if (!ok_g || memcmp(pad, ref, on * sizeof(float)) != 0) {
                        printf("FAIL small_nax BF16 T=%u: DS4_CORE_NAX_MIN_ROWS=64 did not match SIMT ref\n", T);
                        g_failures++;
                    }
                }
            } else {
                for (uint32_t r = 0; r < T; r++) {
                    double mag = 0.0;
                    for (uint32_t o = 0; o < P_OUT; o++) mag = fmax(mag, fabs((double)ref[(uint64_t)r * P_OUT + o]));
                    for (uint32_t o = 0; o < P_OUT; o++) {
                        const float gv = got[(uint64_t)r * P_OUT + o], rv = ref[(uint64_t)r * P_OUT + o];
                        if (!isfinite(gv) || !isfinite(rv) || fabs((double)gv - rv) > mag / 512.0 + 1.0e-5) {
                            printf("FAIL small_nax %s T=%u row %u col %u: got %.9g ref %.9g\n",
                                   fm->name, T, r, o, gv, rv);
                            g_failures++;
                            r = T;
                            break;
                        }
                    }
                }
                if (mpp) {
                    setenv("DS4_CORE_MM_SPLITK", "0", 1);
                    if (simt_default) setenv("DS4_CORE_NAX_MIN_ROWS", "8", 1);
                    memset(hpad, 0, (uint64_t)MAX_T * P_IN * sizeof(float));
                    memcpy(hpad, hx, (uint64_t)T * P_IN * sizeof(float));
                    int ok_ns = ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)T * P_IN * sizeof(float)) &&
                                sn_dispatch(fm->type, to, smap, total, poff[fi], P_IN, P_OUT, tx, T) &&
                                ds4_gpu_tensor_read(to, 0, got, on * sizeof(float));
                    int ok_p = ds4_gpu_tensor_write(tx, 0, hpad, (uint64_t)MAX_T * P_IN * sizeof(float)) &&
                               sn_dispatch(fm->type, to, smap, total, poff[fi], P_IN, P_OUT, tx, MAX_T) &&
                               ds4_gpu_tensor_read(to, 0, pad, on * sizeof(float));
                    if (simt_default) unsetenv("DS4_CORE_NAX_MIN_ROWS");
                    unsetenv("DS4_CORE_MM_SPLITK");
                    if (!ok_ns || !ok_p || memcmp(got, pad, on * sizeof(float)) != 0) {
                        printf("FAIL small_nax %s T=%u: 0-ULP mismatch against 64-row NAX\n", fm->name, T);
                        g_failures++;
                    }
                    setenv("DS4_CORE_NAX_MIN_ROWS", "64", 1);
                    int ok_g = ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)T * P_IN * sizeof(float)) &&
                               sn_dispatch(fm->type, to, smap, total, poff[fi], P_IN, P_OUT, tx, T) &&
                               ds4_gpu_tensor_read(to, 0, pad, on * sizeof(float));
                    unsetenv("DS4_CORE_NAX_MIN_ROWS");
                    if (!ok_g || memcmp(pad, ref, on * sizeof(float)) != 0) {
                        printf("FAIL small_nax %s T=%u: DS4_CORE_NAX_MIN_ROWS=64 did not match SIMT ref\n",
                               fm->name, T);
                        g_failures++;
                    }
                }
            }
            checked++;
        }
    }
    attn_out_case(8);
    attn_out_case(16);
    attn_out_case(24);
    attn_out_q4k_case(8);
    attn_out_q4k_case(16);
    attn_out_q4k_case(24);
    printf("small_nax_suite: %u format x row checks across Q8_0 Q4_K Q6_K Q2_K IQ2_XXS MXFP4 BF16 F16 + grouped attn_out: %s\n",
           checked, g_failures ? "FAIL" : "ok");

    const uint32_t bts[] = {8, 16, 24, 32, 48};
    ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)48u * B_IN * sizeof(float));
    for (size_t fi = 0; fi < NF; fi++) {
        const sn_fmt *fm = &g_sn_fmts[fi];
        printf("dense_nax_bench %-7s (%u->%u):", fm->name, B_IN, B_OUT);
        for (size_t bi = 0; bi < sizeof(bts) / sizeof(bts[0]); bi++) {
            const uint32_t T = bts[bi];
            double t_before[5], t_after[5];
            for (int arm = 0; arm < 2; arm++) {
                if (arm == 0) setenv("DS4_CORE_NAX_MIN_ROWS", "64", 1);
                else unsetenv("DS4_CORE_NAX_MIN_ROWS");
                for (int w = 0; w < 2; w++) sn_dispatch(fm->type, to, smap, total, boff[fi], B_IN, B_OUT, tx, T);
                ds4_gpu_synchronize();
                for (int b = 0; b < 5; b++) {
                    ds4_gpu_begin_commands();
                    const double t0 = mm_now_s();
                    for (int it = 0; it < 10; it++)
                        sn_dispatch(fm->type, to, smap, total, boff[fi], B_IN, B_OUT, tx, T);
                    ds4_gpu_end_commands();
                    ds4_gpu_synchronize();
                    const double us = (mm_now_s() - t0) * 1e6 / 10.0;
                    if (arm == 0) t_before[b] = us;
                    else t_after[b] = us;
                }
            }
            unsetenv("DS4_CORE_NAX_MIN_ROWS");
            qsort(t_before, 5, sizeof(double), mm_cmp_dbl);
            qsort(t_after, 5, sizeof(double), mm_cmp_dbl);
            printf(" T=%u %.1f->%.1fus(%.2fx)", T, t_before[2], t_after[2], t_before[2] / t_after[2]);
        }
        printf("\n");
        fflush(stdout);
        if (fm->type == SN_Q8_0 || fm->type == SN_Q6_K) {
            printf("dense_nax_min8  %-7s (%u->%u):", fm->name, B_IN, B_OUT);
            for (size_t bi = 0; bi < sizeof(bts) / sizeof(bts[0]); bi++) {
                const uint32_t T = bts[bi];
                double t_before[5], t_after[5];
                for (int arm = 0; arm < 2; arm++) {
                    setenv("DS4_CORE_NAX_MIN_ROWS", arm == 0 ? "64" : "8", 1);
                    for (int w = 0; w < 2; w++) sn_dispatch(fm->type, to, smap, total, boff[fi], B_IN, B_OUT, tx, T);
                    ds4_gpu_synchronize();
                    for (int b = 0; b < 5; b++) {
                        ds4_gpu_begin_commands();
                        const double t0 = mm_now_s();
                        for (int it = 0; it < 10; it++)
                            sn_dispatch(fm->type, to, smap, total, boff[fi], B_IN, B_OUT, tx, T);
                        ds4_gpu_end_commands();
                        ds4_gpu_synchronize();
                        const double us = (mm_now_s() - t0) * 1e6 / 10.0;
                        if (arm == 0) t_before[b] = us;
                        else t_after[b] = us;
                    }
                }
                unsetenv("DS4_CORE_NAX_MIN_ROWS");
                qsort(t_before, 5, sizeof(double), mm_cmp_dbl);
                qsort(t_after, 5, sizeof(double), mm_cmp_dbl);
                printf(" T=%u %.1f->%.1fus(%.2fx)", T, t_before[2], t_after[2], t_before[2] / t_after[2]);
            }
            printf("\n");
            fflush(stdout);
        }
    }

    ds4_gpu_tensor_free(tx);
    ds4_gpu_tensor_free(to);
    free(hx);
    free(hpad);
    free(got);
    free(ref);
    free(pad);
    ds4_gpu_cleanup();
    munmap(smap, total);
}

static int file_contains(const char *path, const char *needle) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char buf[4096];
    int found = 0;
    while (fgets(buf, sizeof(buf), f)) {
        if (strstr(buf, needle)) { found = 1; break; }
    }
    fclose(f);
    return found;
}

static int rewrite_section_pick(const char *path, const char *section, const char *pick) {
    FILE *in = fopen(path, "r");
    if (!in) return 0;
    char tmp[1088];
    snprintf(tmp, sizeof(tmp), "%s.rw", path);
    FILE *out = fopen(tmp, "w");
    if (!out) { fclose(in); return 0; }
    char line[512];
    int in_section = 0, replaced = 0;
    while (fgets(line, sizeof(line), in)) {
        if (line[0] == '[') in_section = strncmp(line, section, strlen(section)) == 0;
        if (in_section && strncmp(line, "pick = ", 7) == 0) {
            fprintf(out, "pick = %s\n", pick);
            replaced = 1;
        } else {
            fputs(line, out);
        }
    }
    fclose(in);
    if (fclose(out) != 0 || !replaced) { unlink(tmp); return 0; }
    return rename(tmp, path) == 0;
}

static void core_tune_cross_family_case(void) {
    if (!ds4_gpu_device_is_m5_apple_silicon()) return;
    const char *prev_home = getenv("HOME");
    char saved_home[1024];
    saved_home[0] = '\0';
    if (prev_home) snprintf(saved_home, sizeof(saved_home), "%s", prev_home);
    char tmpl[] = "/tmp/ds4-tune-test-XXXXXX";
    char *dir = mkdtemp(tmpl);
    if (!dir) { printf("FAIL core tune cross-family: mkdtemp failed\n"); g_failures++; return; }
    setenv("HOME", dir, 1);
    const ds4_gpu_core_tune_shape fam_a[] = { { T_Q4_K, 2048, 1024 } };
    const ds4_gpu_core_tune_shape fam_b[] = { { T_Q8_0, 2048, 1024 } };
    ds4_gpu_core_tune_measure(fam_a, 1);
    char ini[1024], lock[1088], jdir[1024];
    snprintf(ini, sizeof(ini), "%s/.jucee/kernel-tune.ini", dir);
    snprintf(lock, sizeof(lock), "%s.lock", ini);
    snprintf(jdir, sizeof(jdir), "%s/.jucee", dir);
    if (!file_contains(ini, "[gpu]") || !file_contains(ini, "[mm q4_K 2048x1024 rows 512]")) {
        printf("FAIL core tune cross-family: family A shape missing after first load\n");
        g_failures++;
    }
    ds4_gpu_core_tune_measure(fam_b, 1);
    if (!file_contains(ini, "[mm q4_K 2048x1024 rows 512]") ||
        !file_contains(ini, "rhs_us = ") ||
        !file_contains(ini, "[mm q8_0 2048x1024 rows 512]") ||
        !file_contains(ini, "[mm q8_0 2048x1024 rows 8192]")) {
        printf("FAIL core tune cross-family: family B shapes were skipped or family A shapes were lost\n");
        g_failures++;
    }
    if (!rewrite_section_pick(ini, "[mm q8_0 2048x1024 rows 512]", "tile")) {
        printf("FAIL core tune sub-512: failed to rewrite rows 512 pick to tile\n");
        g_failures++;
    } else {
        ds4_gpu_core_tune_measure(fam_b, 1);
        setenv("DS4_CORE_MM_STAGED_SMALL", "1", 1);
        setenv("DS4_CORE_MM_TAIL", "0", 1);
        const uint32_t rows = 17u;
        const uint64_t on = (uint64_t)rows * g_shapes[0].out;
        float *ref = run(0, 0, rows, NULL, true);
        float *got = run(0, 0, rows, NULL, false);
        float *staged = run(0, 0, rows, "staged", false);
        if (memcmp(got, staged, on * sizeof(float)) != 0 ||
            memcmp(got, ref, on * sizeof(float)) == 0) {
            printf("FAIL core tune sub-512: rows=%u inherited rows 512 tile pick instead of default staged\n",
                   rows);
            g_failures++;
        }
        free(ref); free(got); free(staged);
        unsetenv("DS4_CORE_MM_KERNEL");
        setenv("DS4_CORE_MM_STAGED_SMALL", "0", 1);
        unsetenv("DS4_CORE_MM_TAIL");
        rewrite_section_pick(ini, "[mm q8_0 2048x1024 rows 512]", "staged");
        ds4_gpu_core_tune_measure(fam_b, 1);
    }
    if (saved_home[0]) setenv("HOME", saved_home, 1);
    else unsetenv("HOME");
    unlink(ini);
    unlink(lock);
    rmdir(jdir);
    rmdir(dir);
}

int main(void) {
    build();
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) { printf("FAIL: GPU init\n"); return 1; }
    g_tx = ds4_gpu_tensor_alloc((uint64_t)MAX_ROWS * MAX_IN * sizeof(float));
    g_to = ds4_gpu_tensor_alloc(((uint64_t)MAX_ROWS * 2048 + SENTINEL_FLOATS) * sizeof(float));
    if (!g_tx || !g_to) { printf("FAIL: tensor alloc\n"); return 1; }
    uint32_t cases = 0, tile_cases = 0, aligned = 0, aligned_differ = 0;
    setenv("DS4_CORE_MM_STAGED_SMALL", "0", 1);
    setenv("DS4_CORE_MM_SPLITK", "0", 1);
    for (uint32_t f = 0; f < N_FORMATS; f++) {
        for (uint32_t s = 0; s < N_SHAPES; s++) {
            if (g_shapes[s].in % g_formats[f].block_values) continue;
            for (uint32_t ri = 0; ri < N_ROWS; ri++) {
                const uint32_t rows = g_rows[ri];
                const uint64_t on = (uint64_t)rows * g_shapes[s].out;
                float *ref = run(f, s, rows, NULL, true);
                float *dflt = run(f, s, rows, NULL, false);
                float *rhs = run(f, s, rows, "rhs", false);
                float *tile = run(f, s, rows, "tile", false);
                check_close(f, s, rows, dflt, ref, "auto");
                check_close(f, s, rows, rhs, ref, "rhs");
                const bool tile_fits = rows % 64u == 0 && g_shapes[s].in % 64u == 0;
                if (memcmp(rhs, tile, on * sizeof(float)) != 0) {
                    printf("FAIL %s %u->%u rows %u: the tile and direct-RHS kernels part in their bits%s\n",
                           g_formats[f].name, g_shapes[s].in, g_shapes[s].out, rows,
                           tile_fits ? "" : " (tile does not take this count, so both should be direct-RHS)");
                    g_failures++;
                }
                if (memcmp(dflt, rhs, on * sizeof(float)) != 0) {
                    printf("FAIL %s %u->%u rows %u: the picked kernel parts from the direct-RHS kernel\n",
                           g_formats[f].name, g_shapes[s].in, g_shapes[s].out, rows);
                    g_failures++;
                }
                if (tile_fits) tile_cases++;
                if (rows % 32u == 0 || rows >= 192u) { aligned++; if (memcmp(dflt, ref, on * sizeof(float)) != 0) aligned_differ++; }
                free(ref); free(dflt); free(rhs); free(tile); cases++;
            }
        }
    }
    if (aligned && aligned_differ == 0) { printf("FAIL: the tensor path never ran (no aligned case differs from the simdgroup kernel)\n"); g_failures++; }
    kslice_case(64, 512, 1024);
    kslice_case(96, 0, 2048);
    kslice_case(4128, 1024, 640);
    attn_out_case(64);
    attn_out_case(192);
    attn_out_case(300);
    attn_out_pad_case(300, 320);
    attn_out_pad_case(4929, 4992);
    attn_out_q4k_case(64);
    attn_out_q4k_case(320);
    same_input_case(128);
    same_input_case(1088);
    f32_case(64);
    f32_case(200);
    f32_case(1088);
    producer_half_case(128);
    producer_half_case(1088);
    producer_half_case(450);
    {
        const uint32_t small_rows[] = { 17, 34, 85, 150, 191 };
        const uint32_t split_rows[] = { 64, 96, 200 };
        const uint32_t small_shapes[] = { 0, 1, 3 }, split_shapes[] = { 0, 2, 4 };
        for (uint32_t f = 0; f < N_FORMATS; f++) {
            for (uint32_t si = 0; si < 3; si++) {
                if (g_shapes[small_shapes[si]].in % g_formats[f].block_values == 0)
                    for (uint32_t i = 0; i < sizeof(small_rows) / sizeof(small_rows[0]); i++)
                        staged_small_case(f, small_shapes[si], small_rows[i]);
                if (g_shapes[split_shapes[si]].in % g_formats[f].block_values == 0)
                    for (uint32_t i = 0; i < sizeof(split_rows) / sizeof(split_rows[0]); i++)
                        staged_split_case(f, split_shapes[si], split_rows[i]);
            }
        }
    }
    {
        const uint32_t tail_rows[] = { 200, 223, 1000, 4100 };
        for (uint32_t f = 0; f < N_FORMATS; f++)
            for (uint32_t i = 0; i < sizeof(tail_rows) / sizeof(tail_rows[0]); i++)
                if (g_shapes[0].in % g_formats[f].block_values == 0) tail_case(f, 0, tail_rows[i]);
        setenv("DS4_CORE_MM_TAIL", "1", 1);
        same_input_case(200);
        same_input_case(1000);
        unsetenv("DS4_CORE_MM_TAIL");
    }
    {
        const uint32_t exact_rows[] = { 1, 9, 17, 29, 32, 39, 64, 65 };
        for (uint32_t i = 0; i < sizeof(exact_rows) / sizeof(exact_rows[0]); i++) {
            exact_q8_nax_case(1, exact_rows[i]);
            exact_q8_nax_case(3, exact_rows[i]);
        }
        setenv("DS4_CORE_MM_SPLITK", "1", 1);
        exact_q8_nax_case(1, 29);
        exact_q8_nax_case(1, 39);
        exact_q8_nax_case(2, 39);
        unsetenv("DS4_CORE_MM_SPLITK");
    }
    row_count_case();
    core_tune_cross_family_case();
    ds4_gpu_tensor_free(g_tx); g_tx = NULL;
    ds4_gpu_tensor_free(g_to); g_to = NULL;
    small_nax_suite();
    printf("%s: %u cases (%u through the tile kernel), %u of %u tensor-path cases round differently from the simdgroup kernel, 3 k-slices, 4 grouped outputs, 2 same-input sequences, 3 producer copies, 3 F32 cases, %u tail cases, %u staged-tile cases\n",
           g_failures ? "FAILED" : "ok", cases, tile_cases, aligned_differ, aligned, g_tail_cases, g_staged_cases);
    return g_failures ? 1 : 0;
}
