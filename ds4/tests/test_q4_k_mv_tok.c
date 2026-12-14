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

#define SENTINEL 12345.0f
#define TYPE_Q4_K 12u
#define QK_K 256u
#define BLOCK_Q4_K_BYTES 144u

static int g_failures;
static uint64_t g_rng = 0x2545f4914f6cdd1dull;

static float rnd(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((g_rng >> 40) & 0xffffffu) / 16777216.0f * 2.0f - 1.0f;
}

static uint32_t rnd_u32(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_rng >> 32);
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
    {4096, 1536, "dfly q_a"},
    {1536, 16384, "dfly q_b"},
    {4096, 512, "dfly kv_a"},
    {16384, 4096, "dfly attn_out"},
    {4096, 2048, "dfly sh_gate"},
    {2048, 4096, "dfly sh_down"},
    {8192, 4096, "dfly hc_gate"},
    {8192, 64, "dfly block_gate"},
    {256, 5, "one block, odd rows"},
    {768, 7, "three blocks, odd rows"},
};
#define N_SHAPES (sizeof(g_shapes) / sizeof(g_shapes[0]))

static uint8_t *g_map;
static uint64_t g_map_bytes;
static uint64_t g_off[N_SHAPES];
static uint64_t g_off2[N_SHAPES];

static void fill_q4_k_blocks(uint8_t *p, uint64_t blocks) {
    for (uint64_t b = 0; b < blocks; b++, p += BLOCK_Q4_K_BYTES) {
        const uint16_t d = f32_to_f16(0.002f * (1.0f + 0.5f * rnd()));
        const uint16_t dmin = f32_to_f16(0.001f * (1.0f + 0.5f * rnd()));
        memcpy(p, &d, 2);
        memcpy(p + 2, &dmin, 2);
        for (int i = 0; i < 12; i++) p[4 + i] = (uint8_t)(rnd_u32() & 0xffu);
        for (int i = 0; i < 128; i++) p[16 + i] = (uint8_t)(rnd_u32() & 0xffu);
    }
}

static void build_map(void) {
    uint64_t off = 4096;
    for (uint32_t s = 0; s < N_SHAPES; s++) {
        const uint64_t sz = (uint64_t)g_shapes[s].out * (g_shapes[s].in / QK_K) * BLOCK_Q4_K_BYTES;
        off = (off + 4095) / 4096 * 4096;
        g_off[s] = off;
        off += sz;
        off = (off + 4095) / 4096 * 4096;
        g_off2[s] = off;
        off += sz;
    }
    g_map_bytes = (off + 4096 + 16383) / 16384 * 16384;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); exit(1); }
    for (uint32_t s = 0; s < N_SHAPES; s++) {
        const uint64_t blocks = (uint64_t)g_shapes[s].out * (g_shapes[s].in / QK_K);
        fill_q4_k_blocks(g_map + g_off[s], blocks);
        fill_q4_k_blocks(g_map + g_off2[s], blocks);
    }
}

static double weight_q4_k(const uint8_t *base, uint32_t in_dim, uint32_t row, uint32_t k) {
    const uint32_t ib = k / QK_K;
    const uint32_t rem = k % QK_K;
    const uint8_t *b = base + ((uint64_t)row * (in_dim / QK_K) + ib) * BLOCK_Q4_K_BYTES;
    uint16_t d_u, dmin_u;
    memcpy(&d_u, b, 2);
    memcpy(&dmin_u, b + 2, 2);
    const double d = (double)f16_to_f32(d_u);
    const double dmin = (double)f16_to_f32(dmin_u);
    const uint8_t *sc_b = b + 4;
    const uint8_t *qs = b + 16;
    const uint32_t grp = rem / 64u;
    const uint32_t off = rem % 64u;
    const uint32_t j = grp * 2u + (off >= 32u ? 1u : 0u);
    uint8_t sc, m;
    if (j < 4u) {
        sc = sc_b[j] & 63u;
        m = sc_b[j + 4u] & 63u;
    } else {
        sc = (uint8_t)((sc_b[j + 4u] & 0x0Fu) | ((sc_b[j - 4u] >> 6) << 4));
        m = (uint8_t)((sc_b[j + 4u] >> 4) | ((sc_b[j] >> 6) << 4));
    }
    const uint8_t byte = qs[grp * 32u + (off & 31u)];
    const uint8_t q = off >= 32u ? (byte >> 4) : (byte & 0x0Fu);
    return d * (double)sc * (double)q - dmin * (double)m;
}

static int call_matmul(uint32_t s, const float *x, uint32_t rows, bool exact_api, float *out) {
    const shape *sh = &g_shapes[s];
    const uint64_t out_floats = (uint64_t)rows * sh->out;
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * sh->in * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((out_floats + 64) * sizeof(float));
    for (uint64_t i = 0; i < out_floats + 64; i++) out[i] = SENTINEL;
    int ok = tx && to &&
        ds4_gpu_tensor_write(tx, 0, x, (uint64_t)rows * sh->in * sizeof(float)) &&
        ds4_gpu_tensor_write(to, 0, out, (out_floats + 64) * sizeof(float));
    if (ok) {
        ok = exact_api
            ? ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(to, g_map, g_map_bytes, g_off[s],
                                                           sh->in, sh->out, tx, rows)
            : ds4_gpu_matmul_quant_tensor(to, g_map, g_map_bytes, g_off[s], TYPE_Q4_K,
                                          sh->in, sh->out, tx, rows);
    }
    if (ok) ok = ds4_gpu_tensor_read(to, 0, out, (out_floats + 64) * sizeof(float));
    ds4_gpu_tensor_free(tx);
    ds4_gpu_tensor_free(to);
    return ok;
}

static void check_shape(uint32_t s, uint32_t rows, bool tok_on, bool exact_api) {
    const shape *sh = &g_shapes[s];
    const char *mode = exact_api ? (tok_on ? "exact-tok" : "exact-off")
                                 : (tok_on ? "quant-tok" : "quant-off");
    if (tok_on) setenv("DS4_METAL_Q4_MV_TOK", "1", 1);
    else setenv("DS4_METAL_Q4_MV_TOK", "0", 1);

    float *x = malloc((size_t)rows * sh->in * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)rows * sh->in; i++) x[i] = rnd();
    float *got = malloc(((size_t)rows * sh->out + 64) * sizeof(float));
    float *one = malloc(((size_t)sh->out + 64) * sizeof(float));

    if (!call_matmul(s, x, rows, exact_api, got)) {
        fprintf(stderr, "FAIL %s rows=%u (%s): call failed\n", sh->name, rows, mode);
        g_failures++;
        goto done;
    }
    for (uint32_t i = 0; i < 64; i++) {
        if (got[(uint64_t)rows * sh->out + i] != SENTINEL) {
            fprintf(stderr, "FAIL %s rows=%u (%s): wrote past output guard\n", sh->name, rows, mode);
            g_failures++;
            break;
        }
    }
    const bool full = sh->out <= 4096u && sh->in <= 4096u;
    for (uint32_t t = 0; t < rows; t++) {
        if (rows > 1) {
            if (!call_matmul(s, x + (uint64_t)t * sh->in, 1, false, one) ||
                memcmp(one, got + (uint64_t)t * sh->out, (size_t)sh->out * sizeof(float)) != 0) {
                uint32_t first_o = 0;
                while (first_o < sh->out &&
                       memcmp(&one[first_o], &got[(uint64_t)t * sh->out + first_o], sizeof(float)) == 0)
                    first_o++;
                uint32_t u1 = 0, u2 = 0;
                memcpy(&u1, &one[first_o], 4);
                memcpy(&u2, &got[(uint64_t)t * sh->out + first_o], 4);
                fprintf(stderr, "FAIL %s rows=%u (%s): token %u o=%u one=%.9g (%08x) got=%.9g (%08x)\n",
                        sh->name, rows, mode, t, first_o, one[first_o], u1, got[(uint64_t)t * sh->out + first_o], u2);
                g_failures++;
                goto done;
            }
        }
        for (uint32_t o = 0; o < sh->out; o += full ? 17u : 521u) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < sh->in; k++) {
                const double p = weight_q4_k(g_map + g_off[s], sh->in, o, k) *
                                 (double)x[(uint64_t)t * sh->in + k];
                ref += p;
                mag += fabs(p);
            }
            const float g = got[(uint64_t)t * sh->out + o];
            if (!isfinite(g) || fabs((double)g - ref) > 1e-4 * mag + 1e-5) {
                fprintf(stderr, "FAIL %s rows=%u (%s): token %u row %u got %.9g fp64 %.9g\n",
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

static void check_kslice(uint32_t s, uint32_t rows) {
    const shape *sh = &g_shapes[s];
    if (sh->in < 768u) return;
    const uint64_t k_off = 256u;
    const uint64_t k_cnt = sh->in - 512u;
    const uint64_t out_floats = (uint64_t)rows * sh->out;
    float *x = malloc((size_t)rows * k_cnt * sizeof(float));
    float *got = malloc((out_floats + 64) * sizeof(float));
    float *one = malloc(((size_t)sh->out + 64) * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)rows * k_cnt; i++) x[i] = rnd();
    for (uint64_t i = 0; i < out_floats + 64; i++) got[i] = SENTINEL;

    setenv("DS4_METAL_Q4_MV_TOK", "1", 1);
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * k_cnt * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((out_floats + 64) * sizeof(float));
    ds4_gpu_tensor *t1 = ds4_gpu_tensor_alloc(((uint64_t)sh->out + 64) * sizeof(float));
    int ok = tx && to && t1 &&
        ds4_gpu_tensor_write(tx, 0, x, (uint64_t)rows * k_cnt * sizeof(float)) &&
        ds4_gpu_tensor_write(to, 0, got, (out_floats + 64) * sizeof(float)) &&
        ds4_gpu_matmul_quant_kslice_rows_tensor(to, g_map, g_map_bytes, g_off[s], TYPE_Q4_K,
                                                sh->in, k_off, k_cnt, sh->out, tx, rows) &&
        ds4_gpu_tensor_read(to, 0, got, (out_floats + 64) * sizeof(float));
    if (!ok) {
        fprintf(stderr, "FAIL %s rows=%u (kslice): call failed\n", sh->name, rows);
        g_failures++;
        goto done;
    }
    for (uint32_t i = 0; i < 64; i++) {
        if (got[out_floats + i] != SENTINEL) {
            fprintf(stderr, "FAIL %s rows=%u (kslice): wrote past output guard\n", sh->name, rows);
            g_failures++;
            break;
        }
    }
    for (uint32_t t = 0; t < rows; t++) {
        ds4_gpu_tensor *xt = ds4_gpu_tensor_view(tx, (uint64_t)t * k_cnt * sizeof(float),
                                                 k_cnt * sizeof(float));
        for (uint64_t i = 0; i < sh->out + 64; i++) one[i] = SENTINEL;
        ok = xt && ds4_gpu_tensor_write(t1, 0, one, ((uint64_t)sh->out + 64) * sizeof(float)) &&
            ds4_gpu_matmul_quant_kslice_rows_tensor(t1, g_map, g_map_bytes, g_off[s], TYPE_Q4_K,
                                                    sh->in, k_off, k_cnt, sh->out, xt, 1) &&
            ds4_gpu_tensor_read(t1, 0, one, ((uint64_t)sh->out + 64) * sizeof(float));
        ds4_gpu_tensor_free(xt);
        if (!ok || memcmp(one, got + (uint64_t)t * sh->out, (size_t)sh->out * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL %s rows=%u (kslice): row %u not bit-equal to 1-row kslice\n",
                    sh->name, rows, t);
            g_failures++;
            goto done;
        }
        for (uint32_t o = 0; o < sh->out; o += 17u) {
            double ref = 0.0, mag = 0.0;
            for (uint64_t k = 0; k < k_cnt; k++) {
                const double p = weight_q4_k(g_map + g_off[s], sh->in, o, (uint32_t)(k_off + k)) *
                                 (double)x[(uint64_t)t * k_cnt + k];
                ref += p;
                mag += fabs(p);
            }
            const float g = got[(uint64_t)t * sh->out + o];
            if (!isfinite(g) || fabs((double)g - ref) > 1e-4 * mag + 1e-5) {
                fprintf(stderr, "FAIL %s rows=%u (kslice): token %u row %u got %.9g fp64 %.9g\n",
                        sh->name, rows, t, o, g, ref);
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

static void check_rows_exact_dispatch(uint32_t s, uint32_t rows) {
    const shape *sh = &g_shapes[s];
    if (!ds4_gpu_matmul_rows_exact_takes(TYPE_Q4_K, sh->in)) {
        fprintf(stderr, "FAIL %s (rows_exact_takes): expected true\n", sh->name);
        g_failures++;
        return;
    }
    if (ds4_gpu_matmul_rows_exact_takes(TYPE_Q4_K, sh->in - 1u)) {
        fprintf(stderr, "FAIL %s (rows_exact_takes): expected false for unaligned in_dim\n", sh->name);
        g_failures++;
        return;
    }
    const uint64_t out_floats = (uint64_t)rows * sh->out;
    float *x = malloc((size_t)rows * sh->in * sizeof(float));
    float *got = malloc((out_floats + 64u) * sizeof(float));
    float *ref = malloc((out_floats + 64u) * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)rows * sh->in; i++) x[i] = rnd();
    for (uint64_t i = 0; i < out_floats + 64u; i++) got[i] = ref[i] = SENTINEL;
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * sh->in * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((out_floats + 64u) * sizeof(float));
    setenv("DS4_METAL_Q4_MV_TOK", "1", 1);
    int ok = tx && to &&
        ds4_gpu_tensor_write(tx, 0, x, (uint64_t)rows * sh->in * sizeof(float)) &&
        ds4_gpu_tensor_write(to, 0, got, (out_floats + 64u) * sizeof(float)) &&
        ds4_gpu_matmul_rows_exact_tensor(to, g_map, g_map_bytes, g_off[s], TYPE_Q4_K,
                                         sh->in, sh->out, tx, rows, false) &&
        ds4_gpu_tensor_read(to, 0, got, (out_floats + 64u) * sizeof(float)) &&
        call_matmul(s, x, rows, true, ref);
    if (!ok || memcmp(got, ref, (size_t)out_floats * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL %s rows=%u (rows_exact_tensor): mismatch\n", sh->name, rows);
        g_failures++;
    }
    for (uint32_t i = 0; i < 64u; i++) {
        if (got[out_floats + i] != SENTINEL) {
            fprintf(stderr, "FAIL %s rows=%u (rows_exact_tensor): wrote past guard\n", sh->name, rows);
            g_failures++;
            break;
        }
    }
    ds4_gpu_tensor_free(tx);
    ds4_gpu_tensor_free(to);
    free(x); free(got); free(ref);
}

static void check_join_q4_k(uint32_t in_dim, const uint32_t *outs, const uint64_t *offs, int count, uint32_t rows,
                            bool per_item_x, bool tok_on, const char *label) {
    float *x_buf[4] = {0};
    ds4_gpu_tensor *tx[4] = {0};
    ds4_gpu_tensor *to[4] = {0};
    float *got[4] = {0}, *ref[4] = {0};
    ds4_gpu_matvec_join_item items[4];
    int ok = 1;
    const int n_x = per_item_x ? count : 1;
    for (int k = 0; k < n_x; k++) {
        x_buf[k] = malloc((size_t)rows * in_dim * sizeof(float));
        for (uint64_t i = 0; i < (uint64_t)rows * in_dim; i++) x_buf[k][i] = rnd();
        tx[k] = ds4_gpu_tensor_alloc((uint64_t)rows * in_dim * sizeof(float));
        ok = ok && tx[k] && ds4_gpu_tensor_write(tx[k], 0, x_buf[k], (uint64_t)rows * in_dim * sizeof(float));
    }
    for (int k = 0; k < count; k++) {
        const uint64_t nf = (uint64_t)rows * outs[k] + 64u;
        to[k] = ds4_gpu_tensor_alloc(nf * sizeof(float));
        got[k] = malloc((size_t)nf * sizeof(float));
        ref[k] = malloc((size_t)nf * sizeof(float));
        for (uint64_t i = 0; i < nf; i++) got[k][i] = ref[k][i] = SENTINEL;
        ok = ok && to[k] && ds4_gpu_tensor_write(to[k], 0, ref[k], nf * sizeof(float));
        items[k] = (ds4_gpu_matvec_join_item){ to[k], offs[k], TYPE_Q4_K, outs[k], per_item_x ? tx[k] : NULL };
    }
    setenv("DS4_METAL_Q4_MV_TOK", tok_on ? "1" : "0", 1);
    setenv("DS4_METAL_Q4_MV_JOIN", "0", 1);
    const bool takes_off = rows == 1u ? ds4_gpu_matmul_join_decode_takes(items, count, in_dim)
                                      : ds4_gpu_matmul_join_rows_takes(items, count, in_dim, rows);
    if (takes_off) {
        fprintf(stderr, "FAIL %s rows=%u (join off): expected takes=false when disabled\n", label, rows);
        g_failures++;
        goto done;
    }
    setenv("DS4_METAL_Q4_MV_TOK", "1", 1);
    for (int k = 0; ok && k < count; k++) {
        const uint64_t nf = (uint64_t)rows * outs[k] + 64u;
        ds4_gpu_tensor *xk = per_item_x ? tx[k] : tx[0];
        ok = ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(to[k], g_map, g_map_bytes, offs[k], in_dim, outs[k], xk, rows) &&
             ds4_gpu_tensor_read(to[k], 0, ref[k], nf * sizeof(float)) &&
             ds4_gpu_tensor_write(to[k], 0, got[k], nf * sizeof(float));
    }
    setenv("DS4_METAL_Q4_MV_TOK", tok_on ? "1" : "0", 1);
    setenv("DS4_METAL_Q4_MV_JOIN", "1", 1);
    const bool takes_on = rows == 1u ? ds4_gpu_matmul_join_decode_takes(items, count, in_dim)
                                     : ds4_gpu_matmul_join_rows_takes(items, count, in_dim, rows);
    ok = ok && takes_on &&
         (rows == 1u ? ds4_gpu_matmul_join_decode_tensor(items, count, g_map, g_map_bytes, in_dim, tx[0])
                     : ds4_gpu_matmul_join_rows_tensor(items, count, g_map, g_map_bytes, in_dim, tx[0], rows));
    for (int k = 0; ok && k < count; k++) {
        const uint64_t nf = (uint64_t)rows * outs[k] + 64u;
        ok = ds4_gpu_tensor_read(to[k], 0, got[k], nf * sizeof(float));
    }
    if (!ok) {
        fprintf(stderr, "FAIL %s rows=%u (join): call failed\n", label, rows);
        g_failures++;
        goto done;
    }
    for (int k = 0; k < count; k++) {
        const uint64_t n_out = (uint64_t)rows * outs[k];
        for (uint32_t i = 0; i < 64u; i++) {
            if (got[k][n_out + i] != SENTINEL) {
                fprintf(stderr, "FAIL %s rows=%u item %d (join): wrote past guard\n", label, rows, k);
                g_failures++;
                goto done;
            }
        }
        if (memcmp(got[k], ref[k], (size_t)n_out * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL %s rows=%u item %d (join): not bit-equal to separate tok calls\n", label, rows, k);
            g_failures++;
            goto done;
        }
    }
done:
    for (int k = 0; k < n_x; k++) { ds4_gpu_tensor_free(tx[k]); free(x_buf[k]); }
    for (int k = 0; k < count; k++) { ds4_gpu_tensor_free(to[k]); free(got[k]); free(ref[k]); }
}

static void check_fill_causal_keys(uint32_t at, uint32_t n, uint32_t n_keys, bool with_ac) {
    const uint32_t kw = at + n;
    const uint64_t total = (uint64_t)n * kw;
    const uint64_t buf_n = total + 64u;
    const uint64_t ac_n = (uint64_t)at + 64u;
    const uint32_t poison = 0xdeadbeefu;
    uint32_t *ref = malloc((size_t)total * sizeof(uint32_t));
    uint32_t *got = malloc((size_t)buf_n * sizeof(uint32_t));
    uint32_t *ac_got = malloc((size_t)ac_n * sizeof(uint32_t));
    for (uint32_t q = 0; q < n; q++) {
        for (uint32_t c = 0; c < kw; c++) {
            ref[(uint64_t)q * kw + c] = c < at ? c : (c <= at + q ? c : 0xffffffffu);
        }
    }
    for (uint64_t i = 0; i < buf_n; i++) got[i] = poison;
    for (uint64_t i = 0; i < ac_n; i++) ac_got[i] = poison;

    ds4_gpu_tensor *kt[3] = {0};
    ds4_gpu_tensor *ac = with_ac ? ds4_gpu_tensor_alloc(ac_n * sizeof(uint32_t)) : NULL;
    int ok = !with_ac || (ac && ds4_gpu_tensor_write(ac, 0, ac_got, ac_n * sizeof(uint32_t)));
    for (uint32_t i = 0; i < n_keys; i++) {
        kt[i] = ds4_gpu_tensor_alloc(buf_n * sizeof(uint32_t));
        ok = ok && kt[i] && ds4_gpu_tensor_write(kt[i], 0, got, buf_n * sizeof(uint32_t));
    }
    ok = ok && ds4_gpu_core_fill_causal_keys_tensor(kt, n_keys, ac, at, n);
    if (!ok) {
        fprintf(stderr, "FAIL causal_keys at=%u n=%u nk=%u ac=%d: call failed\n", at, n, n_keys, with_ac);
        g_failures++;
        goto done;
    }
    for (uint32_t i = 0; i < n_keys; i++) {
        if (!ds4_gpu_tensor_read(kt[i], 0, got, buf_n * sizeof(uint32_t)) ||
            memcmp(got, ref, (size_t)total * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "FAIL causal_keys at=%u n=%u nk=%u k=%u: mismatch\n", at, n, n_keys, i);
            g_failures++;
            goto done;
        }
        for (uint32_t g = 0; g < 64u; g++) {
            if (got[total + g] != poison) {
                fprintf(stderr, "FAIL causal_keys at=%u n=%u nk=%u k=%u: wrote past guard\n", at, n, n_keys, i);
                g_failures++;
                goto done;
            }
        }
    }
    if (with_ac) {
        if (!ds4_gpu_tensor_read(ac, 0, ac_got, ac_n * sizeof(uint32_t))) {
            g_failures++;
            goto done;
        }
        for (uint32_t c = 0; c < at; c++) {
            if (ac_got[c] != c) {
                fprintf(stderr, "FAIL causal_keys at=%u n=%u ac[%u]=%u\n", at, n, c, ac_got[c]);
                g_failures++;
                goto done;
            }
        }
        for (uint32_t g = 0; g < 64u; g++) {
            if (ac_got[at + g] != poison) {
                fprintf(stderr, "FAIL causal_keys at=%u n=%u ac: wrote past guard\n", at, n);
                g_failures++;
                goto done;
            }
        }
    }
done:
    for (uint32_t i = 0; i < n_keys; i++) ds4_gpu_tensor_free(kt[i]);
    ds4_gpu_tensor_free(ac);
    free(ref); free(got); free(ac_got);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void bench_cold_dram(void) {
    const struct { uint32_t in, out; const char *name; } bshapes[] = {
        {4096u, 4096u, "4096x4096"},
        {1536u, 16384u, "1536x16384"},
        {16384u, 4096u, "16384x4096"},
        {4096u, 2048u, "4096x2048"},
    };
    const uint32_t row_counts[] = {1u, 2u, 3u, 4u, 5u, 6u, 8u};
    for (size_t si = 0; si < sizeof(bshapes) / sizeof(bshapes[0]); si++) {
        const uint32_t in_dim = bshapes[si].in, out_dim = bshapes[si].out;
        const uint64_t mat_bytes = (uint64_t)out_dim * (in_dim / QK_K) * BLOCK_Q4_K_BYTES;
        const uint64_t stride = (mat_bytes + 4095u) / 4096u * 4096u;
        const uint32_t n_bufs = (uint32_t)((256ull * 1024ull * 1024ull + stride - 1u) / stride);
        const uint32_t passes = 4u;
        const uint64_t total = (uint64_t)n_bufs * stride + 16384u;
        uint8_t *big = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (big == MAP_FAILED) { perror("mmap bench"); return; }
        for (uint32_t i = 0; i < n_bufs; i++) {
            fill_q4_k_blocks(big + (uint64_t)i * stride, (uint64_t)out_dim * (in_dim / QK_K));
        }
        if (!ds4_gpu_set_model_map(big, total)) {
            fprintf(stderr, "bench: failed to map rotating weights\n");
            munmap(big, total);
            return;
        }
        for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(row_counts[0]); ri++) {
            const uint32_t rows = row_counts[ri];
            ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * in_dim * sizeof(float));
            ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)rows * out_dim * sizeof(float));
            double t_off = 0.0, t_on = 0.0;
            for (int tok = 0; tok <= 1; tok++) {
                setenv("DS4_METAL_Q4_MV_TOK", tok ? "1" : "0", 1);
                for (uint32_t w = 0; w < 6u; w++) {
                    ds4_gpu_begin_commands();
                    for (uint32_t i = 0; i < n_bufs; i++) {
                        ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(to, big, total, (uint64_t)i * stride,
                                                                     in_dim, out_dim, tx, rows);
                    }
                    ds4_gpu_end_commands();
                }
                const double t0 = now_s();
                for (uint32_t p = 0; p < passes; p++) {
                    ds4_gpu_begin_commands();
                    for (uint32_t i = 0; i < n_bufs; i++) {
                        ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(to, big, total, (uint64_t)i * stride,
                                                                     in_dim, out_dim, tx, rows);
                    }
                    ds4_gpu_end_commands();
                }
                const double dt = (now_s() - t0) / (double)(passes * n_bufs);
                if (tok == 0) t_off = dt;
                else t_on = dt;
            }
            printf("cold-dram %-10s (%u bufs) rows=%u: off=%6.1f us (%5.1f GB/s) on=%6.1f us (%5.1f GB/s) speedup=%.2fx\n",
                   bshapes[si].name, n_bufs, rows,
                   t_off * 1e6, (double)mat_bytes / t_off / 1e9,
                   t_on * 1e6, (double)mat_bytes / t_on / 1e9,
                   t_off / t_on);
            ds4_gpu_tensor_free(tx);
            ds4_gpu_tensor_free(to);
        }
        unsetenv("DS4_METAL_Q4_MV_TOK");
        ds4_gpu_set_model_map(g_map, g_map_bytes);
        munmap(big, total);
    }
    const struct { uint32_t in, n, outs[3], rows; const char *name; } jshapes[] = {
        {4096u, 2u, {1536u, 512u, 0u}, 2u, "qkv 4096->1536+512 r2"},
        {4096u, 2u, {1536u, 512u, 0u}, 3u, "qkv 4096->1536+512 r3"},
        {4096u, 2u, {1536u, 512u, 0u}, 4u, "qkv 4096->1536+512 r4"},
        {4096u, 2u, {1536u, 512u, 0u}, 6u, "qkv 4096->1536+512 r6"},
        {8192u, 3u, {1536u, 512u, 64u}, 1u, "ac  8192->1536+512+64 r1"},
    };
    for (size_t si = 0; si < sizeof(jshapes) / sizeof(jshapes[0]); si++) {
        const uint32_t in_dim = jshapes[si].in, rows = jshapes[si].rows;
        const int cnt = (int)jshapes[si].n;
        uint64_t row_b = (in_dim / QK_K) * BLOCK_Q4_K_BYTES, sum_b = 0, rel[3] = {0};
        for (int k = 0; k < cnt; k++) { rel[k] = sum_b; sum_b += (uint64_t)jshapes[si].outs[k] * row_b; }
        const uint64_t stride = (sum_b + 4095u) / 4096u * 4096u;
        const uint32_t n_bufs = (uint32_t)((256ull * 1024ull * 1024ull + stride - 1u) / stride);
        const uint32_t passes = 4u;
        const uint64_t total = (uint64_t)n_bufs * stride + 16384u;
        uint8_t *big = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (big == MAP_FAILED) continue;
        for (uint32_t i = 0; i < n_bufs; i++) fill_q4_k_blocks(big + (uint64_t)i * stride, sum_b / BLOCK_Q4_K_BYTES);
        if (!ds4_gpu_set_model_map(big, total)) { munmap(big, total); continue; }
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * in_dim * sizeof(float));
        ds4_gpu_tensor *to[3] = {0};
        for (int k = 0; k < cnt; k++) to[k] = ds4_gpu_tensor_alloc((uint64_t)rows * jshapes[si].outs[k] * sizeof(float));
        setenv("DS4_METAL_Q4_MV_TOK", "1", 1);
        setenv("DS4_METAL_Q4_MV_JOIN", "1", 1);
        double t_sep = 0.0, t_join = 0.0;
        for (int joined = 0; joined <= 1; joined++) {
            for (uint32_t w = 0; w < 4u; w++) {
                ds4_gpu_begin_commands();
                for (uint32_t i = 0; i < n_bufs; i++) {
                    const uint64_t base = (uint64_t)i * stride;
                    if (joined) {
                        ds4_gpu_matvec_join_item it[3];
                        for (int k = 0; k < cnt; k++) it[k] = (ds4_gpu_matvec_join_item){ to[k], base + rel[k], TYPE_Q4_K, jshapes[si].outs[k], NULL };
                        if (rows == 1u) ds4_gpu_matmul_join_decode_tensor(it, cnt, big, total, in_dim, tx);
                        else ds4_gpu_matmul_join_rows_tensor(it, cnt, big, total, in_dim, tx, rows);
                    } else {
                        for (int k = 0; k < cnt; k++) ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(to[k], big, total, base + rel[k], in_dim, jshapes[si].outs[k], tx, rows);
                    }
                }
                ds4_gpu_end_commands();
            }
            const double t0 = now_s();
            for (uint32_t p = 0; p < passes; p++) {
                ds4_gpu_begin_commands();
                for (uint32_t i = 0; i < n_bufs; i++) {
                    const uint64_t base = (uint64_t)i * stride;
                    if (joined) {
                        ds4_gpu_matvec_join_item it[3];
                        for (int k = 0; k < cnt; k++) it[k] = (ds4_gpu_matvec_join_item){ to[k], base + rel[k], TYPE_Q4_K, jshapes[si].outs[k], NULL };
                        if (rows == 1u) ds4_gpu_matmul_join_decode_tensor(it, cnt, big, total, in_dim, tx);
                        else ds4_gpu_matmul_join_rows_tensor(it, cnt, big, total, in_dim, tx, rows);
                    } else {
                        for (int k = 0; k < cnt; k++) ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(to[k], big, total, base + rel[k], in_dim, jshapes[si].outs[k], tx, rows);
                    }
                }
                ds4_gpu_end_commands();
            }
            const double dt = (now_s() - t0) / (double)(passes * n_bufs);
            if (joined) t_join = dt;
            else t_sep = dt;
        }
        printf("cold-dram join   %-24s: sep=%6.1f us join=%6.1f us speedup=%.2fx\n",
               jshapes[si].name, t_sep * 1e6, t_join * 1e6, t_sep / t_join);
        ds4_gpu_tensor_free(tx);
        for (int k = 0; k < cnt; k++) ds4_gpu_tensor_free(to[k]);
        ds4_gpu_set_model_map(g_map, g_map_bytes);
        munmap(big, total);
    }
    unsetenv("DS4_METAL_Q4_MV_TOK");
    unsetenv("DS4_METAL_Q4_MV_JOIN");
}

int main(int argc, char **argv) {
    build_map();
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) {
        fprintf(stderr, "GPU initialization failed\n");
        return 1;
    }
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        bench_cold_dram();
        return 0;
    }
    for (int tok = 0; tok <= 1; tok++) {
        for (uint32_t s = 0; s < N_SHAPES; s++) {
            for (uint32_t rows = 1; rows <= 8; rows++) {
                if (g_shapes[s].out > 8192u && rows > 4 && rows < 8) continue;
                check_shape(s, rows, tok != 0, false);
                check_shape(s, rows, tok != 0, true);
            }
            if (g_shapes[s].out <= 4096u) {
                check_shape(s, 9u, tok != 0, true);
                if (tok) {
                    check_shape(s, 12u, true, true);
                    check_shape(s, 16u, true, true);
                    check_shape(s, 12u, true, false);
                    check_shape(s, 16u, true, false);
                }
            }
        }
    }
    for (uint32_t s = 0; s < N_SHAPES; s++) {
        if (g_shapes[s].in < 768u || g_shapes[s].out > 4096u) continue;
        for (uint32_t rows = 2; rows <= 8; rows += 2) {
            check_kslice(s, rows);
        }
        check_kslice(s, 3u);
        check_kslice(s, 12u);
        check_kslice(s, 16u);
    }
    {
        for (uint32_t rows = 1u; rows <= 6u; rows++) {
            check_rows_exact_dispatch(0u, rows);
            check_rows_exact_dispatch(8u, rows);
        }
        check_rows_exact_dispatch(0u, 16u);
        check_rows_exact_dispatch(8u, 16u);
        const uint32_t qkv_outs[2] = {1536u, 512u};
        const uint64_t qkv_offs[2] = {g_off[0], g_off[2]};
        for (uint32_t rows = 1u; rows <= 8u; rows++) {
            check_join_q4_k(4096u, qkv_outs, qkv_offs, 2, rows, false, true, "dfly q_a+kv_a");
        }
        check_join_q4_k(4096u, qkv_outs, qkv_offs, 2, 9u, false, true, "dfly q_a+kv_a");
        check_join_q4_k(4096u, qkv_outs, qkv_offs, 2, 12u, false, true, "dfly q_a+kv_a");
        check_join_q4_k(4096u, qkv_outs, qkv_offs, 2, 16u, false, true, "dfly q_a+kv_a");
        check_join_q4_k(4096u, qkv_outs, qkv_offs, 2, 3u, false, false, "dfly q_a+kv_a tok=0");
        const uint32_t ac_outs[3] = {1536u, 512u, 64u};
        const uint64_t ac_offs[3] = {g_off[6], g_off2[6], g_off[7]};
        const uint32_t ac_rows[] = {1u, 2u, 3u, 6u, 12u, 16u};
        for (size_t i = 0; i < sizeof(ac_rows) / sizeof(ac_rows[0]); i++) {
            check_join_q4_k(8192u, ac_outs, ac_offs, 3, ac_rows[i], false, true, "dfly acorr 3-join");
        }
        const uint32_t four_outs[4] = {5u, 5u, 5u, 5u};
        const uint64_t four_offs[4] = {g_off[8], g_off2[8], g_off[8], g_off2[8]};
        check_join_q4_k(256u, four_outs, four_offs, 4, 1u, true, true, "per-item-x 4-join r1");
        check_join_q4_k(256u, four_outs, four_offs, 4, 4u, true, false, "per-item-x 4-join r4 tok=0");
        check_join_q4_k(256u, four_outs, four_offs, 4, 16u, true, true, "per-item-x 4-join r16");
        const uint32_t odd_outs[2] = {5u, 5u};
        const uint64_t odd_offs[2] = {g_off[8], g_off2[8]};
        for (uint32_t rows = 1u; rows <= 6u; rows++) {
            check_join_q4_k(256u, odd_outs, odd_offs, 2, rows, false, true, "odd 2-join");
        }
        check_join_q4_k(256u, odd_outs, odd_offs, 2, 16u, false, true, "odd 2-join");
        {
            const uint32_t s = 3u, rows = 16u, iters = 20u;
            const shape *sh = &g_shapes[s];
            ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)rows * sh->in * sizeof(float));
            ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)rows * sh->out * sizeof(float));
            if (tx && to) {
                double t_off = 0.0, t_on = 0.0;
                for (int mode = 0; mode < 2; mode++) {
                    setenv("DS4_METAL_Q4_MV_TOK", mode == 0 ? "0" : "1", 1);
                    for (int w = 0; w < 3; w++)
                        ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(to, g_map, g_map_bytes, g_off[s],
                                                                     sh->in, sh->out, tx, rows);
                    ds4_gpu_begin_commands();
                    const double t0 = now_s();
                    for (uint32_t i = 0; i < iters; i++)
                        ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(to, g_map, g_map_bytes, g_off[s],
                                                                     sh->in, sh->out, tx, rows);
                    ds4_gpu_end_commands();
                    const double us = (now_s() - t0) * 1e6 / iters;
                    if (mode == 0) t_off = us; else t_on = us;
                }
                setenv("DS4_METAL_Q4_MV_TOK", "1", 1);
                const double wbytes = (double)sh->out * (sh->in / QK_K) * BLOCK_Q4_K_BYTES;
                printf("b16 timing q4_K %s (%u->%u) rows=16: grid=%.1f us, tok8x2=%.1f us (%.2fx, %.1f GB/s)\n",
                       sh->name, sh->in, sh->out, t_off, t_on, t_off / t_on, wbytes / (t_on * 1e-6) / 1e9);
                ds4_gpu_tensor_free(tx);
                ds4_gpu_tensor_free(to);
            }
        }
    }
    {
        const uint32_t ats[] = {1u, 64u, 1024u, 2048u};
        for (size_t ai = 0; ai < sizeof(ats) / sizeof(ats[0]); ai++) {
            for (uint32_t n = 2u; n <= 6u; n++) {
                check_fill_causal_keys(ats[ai], n, 3u, true);
            }
        }
        check_fill_causal_keys(17u, 3u, 1u, false);
        check_fill_causal_keys(17u, 3u, 2u, true);
    }
    unsetenv("DS4_METAL_Q4_MV_TOK");
    unsetenv("DS4_METAL_Q4_MV_JOIN");
    if (g_failures) {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("q4_K matvec + join4 + causal_keys, 1..16 tokens: bit-equal, kslice too, right against fp64, ok\n");
    return 0;
}
