#define _DARWIN_C_SOURCE
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "ds4_internal.h"
#include "models/muse/ds4_muse_gpu.h"

enum {
    RMAX = 8,
    E = 8192, H = 128, HK = 16, D = 64, QD = H * D, KD = HK * D, LAT = 4096, FF = 4096, NE = 256, K = 8,
    V = 202048, WINDOW = 2048, RING = 2 * WINDOW, CTX = 8192, NE_SMALL = 16,
};

enum {
    T_Q8_0 = 8, T_Q2_K = 10, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ2_XXS = 16, T_MXFP4 = 39,
};

static const uint32_t g_rows[] = {1, 2, 3, 4, 8};
#define FOR_ROWS(k_) for (size_t k_ = 0; k_ < sizeof(g_rows) / sizeof(g_rows[0]); k_++)

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint8_t *g_map;
static uint64_t g_map_bytes, g_map_used;

static uint64_t rnd64(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}

static float rndf(void) { return (float)((double)(rnd64() >> 11) / 9007199254740992.0 * 2.0 - 1.0); }

static void fail(const char *what) {
    fprintf(stderr, "FAIL %s\n", what);
    exit(1);
}

typedef struct {
    uint32_t type, block_elems, block_bytes;
} quant_format;

static quant_format format_of(uint32_t type) {
    switch (type) {
    case T_Q8_0: return (quant_format){type, 32, 34};
    case T_Q2_K: return (quant_format){type, 256, 84};
    case T_Q4_K: return (quant_format){type, 256, 144};
    case T_Q5_K: return (quant_format){type, 256, 176};
    case T_Q6_K: return (quant_format){type, 256, 210};
    case T_IQ2_XXS: return (quant_format){type, 256, 66};
    case T_MXFP4: return (quant_format){type, 32, 17};
    default: fail("no format"); return (quant_format){0, 0, 0};
    }
}

static uint64_t matrix_bytes(uint32_t type, uint64_t rows, uint64_t cols) {
    const quant_format f = format_of(type);
    return rows * (cols / f.block_elems) * f.block_bytes;
}

static void put_half(uint8_t *p, float v) {
    const __fp16 h = (__fp16)v;
    memcpy(p, &h, 2);
}

static uint64_t region(uint32_t type, uint64_t bytes) {
    const quant_format f = format_of(type);
    const uint64_t off = (g_map_used + 16383u) & ~16383ull;
    const uint64_t blocks = bytes / f.block_bytes;
    if (off + blocks * f.block_bytes > g_map_bytes) fail("weight arena too small");
    uint8_t *base = g_map + off;
    for (uint64_t i = 0; i + 8u <= blocks * f.block_bytes; i += 8u) {
        const uint64_t r = rnd64();
        memcpy(base + i, &r, 8);
    }
    for (uint64_t b = 0; b < blocks; b++) {
        uint8_t *blk = base + b * f.block_bytes;
        const float d = 0.0005f + 0.0015f * (0.5f * rndf() + 0.5f), dmin = 0.0002f + 0.0004f * (0.5f * rndf() + 0.5f);
        switch (type) {
        case T_Q8_0: case T_IQ2_XXS: put_half(blk, d); break;
        case T_Q4_K: case T_Q5_K: put_half(blk, d); put_half(blk + 2, dmin); break;
        case T_Q2_K: put_half(blk + 80, d); put_half(blk + 82, dmin); break;
        case T_Q6_K: put_half(blk + 208, d); break;
        case T_MXFP4: blk[0] = (uint8_t)(118u + rnd64() % 6u); break;
        default: fail("region format");
        }
    }
    g_map_used = off + blocks * f.block_bytes;
    return off;
}

static uint64_t region_f32(uint64_t n, float lo, float hi) {
    const uint64_t off = (g_map_used + 255u) & ~255ull;
    if (off + n * sizeof(float) > g_map_bytes) fail("weight arena too small");
    float *w = (float *)(g_map + off);
    for (uint64_t i = 0; i < n; i++) w[i] = lo + (hi - lo) * (0.5f * rndf() + 0.5f);
    g_map_used = off + n * sizeof(float);
    return off;
}

static ds4_gpu_tensor *poisoned(uint64_t words) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(words * sizeof(float));
    if (!t || !ds4_gpu_tensor_fill_f32(t, NAN, words)) fail("output allocation");
    return t;
}

static float *random_host(uint64_t n, float scale) {
    float *h = malloc(n * sizeof(float));
    if (!h) fail("host allocation");
    for (uint64_t i = 0; i < n; i++) h[i] = rndf() * scale;
    return h;
}

static ds4_gpu_tensor *upload(const void *h, uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    if (!t || !ds4_gpu_tensor_write(t, 0, h, bytes)) fail("input upload");
    return t;
}

static ds4_gpu_tensor *random_rows(uint64_t floats, float scale) {
    float *h = random_host(floats, scale);
    ds4_gpu_tensor *t = upload(h, floats * sizeof(float));
    free(h);
    return t;
}

static ds4_gpu_tensor *rows_then_poison(const float *h, uint32_t rows, uint64_t width) {
    const uint64_t n = (uint64_t)(RMAX + 1u) * width;
    float *c = malloc(n * sizeof(float));
    if (!c) fail("host allocation");
    for (uint64_t i = 0; i < n; i++) c[i] = i < (uint64_t)rows * width ? h[i] : NAN;
    ds4_gpu_tensor *t = upload(c, n * sizeof(float));
    free(c);
    return t;
}

static ds4_gpu_tensor *row_of(ds4_gpu_tensor *t, uint32_t row, uint64_t width) {
    ds4_gpu_tensor *v = ds4_gpu_tensor_view(t, (uint64_t)row * width * sizeof(float), width * sizeof(float));
    if (!v) fail("row view");
    return v;
}

static uint32_t *words_of(ds4_gpu_tensor *t, uint64_t words) {
    uint32_t *h = malloc(words * sizeof(uint32_t));
    if (!h || !ds4_gpu_tensor_read(t, 0, h, words * sizeof(uint32_t))) fail("readback");
    return h;
}

static void same_words(const char *what, uint32_t rows, ds4_gpu_tensor *alone, ds4_gpu_tensor *batched,
                       uint64_t width, uint32_t live_rows, uint32_t all_rows, bool finite_words) {
    const uint64_t n = (uint64_t)all_rows * width;
    uint32_t *a = words_of(alone, n), *b = words_of(batched, n);
    float nan_value = NAN;
    uint32_t poison;
    memcpy(&poison, &nan_value, sizeof(poison));
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t r = (uint32_t)(i / width);
        const bool live = r < live_rows;
        if (live && a[i] != b[i]) {
            fprintf(stderr, "FAIL %s: %u rows batched, row %u word %llu: batched 0x%08x alone 0x%08x\n", what, rows, r,
                    (unsigned long long)(i % width), b[i], a[i]);
            exit(1);
        }
        if (live && finite_words && (a[i] & 0x7f800000u) == 0x7f800000u) {
            fprintf(stderr, "FAIL %s: %u rows, row %u word %llu is not finite alone (0x%08x)\n", what, rows, r,
                    (unsigned long long)(i % width), a[i]);
            exit(1);
        }
        if (!live && b[i] != poison) {
            fprintf(stderr, "FAIL %s: %u rows batched wrote row %u word %llu past its rows\n", what, rows, r,
                    (unsigned long long)(i % width));
            exit(1);
        }
    }
    free(a);
    free(b);
}

static void same_rows(const char *what, uint32_t rows, ds4_gpu_tensor *alone, ds4_gpu_tensor *batched, uint64_t width) {
    same_words(what, rows, alone, batched, width, rows, rows + 1u, true);
}

static void begin(void) {
    if (!ds4_gpu_begin_commands()) fail("begin commands");
}

static void end(void) {
    if (!ds4_gpu_end_commands()) fail("end commands");
}

static void say(const char *what) {
    fprintf(stderr, "Muse session rows: %s equal one row at a time at 1, 2, 3, 4 and 8 rows\n", what);
}

static void check_dense(const char *what, uint32_t type, uint64_t off, uint32_t in, uint32_t out) {
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * in, 1.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * out), *batched = poisoned((uint64_t)(RMAX + 1u) * out);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, in), *ov = row_of(alone, r, out);
            if (!ds4_gpu_matmul_quant_tensor(ov, g_map, g_map_bytes, off, type, in, out, xv, 1)) fail("one-row matvec");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        const int ok = type == T_Q8_0
            ? ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(batched, g_map, g_map_bytes, off, in, out, x, rows)
            : ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(batched, g_map, g_map_bytes, off, in, out, x, rows, false);
        if (!ok) fail("decode rows matvec");
        end();
        same_rows(what, rows, alone, batched, out);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    char line[160];
    snprintf(line, sizeof(line), "%s (%s, %u -> %u)", what, type == T_Q8_0 ? "Q8_0" : "Q6_K", in, out);
    say(line);
}

static void check_join(uint32_t q_type, uint64_t q_off, uint64_t k_off, uint64_t v_off, uint64_t g_off, uint32_t qd,
                       uint32_t kd) {
    const uint32_t outs[4] = {qd, kd, kd, qd};
    const uint64_t offs[4] = {q_off, k_off, v_off, g_off};
    const uint32_t types[4] = {q_type, T_Q8_0, T_Q8_0, T_Q8_0};
    static const char *const names[4] = {"joined q", "joined k", "joined v", "joined gate"};
    ds4_gpu_matvec_join_item probe[4];
    for (int i = 0; i < 4; i++) probe[i] = (ds4_gpu_matvec_join_item){NULL, offs[i], types[i], outs[i], NULL};
    const bool joined = ds4_gpu_matmul_join_decode_takes(probe, 4, E);
    if (!joined && qd == QD) fail("the join does not take Muse Spark's q, k, v and gate");
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * E, 1.0f);
        ds4_gpu_tensor *alone[4], *batched[4];
        for (int i = 0; i < 4; i++) {
            alone[i] = poisoned((uint64_t)(RMAX + 1u) * outs[i]);
            batched[i] = poisoned((uint64_t)(RMAX + 1u) * outs[i]);
        }
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, E), *ov[4];
            for (int i = 0; i < 4; i++) ov[i] = row_of(alone[i], r, outs[i]);
            if (joined) {
                ds4_gpu_matvec_join_item items[4];
                for (int i = 0; i < 4; i++)
                    items[i] = (ds4_gpu_matvec_join_item){ov[i], offs[i], types[i], outs[i], NULL};
                if (!ds4_gpu_matmul_join_decode_tensor(items, 4, g_map, g_map_bytes, E, xv)) fail("one-row join");
            } else {
                const ds4_gpu_q8_0_matvec_item kvg[3] = {
                    {ov[1], offs[1], E, outs[1], xv}, {ov[2], offs[2], E, outs[2], xv}, {ov[3], offs[3], E, outs[3], xv},
                };
                if (!ds4_gpu_matmul_quant_tensor(ov[0], g_map, g_map_bytes, offs[0], types[0], E, outs[0], xv, 1) ||
                    !ds4_gpu_matmul_q8_0_multi_decode_tensor(kvg, 3, g_map, g_map_bytes))
                    fail("one-row q and the k, v and gate dispatch");
            }
            for (int i = 0; i < 4; i++) ds4_gpu_tensor_free(ov[i]);
            ds4_gpu_tensor_free(xv);
        }
        for (int i = 0; i < 4; i++) {
            const int ok = types[i] == T_Q8_0
                ? ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(batched[i], g_map, g_map_bytes, offs[i], E, outs[i], x, rows)
                : ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(batched[i], g_map, g_map_bytes, offs[i], E, outs[i], x, rows,
                                                               joined);
            if (!ok) fail("joined decode rows");
        }
        end();
        for (int i = 0; i < 4; i++) same_rows(names[i], rows, alone[i], batched[i], outs[i]);
        ds4_gpu_tensor_free(x);
        for (int i = 0; i < 4; i++) {
            ds4_gpu_tensor_free(alone[i]);
            ds4_gpu_tensor_free(batched[i]);
        }
    }
    char line[200];
    snprintf(line, sizeof(line), "q (%s), k, v and gate (Q8_0) at %u, %u, %u, %u wide against the one-row %s",
             q_type == T_Q6_K ? "Q6_K" : "Q8_0", qd, kd, kd, qd, joined ? "join" : "q and the k, v and gate dispatch");
    say(line);
}

static void check_weight_norm(const char *what, uint64_t w_off, uint32_t n, uint32_t per_row) {
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        const uint64_t width = (uint64_t)n * per_row;
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * width, 3.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * width), *batched = poisoned((uint64_t)(RMAX + 1u) * width);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, width), *ov = row_of(alone, r, width);
            if (!ds4_gpu_rms_norm_weight_rows_tensor(ov, xv, g_map, g_map_bytes, w_off, n, per_row, 1e-5f))
                fail("one-row weighted norm");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        if (!ds4_gpu_rms_norm_weight_rows_tensor(batched, x, g_map, g_map_bytes, w_off, n, rows * per_row, 1e-5f))
            fail("weighted norm rows");
        end();
        same_rows(what, rows, alone, batched, width);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    say(what);
}

static void check_plain_norm(void) {
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * E, 2.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * E), *batched = poisoned((uint64_t)(RMAX + 1u) * E);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, E), *ov = row_of(alone, r, E);
            if (!ds4_gpu_rms_norm_plain_rows_tensor(ov, xv, E, 1, 1e-5f)) fail("one-row plain norm");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        if (!ds4_gpu_rms_norm_plain_rows_tensor(batched, x, E, rows, 1e-5f)) fail("plain norm rows");
        end();
        same_rows("the embedding's plain norm", rows, alone, batched, E);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    say("the embedding's plain norm (8192)");
}

static void check_head_gate(void) {
    const uint64_t width = (uint64_t)H * D;
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        float *xh = random_host((uint64_t)(RMAX + 1u) * width, 2.0f);
        ds4_gpu_tensor *alone = rows_then_poison(xh, rows, width), *batched = rows_then_poison(xh, rows, width);
        ds4_gpu_tensor *gate = random_rows((uint64_t)(RMAX + 1u) * width, 3.0f);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(alone, r, width), *gv = row_of(gate, r, width);
            if (!ds4_gpu_core_rms_norm_gate_rows_tensor(xv, gv, H, D, 1e-5f)) fail("one-row head norm and gate");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(gv);
        }
        if (!ds4_gpu_core_rms_norm_gate_rows_tensor(batched, gate, rows * H, D, 1e-5f)) fail("head norm and gate rows");
        end();
        same_rows("the head norm and gate", rows, alone, batched, width);
        free(xh);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
        ds4_gpu_tensor_free(gate);
    }
    say("the head norm and gate (128 heads of 64)");
}

static void check_residual(bool with_norm, uint64_t scale_off, uint64_t alpha_off, uint64_t beta_off, uint64_t norm_off) {
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *stream = random_rows((uint64_t)(RMAX + 1u) * E, 2.0f);
        ds4_gpu_tensor *branch = random_rows((uint64_t)(RMAX + 1u) * E, 4.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * E), *batched = poisoned((uint64_t)(RMAX + 1u) * E);
        ds4_gpu_tensor *alone_n = poisoned((uint64_t)(RMAX + 1u) * E), *batched_n = poisoned((uint64_t)(RMAX + 1u) * E);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *sv = row_of(stream, r, E), *bv = row_of(branch, r, E);
            ds4_gpu_tensor *ov = row_of(alone, r, E), *nv = row_of(alone_n, r, E);
            const int ok = with_norm
                ? ds4_gpu_core_rms_norm_residual_norm_tensor(ov, nv, sv, bv, g_map, g_map_bytes, scale_off, alpha_off,
                                                             beta_off, norm_off, E, 1, 1e-8f, 1e-5f)
                : ds4_gpu_core_rms_norm_residual_tensor(ov, sv, bv, g_map, g_map_bytes, scale_off, alpha_off, beta_off,
                                                        E, 1, 1e-8f);
            if (!ok) fail("one-row residual");
            ds4_gpu_tensor *v[] = {sv, bv, ov, nv};
            for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
        }
        const int ok = with_norm
            ? ds4_gpu_core_rms_norm_residual_norm_tensor(batched, batched_n, stream, branch, g_map, g_map_bytes, scale_off,
                                                         alpha_off, beta_off, norm_off, E, rows, 1e-8f, 1e-5f)
            : ds4_gpu_core_rms_norm_residual_tensor(batched, stream, branch, g_map, g_map_bytes, scale_off, alpha_off,
                                                    beta_off, E, rows, 1e-8f);
        if (!ok) fail("residual rows");
        end();
        same_rows(with_norm ? "the residual with the next norm" : "the last layer's residual", rows, alone, batched, E);
        if (with_norm) same_rows("the norm after the residual", rows, alone_n, batched_n, E);
        ds4_gpu_tensor *v[] = {stream, branch, alone, batched, alone_n, batched_n};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    say(with_norm ? "the residual with the next norm (8192)" : "the last layer's residual (8192)");
}

static ds4_gpu_tensor *random_ids(uint32_t rows_all, uint32_t per_row, uint32_t below) {
    int32_t *h = malloc((size_t)rows_all * per_row * sizeof(int32_t));
    if (!h) fail("host allocation");
    for (uint32_t r = 0; r < rows_all; r++)
        for (uint32_t s = 0; s < per_row; s++) {
            int32_t id;
            bool fresh;
            do {
                id = (int32_t)(rnd64() % below);
                fresh = true;
                for (uint32_t t = 0; t < s; t++) fresh = fresh && h[(size_t)r * per_row + t] != id;
            } while (!fresh);
            h[(size_t)r * per_row + s] = id;
        }
    ds4_gpu_tensor *t = upload(h, (uint64_t)rows_all * per_row * sizeof(int32_t));
    free(h);
    return t;
}

static ds4_gpu_tensor *id_row(ds4_gpu_tensor *t, uint32_t row, uint32_t per_row) {
    ds4_gpu_tensor *v = ds4_gpu_tensor_view(t, (uint64_t)row * per_row * sizeof(int32_t), (uint64_t)per_row * sizeof(int32_t));
    if (!v) fail("id view");
    return v;
}

static void check_router(uint64_t bias_off) {
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *logits = random_rows((uint64_t)(RMAX + 1u) * NE, 4.0f);
        ds4_gpu_tensor *sel_a = poisoned((uint64_t)(RMAX + 1u) * K), *sel_b = poisoned((uint64_t)(RMAX + 1u) * K);
        ds4_gpu_tensor *w_a = poisoned((uint64_t)(RMAX + 1u) * K), *w_b = poisoned((uint64_t)(RMAX + 1u) * K);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *lv = row_of(logits, r, NE), *sv = id_row(sel_a, r, K), *wv = row_of(w_a, r, K);
            if (!ds4_gpu_core_moe_router_sigmoid_topk_tensor(sv, wv, lv, g_map, g_map_bytes, bias_off, 1, NE, K,
                                                             6.103515625e-5f))
                fail("one-row router");
            ds4_gpu_tensor_free(lv);
            ds4_gpu_tensor_free(sv);
            ds4_gpu_tensor_free(wv);
        }
        if (!ds4_gpu_core_moe_router_sigmoid_topk_tensor(sel_b, w_b, logits, g_map, g_map_bytes, bias_off, rows, NE, K,
                                                         6.103515625e-5f))
            fail("router rows");
        end();
        same_words("the router's experts", rows, sel_a, sel_b, K, rows, rows + 1u, false);
        same_rows("the router's weights", rows, w_a, w_b, K);
        ds4_gpu_tensor *v[] = {logits, sel_a, sel_b, w_a, w_b};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    say("the sigmoid router's top 8 of 256");
}

static void check_experts(uint32_t type, uint32_t n_expert, uint64_t gate_off, uint64_t up_off, uint64_t down_off,
                          bool mid_too) {
    const uint64_t mid_w = (uint64_t)K * FF, part_w = (uint64_t)K * LAT;
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *l = random_rows((uint64_t)(RMAX + 1u) * LAT, 2.0f);
        ds4_gpu_tensor *mid_in = random_rows((uint64_t)(RMAX + 1u) * mid_w, 1.0f);
        ds4_gpu_tensor *sel = random_ids(RMAX + 1u, K, n_expert);
        ds4_gpu_tensor *mid_a = poisoned((uint64_t)(RMAX + 1u) * mid_w), *mid_b = poisoned((uint64_t)(RMAX + 1u) * mid_w);
        ds4_gpu_tensor *part_a = poisoned((uint64_t)(RMAX + 1u) * part_w), *part_b = poisoned((uint64_t)(RMAX + 1u) * part_w);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *lv = row_of(l, r, LAT), *sv = id_row(sel, r, K), *mv = row_of(mid_a, r, mid_w);
            ds4_gpu_tensor *miv = row_of(mid_in, r, mid_w), *pv = row_of(part_a, r, part_w);
            if (mid_too && !ds4_gpu_core_moe_mv_mid_tensor(mv, lv, sv, g_map, g_map_bytes, gate_off, up_off, type, n_expert,
                                                           1, K, LAT, FF, 0, 0, UINT32_MAX))
                fail("one-row expert gate/up");
            if (!ds4_gpu_core_moe_mv_down_tensor(pv, miv, sv, g_map, g_map_bytes, down_off, type, n_expert, 1, K, FF, LAT,
                                                 0, UINT32_MAX))
                fail("one-row expert down");
            ds4_gpu_tensor *v[] = {lv, sv, mv, miv, pv};
            for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
        }
        if (mid_too && !ds4_gpu_core_moe_mv_mid_tensor(mid_b, l, sel, g_map, g_map_bytes, gate_off, up_off, type, n_expert,
                                                       rows, K, LAT, FF, 0, 0, UINT32_MAX))
            fail("expert gate/up rows");
        if (!ds4_gpu_core_moe_mv_down_tensor(part_b, mid_in, sel, g_map, g_map_bytes, down_off, type, n_expert, rows, K, FF,
                                             LAT, 0, UINT32_MAX))
            fail("expert down rows");
        end();
        if (mid_too) same_rows("the expert gate/up", rows, mid_a, mid_b, mid_w);
        same_rows("the expert down", rows, part_a, part_b, part_w);
        ds4_gpu_tensor *v[] = {l, mid_in, sel, mid_a, mid_b, part_a, part_b};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    char line[160];
    snprintf(line, sizeof(line), "the experts' %s (type %u, %u experts, 4096 -> 4096 -> 4096, 8 a token)",
             mid_too ? "gate/up and down" : "down", type, n_expert);
    say(line);
}

static void check_combine(uint64_t norm_off, bool tp) {
    const uint64_t part_w = (uint64_t)K * LAT, out_w = tp ? 2u * (uint64_t)LAT : LAT;
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *part = random_rows((uint64_t)(RMAX + 1u) * part_w, 2.0f);
        float *wh = random_host((uint64_t)(RMAX + 1u) * K, 1.0f);
        for (uint64_t i = 0; i < (uint64_t)(RMAX + 1u) * K; i++) wh[i] = 0.05f + 0.1f * fabsf(wh[i]);
        ds4_gpu_tensor *weights = upload(wh, (uint64_t)(RMAX + 1u) * K * sizeof(float));
        free(wh);
        ds4_gpu_tensor *ids = tp ? random_ids(RMAX + 1u, K, NE) : NULL;
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * out_w), *batched = poisoned((uint64_t)(RMAX + 1u) * out_w);
        begin();
        if (tp && !ds4_gpu_core_moe_tp_owner_mask_tensor(ids, (RMAX + 1u) * K, 0, NE / 2u)) fail("owner mask");
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *pv = row_of(part, r, part_w), *wv = row_of(weights, r, K), *ov = row_of(alone, r, out_w);
            ds4_gpu_tensor *iv = tp ? id_row(ids, r, K) : NULL;
            if (!ds4_gpu_core_moe_reduce_norm_tensor(ov, pv, wv, iv, tp, g_map, g_map_bytes, norm_off, 1, K, K, LAT, 1e-8f))
                fail("one-row combine");
            ds4_gpu_tensor_free(pv);
            ds4_gpu_tensor_free(wv);
            ds4_gpu_tensor_free(ov);
            ds4_gpu_tensor_free(iv);
        }
        if (!ds4_gpu_core_moe_reduce_norm_tensor(batched, part, weights, ids, tp, g_map, g_map_bytes, norm_off, rows, K,
                                                 K, LAT, 1e-8f))
            fail("combine rows");
        end();
        same_words(tp ? "the tensor rank's combine" : "the per-slot-norm combine", rows, alone, batched, out_w, rows,
                   rows + 1u, !tp);
        ds4_gpu_tensor *v[] = {part, weights, ids, alone, batched};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    say(tp ? "the tensor rank's combine of its own experts, as fixed point (8 slots of 4096)"
           : "the per-slot-norm combine (8 slots of 4096)");
}

static void check_softcap(void) {
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        float *h = random_host((uint64_t)(RMAX + 1u) * V, 40.0f);
        ds4_gpu_tensor *alone = rows_then_poison(h, rows, V), *batched = rows_then_poison(h, rows, V);
        free(h);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *v = row_of(alone, r, V);
            if (!ds4_gpu_muse_logit_softcap_tensor(v, V, 0.1767766922712326f, 30.0f)) fail("one-row softcap");
            ds4_gpu_tensor_free(v);
        }
        if (!ds4_gpu_muse_logit_softcap_tensor(batched, (uint64_t)rows * V, 0.1767766922712326f, 30.0f))
            fail("softcap rows");
        end();
        same_rows("the logits' softcap", rows, alone, batched, V);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    say("the logits' softcap (202048)");
}

static void check_embed(uint32_t type, uint64_t table_off, uint32_t n_vocab) {
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        int32_t ids[RMAX + 1u];
        for (uint32_t r = 0; r <= RMAX; r++) ids[r] = (int32_t)(rnd64() % n_vocab);
        ids[0] = (int32_t)n_vocab - 1;
        ds4_gpu_tensor *tokens = upload(ids, sizeof(ids));
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * E), *batched = poisoned((uint64_t)(RMAX + 1u) * E);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *tv = id_row(tokens, r, 1), *ov = row_of(alone, r, E);
            if (!ds4_gpu_embed_tokens_quant_tensor(ov, tv, g_map, g_map_bytes, table_off, type, n_vocab, 1, E))
                fail("one-token embedding");
            ds4_gpu_tensor_free(tv);
            ds4_gpu_tensor_free(ov);
        }
        if (!ds4_gpu_embed_tokens_quant_tensor(batched, tokens, g_map, g_map_bytes, table_off, type, n_vocab, rows, E))
            fail("embedding rows");
        end();
        same_rows("the embedding", rows, alone, batched, E);
        ds4_gpu_tensor_free(tokens);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    char line[96];
    snprintf(line, sizeof(line), "the embedding (%s, %u x 8192)", type == T_Q8_0 ? "Q8_0" : "Q4_K", n_vocab);
    say(line);
}

static uint64_t region_narrow_source(bool f32_weight) {
    const uint64_t n = (uint64_t)E * NE, elem = f32_weight ? sizeof(float) : sizeof(__fp16);
    const uint64_t off = (g_map_used + 255u) & ~255ull;
    if (off + n * elem > g_map_bytes) fail("weight arena too small");
    for (uint64_t i = 0; i < n; i++) {
        if (f32_weight) {
            const float v = 0.08f * rndf();
            uint32_t bits;
            memcpy(&bits, &v, sizeof(bits));
            bits &= 0xffff0000u;
            memcpy(g_map + off + i * elem, &bits, sizeof(bits));
        } else {
            const uint64_t r = rnd64();
            const float m = ldexpf(1.0f + (float)(r & 7u) / 8.0f, -7 - (int)((r >> 3) % 4u));
            const __fp16 h = (__fp16)((r >> 5) & 1u ? -m : m);
            memcpy(g_map + off + i * elem, &h, sizeof(h));
        }
    }
    g_map_used = off + n * elem;
    return off;
}

static void check_f32_router(uint64_t off) {
    for (uint32_t rows = 2u; rows <= RMAX; rows++) {
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * E, 2.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * NE), *batched = poisoned((uint64_t)(RMAX + 1u) * NE);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, E), *ov = row_of(alone, r, NE);
            if (!ds4_gpu_matmul_f32_tensor(ov, g_map, g_map_bytes, off, E, NE, xv, 1)) fail("one-row F32 router");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        if (!ds4_gpu_matmul_f32_rows_exact_tensor(batched, g_map, g_map_bytes, off, E, NE, x, rows))
            fail("F32 router rows");
        end();
        same_rows("the F32 router", rows, alone, batched, NE);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    fprintf(stderr, "Muse session rows: the F32 router (8192 -> 256, no narrowed copy) in one dispatch equals one row "
                    "at a time at every row count from 2 to %u, a verify block's and a session batch's\n", (unsigned)RMAX);
}

static void check_narrow(const char *what, uint64_t off, bool f32_weight) {
    uint64_t file_bytes = 0;
    if (!ds4_gpu_narrow_build(g_map, g_map_bytes, off, f32_weight ? 1 : 0, E, NE, &file_bytes) ||
        !ds4_gpu_narrow_has(g_map, off))
        fail("the narrowed router copy was not built");
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * E, 2.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * NE), *batched = poisoned((uint64_t)(RMAX + 1u) * NE);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, E), *ov = row_of(alone, r, NE);
            if (!ds4_gpu_matmul_narrow_tensor(ov, g_map, off, E, NE, xv)) fail("one-row narrowed matvec");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        if (!ds4_gpu_matmul_narrow_rows_exact_tensor(batched, g_map, off, E, NE, x, rows)) fail("narrowed rows matvec");
        end();
        same_rows(what, rows, alone, batched, NE);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    char line[128];
    snprintf(line, sizeof(line), "%s (8192 -> 256)", what);
    say(line);
}

typedef struct {
    ds4_gpu_tensor *k_cache, *v_cache, *mask;
} session_cache;

static void cache_pair(session_cache *a, session_cache *b, uint32_t cap) {
    const uint64_t halves = (uint64_t)HK * cap * D;
    __fp16 *h = malloc(halves * sizeof(__fp16));
    if (!h) fail("host allocation");
    ds4_gpu_tensor **slots[2][2] = {{&a->k_cache, &b->k_cache}, {&a->v_cache, &b->v_cache}};
    for (int which = 0; which < 2; which++) {
        for (uint64_t i = 0; i < halves; i++) h[i] = (__fp16)rndf();
        *slots[which][0] = upload(h, halves * sizeof(__fp16));
        *slots[which][1] = upload(h, halves * sizeof(__fp16));
    }
    free(h);
    a->mask = poisoned((uint64_t)RING / 2u);
    b->mask = poisoned((uint64_t)RING / 2u);
}

static bool attend(const session_cache *c, bool sliding, uint32_t cap, uint32_t pos0, ds4_gpu_tensor *qn,
                   ds4_gpu_tensor *kn, ds4_gpu_tensor *v, ds4_gpu_tensor *heads) {
    const uint32_t n_keys = sliding && pos0 + 1u > cap ? cap : pos0 + 1u;
    if (sliding &&
        (!ds4_gpu_rope_tail_tensor(qn, 1, H, D, D, pos0, 262144, false, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) ||
         !ds4_gpu_rope_tail_tensor(kn, 1, HK, D, D, pos0, 262144, false, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)))
        return false;
    if (!ds4_gpu_core_kv_store_tensor(c->k_cache, c->v_cache, kn, v, 1, HK, D, cap, pos0, sliding)) return false;
    if (sliding && !ds4_gpu_core_window_mask_tensor(c->mask, 1, cap, WINDOW, pos0, n_keys)) return false;
    return ds4_gpu_core_attention_tensor(heads, qn, c->k_cache, c->v_cache, sliding ? c->mask : NULL, 1, pos0, n_keys, cap,
                                         H, HK, D) != 0;
}

static void check_tapes(bool sliding) {
    const uint32_t cap = sliding ? RING : CTX;
    static const uint32_t ring_pos[RMAX] = {5, 4100, 31, 6000, 2047, 64, 4095, 9001};
    static const uint32_t ctx_pos[RMAX] = {0, 37, 8191, 1000, 4096, 63, 777, 5000};
    const uint32_t *pos = sliding ? ring_pos : ctx_pos;
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        session_cache a[RMAX], b[RMAX];
        for (uint32_t r = 0; r < rows; r++) cache_pair(&a[r], &b[r], cap);
        float *qh = random_host((uint64_t)(RMAX + 1u) * QD, 1.0f), *kh = random_host((uint64_t)(RMAX + 1u) * KD, 1.0f);
        float *vh = random_host((uint64_t)(RMAX + 1u) * KD, 1.0f);
        ds4_gpu_tensor *qa = rows_then_poison(qh, rows, QD), *qb = rows_then_poison(qh, rows, QD);
        ds4_gpu_tensor *ka = rows_then_poison(kh, rows, KD), *kb = rows_then_poison(kh, rows, KD);
        ds4_gpu_tensor *v = rows_then_poison(vh, rows, KD);
        ds4_gpu_tensor *ha = poisoned((uint64_t)(RMAX + 1u) * QD), *hb = poisoned((uint64_t)(RMAX + 1u) * QD);
        free(qh);
        free(kh);
        free(vh);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *qv = row_of(qa, r, QD), *kv = row_of(ka, r, KD), *vv = row_of(v, r, KD), *hv = row_of(ha, r, QD);
            if (!attend(&a[r], sliding, cap, pos[r], qv, kv, vv, hv)) fail("a session's attention alone");
            ds4_gpu_tensor *t[] = {qv, kv, vv, hv};
            for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) ds4_gpu_tensor_free(t[i]);
        }
        end();
        begin();
        ds4_gpu_set_verify_concurrent(1);
        void *tapes[RMAX] = {0};
        ds4_gpu_tensor *views[RMAX][4];
        for (uint32_t r = 0; r < rows; r++) {
            views[r][0] = row_of(qb, r, QD);
            views[r][1] = row_of(kb, r, KD);
            views[r][2] = row_of(v, r, KD);
            views[r][3] = row_of(hb, r, QD);
            if (!ds4_gpu_tape_begin_row(r)) fail("tape begin");
            if (!attend(&b[r], sliding, cap, pos[r], views[r][0], views[r][1], views[r][2], views[r][3]))
                fail("a session's attention on its tape");
            tapes[r] = ds4_gpu_tape_end();
            if (!tapes[r]) fail("a session's attention could not be taped");
        }
        if (!ds4_gpu_tapes_replay(tapes, rows)) fail("tape replay");
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tape_free(tapes[r]);
            for (int i = 0; i < 4; i++) ds4_gpu_tensor_free(views[r][i]);
        }
        ds4_gpu_set_verify_concurrent(0);
        end();
        const char *kind = sliding ? "ring" : "linear cache";
        char what[96];
        snprintf(what, sizeof(what), "the taped attention's heads (%s)", kind);
        same_rows(what, rows, ha, hb, QD);
        snprintf(what, sizeof(what), "the taped rope of q (%s)", kind);
        same_words(what, rows, qa, qb, QD, rows, rows + 1u, true);
        snprintf(what, sizeof(what), "the taped rope of k (%s)", kind);
        same_words(what, rows, ka, kb, KD, rows, rows + 1u, true);
        const uint64_t cache_words = (uint64_t)HK * cap * D / 2u;
        for (uint32_t r = 0; r < rows; r++) {
            snprintf(what, sizeof(what), "session %u's K cache (%s)", r, kind);
            same_words(what, rows, a[r].k_cache, b[r].k_cache, cache_words, 1, 1, false);
            snprintf(what, sizeof(what), "session %u's V cache (%s)", r, kind);
            same_words(what, rows, a[r].v_cache, b[r].v_cache, cache_words, 1, 1, false);
            if (sliding) {
                snprintf(what, sizeof(what), "session %u's window mask", r);
                const uint32_t n_keys = pos[r] + 1u > cap ? cap : pos[r] + 1u;
                same_words(what, rows, a[r].mask, b[r].mask, (n_keys + 1u) / 2u, 1, 1, false);
            }
            ds4_gpu_tensor *t[] = {a[r].k_cache, a[r].v_cache, a[r].mask, b[r].k_cache, b[r].v_cache, b[r].mask};
            for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) ds4_gpu_tensor_free(t[i]);
        }
        ds4_gpu_tensor *t[] = {qa, qb, ka, kb, v, ha, hb};
        for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) ds4_gpu_tensor_free(t[i]);
    }
    say(sliding ? "each session's rope, K/V store, window and attention on tapes over its own ring"
                : "each session's K/V store and attention on tapes over its own linear cache");
}

static bool attend_row(const session_cache *c, bool sliding, uint32_t cap, uint32_t pos, ds4_gpu_tensor *qn,
                       ds4_gpu_tensor *kn, ds4_gpu_tensor *v, ds4_gpu_tensor *heads, uint32_t hr, uint32_t hkr) {
    const uint32_t n_keys = sliding && pos + 1u > cap ? cap : pos + 1u;
    if (sliding &&
        (!ds4_gpu_rope_tail_tensor(qn, 1, hr, D, D, pos, 262144, false, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) ||
         !ds4_gpu_rope_tail_tensor(kn, 1, hkr, D, D, pos, 262144, false, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)))
        return false;
    if (!ds4_gpu_core_kv_store_tensor(c->k_cache, c->v_cache, kn, v, 1, hkr, D, cap, pos, sliding)) return false;
    if (sliding && !ds4_gpu_core_window_mask_tensor(c->mask, 1, cap, WINDOW, pos, n_keys)) return false;
    return ds4_gpu_core_attention_tensor(heads, qn, c->k_cache, c->v_cache, sliding ? c->mask : NULL, 1, pos, n_keys, cap,
                                         hr, hkr, D) != 0;
}

static bool attend_block(const session_cache *c, ds4_gpu_tensor *mask, bool sliding, uint32_t cap, uint32_t pos0,
                         uint32_t rows, ds4_gpu_tensor *qn, ds4_gpu_tensor *kn, ds4_gpu_tensor *v, ds4_gpu_tensor *heads,
                         uint32_t hr, uint32_t hkr, bool force_mask) {
    const uint32_t n_keys = sliding && pos0 + rows > cap ? cap : pos0 + rows;
    if (sliding &&
        (!ds4_gpu_rope_tail_tensor(qn, rows, hr, D, D, pos0, 262144, false, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) ||
         !ds4_gpu_rope_tail_tensor(kn, rows, hkr, D, D, pos0, 262144, false, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)))
        return false;
    const bool need_mask = sliding || force_mask || !ds4_gpu_core_attention_decode_causal_ok(rows, pos0, hr, hkr, D);
    return ds4_gpu_core_kv_store_tensor(c->k_cache, c->v_cache, kn, v, rows, hkr, D, cap, pos0, sliding) &&
           (!need_mask || ds4_gpu_core_window_mask_tensor(mask, rows, cap, sliding ? WINDOW : cap, pos0, n_keys)) &&
           ds4_gpu_core_attention_decode_rows_tensor(heads, qn, c->k_cache, c->v_cache, need_mask ? mask : NULL, rows,
                                                     pos0, n_keys, cap, hr, hkr, D) != 0;
}

static void check_block(bool sliding, uint32_t hkr) {
    const uint32_t cap = sliding ? RING : CTX, hr = hkr * (H / HK), qd = hr * D, kd = hkr * D;
    static const uint32_t ring_pos[] = {5, 253, RING - 3u, 9001};
    static const uint32_t ctx_pos[] = {0, 37, 4096, 5117, CTX - RMAX - 1u};
    const uint32_t *starts = sliding ? ring_pos : ctx_pos;
    const size_t n_starts = sliding ? sizeof(ring_pos) / sizeof(ring_pos[0]) : sizeof(ctx_pos) / sizeof(ctx_pos[0]);
    for (size_t s = 0; s < n_starts; s++) {
        FOR_ROWS(k) {
            const uint32_t rows = g_rows[k], pos0 = starts[s];
            session_cache a, b;
            cache_pair(&a, &b, cap);
            ds4_gpu_tensor *block_mask = poisoned((uint64_t)RMAX * CTX / 2u + 1u);
            float *qh = random_host((uint64_t)(RMAX + 1u) * qd, 1.0f), *kh = random_host((uint64_t)(RMAX + 1u) * kd, 1.0f);
            float *vh = random_host((uint64_t)(RMAX + 1u) * kd, 1.0f);
            ds4_gpu_tensor *qa = rows_then_poison(qh, rows, qd), *qb = rows_then_poison(qh, rows, qd);
            ds4_gpu_tensor *ka = rows_then_poison(kh, rows, kd), *kb = rows_then_poison(kh, rows, kd);
            ds4_gpu_tensor *v = rows_then_poison(vh, rows, kd);
            ds4_gpu_tensor *ha = poisoned((uint64_t)(RMAX + 1u) * qd), *hb = poisoned((uint64_t)(RMAX + 1u) * qd);
            ds4_gpu_tensor *hc = (!sliding && pos0 < 4096u) ? poisoned((uint64_t)(RMAX + 1u) * qd) : NULL;
            free(qh);
            free(kh);
            free(vh);
            begin();
            for (uint32_t r = 0; r < rows; r++) {
                ds4_gpu_tensor *qv = row_of(qa, r, qd), *kv = row_of(ka, r, kd), *vv = row_of(v, r, kd), *hv = row_of(ha, r, qd);
                if (!attend_row(&a, sliding, cap, pos0 + r, qv, kv, vv, hv, hr, hkr)) fail("a row's attention as decode");
                ds4_gpu_tensor *t[] = {qv, kv, vv, hv};
                for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) ds4_gpu_tensor_free(t[i]);
            }
            if (!attend_block(&b, block_mask, sliding, cap, pos0, rows, qb, kb, v, hb, hr, hkr, false))
                fail("the block's attention");
            if (hc && !attend_block(&b, block_mask, false, cap, pos0, rows, qb, kb, v, hc, hr, hkr, true))
                fail("the masked block's attention");
            end();
            char what[128];
            const char *kind = sliding ? "ring" : "linear cache";
            snprintf(what, sizeof(what), "the block's heads (%s, %u KV heads, from %u)", kind, hkr, pos0);
            same_rows(what, rows, ha, hb, qd);
            if (hc) {
                snprintf(what, sizeof(what), "the masked block's heads (%s, %u KV heads, from %u)", kind, hkr, pos0);
                same_rows(what, rows, ha, hc, qd);
            }
            snprintf(what, sizeof(what), "the block's rope of q (%s, from %u)", kind, pos0);
            same_words(what, rows, qa, qb, qd, rows, rows + 1u, true);
            snprintf(what, sizeof(what), "the block's rope of k (%s, from %u)", kind, pos0);
            same_words(what, rows, ka, kb, kd, rows, rows + 1u, true);
            const uint64_t cache_words = (uint64_t)HK * cap * D / 2u;
            snprintf(what, sizeof(what), "the block's K cache (%s, from %u)", kind, pos0);
            same_words(what, rows, a.k_cache, b.k_cache, cache_words, 1, 1, false);
            snprintf(what, sizeof(what), "the block's V cache (%s, from %u)", kind, pos0);
            same_words(what, rows, a.v_cache, b.v_cache, cache_words, 1, 1, false);
            ds4_gpu_tensor *t[] = {a.k_cache, a.v_cache, a.mask, b.k_cache, b.v_cache, b.mask, block_mask, qa, qb, ka, kb, v,
                                   ha, hb, hc};
            for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) if (t[i]) ds4_gpu_tensor_free(t[i]);
        }
    }
    char line[160];
    snprintf(line, sizeof(line), "a verify block's rope, K/V store, %s and attention in one dispatch each (%u KV heads)",
             sliding ? "window" : "causal mask", hkr);
    say(line);
}

static double now_s_q6k(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void check_q6k_opt_exact(uint64_t off, uint32_t in, uint32_t out) {
    const uint32_t rs[] = {1, 2, 3, 4, 8};
    float nan_value = NAN;
    uint32_t poison;
    memcpy(&poison, &nan_value, sizeof(poison));
    for (size_t k = 0; k < sizeof(rs) / sizeof(rs[0]); k++) {
        const uint32_t rows = rs[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * in, 1.0f);
        ds4_gpu_tensor *a = poisoned((uint64_t)(RMAX + 1u) * out);
        ds4_gpu_tensor *b = poisoned((uint64_t)(RMAX + 1u) * out);
        setenv("DS4_CORE_Q6K_OPT", "0", 1);
        if (!ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(a, g_map, g_map_bytes, off, in, out, x, rows, false))
            fail("q6k opt=0");
        setenv("DS4_CORE_Q6K_OPT", "1", 1);
        if (!ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(b, g_map, g_map_bytes, off, in, out, x, rows, false))
            fail("q6k opt=1");
        const uint64_t n = (uint64_t)(rows + 1u) * out;
        uint32_t *wa = words_of(a, n), *wb = words_of(b, n);
        for (uint64_t i = 0; i < n; i++) {
            const uint32_t r = (uint32_t)(i / out);
            if (r < rows) {
                float fa, fb;
                memcpy(&fa, &wa[i], 4);
                memcpy(&fb, &wb[i], 4);
                const float tol = 1e-4f * (1.0f + fabsf(fa));
                if (!isfinite(fa) || !isfinite(fb) || fabsf(fa - fb) > tol) {
                    fprintf(stderr, "FAIL DS4_CORE_Q6K_OPT=1 vs =0: rows=%u r=%u col=%llu ref=%g got=%g tol=%g\n",
                            rows, r, (unsigned long long)(i % out), fa, fb, tol);
                    exit(1);
                }
            } else if (wb[i] != poison) {
                fprintf(stderr, "FAIL DS4_CORE_Q6K_OPT=1 wrote past rows=%u at r=%u\n", rows, r);
                exit(1);
            }
        }
        free(wa);
        free(wb);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(a);
        ds4_gpu_tensor_free(b);
    }
    unsetenv("DS4_CORE_Q6K_OPT");
}

static void bench_q6k(uint64_t q6) {
    const struct { const char *name; uint32_t in, out; } sh[] = {
        {"q/attn_out 8192->8192", 8192, 8192},
        {"lat_up     4096->8192", 4096, 8192},
        {"lat_down   8192->4096", 8192, 4096},
        {"head      8192->202048", 8192, 202048},
    };
    const uint32_t rs[] = {1, 2, 3, 4, 8};
    for (size_t s = 0; s < sizeof(sh) / sizeof(sh[0]); s++) {
        for (size_t ri = 0; ri < sizeof(rs) / sizeof(rs[0]); ri++) {
            const uint32_t rows = rs[ri];
            if (sh[s].out > 16384u && rows > 4u) continue;
            ds4_gpu_tensor *x = random_rows((uint64_t)rows * sh[s].in, 1.0f);
            ds4_gpu_tensor *o = poisoned((uint64_t)rows * sh[s].out);
            double best[2] = {1e9, 1e9};
            for (int r = 0; r < 4; r++) {
                const int on = (r == 1 || r == 2);
                setenv("DS4_CORE_Q6K_OPT", on ? "1" : "0", 1);
                for (int w = 0; w < 3; w++)
                    if (!ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(o, g_map, g_map_bytes, q6, sh[s].in, sh[s].out, x, rows, false))
                        fail("q6k bench warmup");
                const int iters = sh[s].out > 16384u ? 5 : 20;
                begin();
                const double t0 = now_s_q6k();
                for (int i = 0; i < iters; i++)
                    if (!ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(o, g_map, g_map_bytes, q6, sh[s].in, sh[s].out, x, rows, false))
                        fail("q6k bench");
                end();
                const double dt = (now_s_q6k() - t0) / iters;
                if (dt < best[on]) best[on] = dt;
            }
            const double bytes = (double)sh[s].out * (sh[s].in / 256u) * 210.0;
            printf("q6k %-22s rows=%u off=%7.1f us (%5.1f GB/s) on=%7.1f us (%5.1f GB/s) ratio=%.3fx\n",
                   sh[s].name, rows, best[0] * 1e6, bytes / best[0] / 1e9,
                   best[1] * 1e6, bytes / best[1] / 1e9, best[0] / best[1]);
            ds4_gpu_tensor_free(x);
            ds4_gpu_tensor_free(o);
        }
    }
    unsetenv("DS4_CORE_Q6K_OPT");
}

enum {
    MINI_BATCH = 16, MINI_CTX = 48, MINI_WINDOW = 16, MINI_LAYERS = 2,
    MINI_E = 256, MINI_H = 8, MINI_HK = 2, MINI_F = 256, MINI_NE = 16, MINI_K = 4, MINI_V = 128,
    MINI_MODEL_BYTES = 8 << 20,
};

static void mini_model_shape(void) {
    static const struct {
        const char *key;
        uint32_t type;
        union { uint32_t u; float f; uint8_t bytes[14]; } value;
    } values[] = {
        {"muse-spark.block_count", GGUF_VALUE_UINT32, {.u = MINI_LAYERS}},
        {"muse-spark.embedding_length", GGUF_VALUE_UINT32, {.u = MINI_E}},
        {"muse-spark.attention.head_count", GGUF_VALUE_UINT32, {.u = MINI_H}},
        {"muse-spark.attention.head_count_kv", GGUF_VALUE_UINT32, {.u = MINI_HK}},
        {"muse-spark.attention.key_length", GGUF_VALUE_UINT32, {.u = D}},
        {"muse-spark.attention.value_length", GGUF_VALUE_UINT32, {.u = D}},
        {"muse-spark.attention.sliding_window", GGUF_VALUE_UINT32, {.u = MINI_WINDOW}},
        {"muse-spark.expert_count", GGUF_VALUE_UINT32, {.u = MINI_NE}},
        {"muse-spark.expert_used_count", GGUF_VALUE_UINT32, {.u = MINI_K}},
        {"muse-spark.expert_feed_forward_length", GGUF_VALUE_UINT32, {.u = MINI_F}},
        {"muse-spark.moe_latent_size", GGUF_VALUE_UINT32, {.u = MINI_F}},
        {"muse-spark.attention.layer_norm_rms_epsilon", GGUF_VALUE_FLOAT32, {.f = 1e-5f}},
        {"muse-spark.post_norm_epsilon", GGUF_VALUE_FLOAT32, {.f = 1e-8f}},
        {"muse-spark.expert_weights_scale", GGUF_VALUE_FLOAT32, {.f = 1.0f}},
        {"muse-spark.logit_scale", GGUF_VALUE_FLOAT32, {.f = 0.17677669f}},
        {"muse-spark.final_logit_softcapping", GGUF_VALUE_FLOAT32, {.f = 20.0f}},
        {"muse-spark.rope.freq_base_swa", GGUF_VALUE_FLOAT32, {.f = 500000.0f}},
        {"muse-spark.expert_gating_func", GGUF_VALUE_UINT32, {.u = 2}},
        {"muse-spark.expert_weights_norm", GGUF_VALUE_BOOL, {.bytes = {1}}},
        {"tokenizer.ggml.tokens", GGUF_VALUE_ARRAY, {.bytes = {[0] = GGUF_VALUE_STRING, [4] = MINI_V}}},
        {"muse-spark.attention.sliding_window_pattern", GGUF_VALUE_ARRAY,
         {.bytes = {[0] = GGUF_VALUE_BOOL, [4] = MINI_LAYERS, [12] = 1}}},
    };
    ds4_kv kv[sizeof(values) / sizeof(values[0])];
    const uint8_t *map = (const uint8_t *)values;
    for (size_t i = 0; i < sizeof(kv) / sizeof(kv[0]); i++)
        kv[i] = (ds4_kv){.key = {values[i].key, strlen(values[i].key)}, .type = values[i].type,
                         .value_pos = (const uint8_t *)&values[i].value - map};
    ds4_model metadata = {.map = map, .size = sizeof(values), .kv = kv, .n_kv = sizeof(kv) / sizeof(kv[0])};
    ds4_family_muse.load.validate_config(&metadata);
    g_ds4_family = &ds4_family_muse;
}

static ds4_tensor mini_tensor(const char *name, uint32_t type, uint32_t in, uint32_t out, uint32_t experts) {
    const uint32_t ndim = experts ? 3u : out ? 2u : 1u;
    const uint64_t rows = (out ? out : 1u) * (experts ? experts : 1u), elems = rows * in;
    float lo = 0.5f, hi = 1.5f;
    if (strstr(name, "resid_alpha")) hi = 1.0f;
    if (strstr(name, "resid_beta")) { lo = 0.1f; hi = 0.5f; }
    if (strstr(name, "gate_inp")) { lo = -0.08f; hi = 0.08f; }
    if (strstr(name, "exp_probs_b")) { lo = -0.3f; hi = 0.3f; }
    const uint64_t bytes = type == DS4_TENSOR_F32 ? elems * sizeof(float) : matrix_bytes(type, rows, in);
    const uint64_t off = type == DS4_TENSOR_F32 ? region_f32(elems, lo, hi) : region(type, bytes);
    return (ds4_tensor){.name = {name, strlen(name)}, .ndim = ndim, .dim = {in, out, experts}, .type = type,
                        .abs_offset = off, .rel_offset = off, .elements = elems, .bytes = bytes};
}

static void mini_require(int rc, const char *what, int member, const char *err) {
    if (rc == 0) return;
    fprintf(stderr, "FAIL production Muse %s (%d, rc %d): %s\n", what, member, rc, err);
    exit(1);
}

static char *mini_payload(ds4_session *s, size_t *len, int member) {
    char *bytes = NULL, err[256] = "";
    FILE *fp = open_memstream(&bytes, len);
    if (!fp) fail("Muse payload stream");
    mini_require(ds4_session_save_payload(s, fp, err, sizeof(err)), "save payload", member, err);
    if (fclose(fp) != 0 || *len == 0 || *len != ds4_session_payload_bytes(s)) fail("Muse payload size");
    return bytes;
}

static void check_production_rows(void) {
    static const struct { const char *name; uint32_t type, in, out, experts; } layer[] = {
        {"attn_norm.weight", DS4_TENSOR_F32, MINI_E, 0, 0},
        {"attn_q.weight", T_Q6_K, MINI_E, MINI_H * D, 0},
        {"attn_k.weight", T_Q8_0, MINI_E, MINI_HK * D, 0},
        {"attn_v.weight", T_Q8_0, MINI_E, MINI_HK * D, 0},
        {"attn_gate.weight", T_Q8_0, MINI_E, MINI_H * D, 0},
        {"attn_output.weight", T_Q8_0, MINI_H * D, MINI_E, 0},
        {"attn_q_norm.weight", DS4_TENSOR_F32, D, 0, 0},
        {"attn_k_norm.weight", DS4_TENSOR_F32, D, 0, 0},
        {"attn_resid_alpha.weight", DS4_TENSOR_F32, MINI_E, 0, 0},
        {"attn_resid_beta.weight", DS4_TENSOR_F32, MINI_E, 0, 0},
        {"ffn_norm.weight", DS4_TENSOR_F32, MINI_E, 0, 0},
        {"ffn_gate_inp.weight", DS4_TENSOR_F32, MINI_E, MINI_NE, 0},
        {"exp_probs_b.bias", DS4_TENSOR_F32, MINI_NE, 0, 0},
        {"ffn_latent_down.weight", T_Q8_0, MINI_E, MINI_F, 0},
        {"ffn_pre_exp_norm.weight", DS4_TENSOR_F32, MINI_F, 0, 0},
        {"ffn_gate_exps.weight", T_IQ2_XXS, MINI_F, MINI_F, MINI_NE},
        {"ffn_up_exps.weight", T_IQ2_XXS, MINI_F, MINI_F, MINI_NE},
        {"ffn_down_exps.weight", T_IQ2_XXS, MINI_F, MINI_F, MINI_NE},
        {"ffn_post_exp_norm.weight", DS4_TENSOR_F32, MINI_F, 0, 0},
        {"ffn_latent_up.weight", T_Q8_0, MINI_F, MINI_E, 0},
        {"post_ffw_norm.weight", DS4_TENSOR_F32, MINI_E, 0, 0},
        {"ffn_resid_alpha.weight", DS4_TENSOR_F32, MINI_E, 0, 0},
        {"ffn_resid_beta.weight", DS4_TENSOR_F32, MINI_E, 0, 0},
    };
    enum { LAYER_TENSORS = sizeof(layer) / sizeof(layer[0]) };
    ds4_tensor tensors[3 + MINI_LAYERS * LAYER_TENSORS];
    char names[MINI_LAYERS * LAYER_TENSORS][64];
    const ds4_shape saved_shape = g_ds4_shape;
    const ds4_family_ops *saved_family = g_ds4_family;
    mini_model_shape();
    tensors[0] = mini_tensor("token_embd.weight", T_Q8_0, MINI_E, MINI_V, 0);
    tensors[1] = mini_tensor("output.weight", T_Q8_0, MINI_E, MINI_V, 0);
    tensors[2] = mini_tensor("output_norm.weight", DS4_TENSOR_F32, MINI_E, 0, 0);
    for (unsigned il = 0; il < MINI_LAYERS; il++)
        for (unsigned j = 0; j < LAYER_TENSORS; j++) {
            const unsigned k = il * LAYER_TENSORS + j;
            snprintf(names[k], sizeof(names[k]), "blk.%u.%s", il, layer[j].name);
            tensors[3 + k] = mini_tensor(names[k], layer[j].type, layer[j].in, layer[j].out, layer[j].experts);
        }
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) fail("Muse engine allocation");
    e->model = (ds4_model){.map = g_map, .size = g_map_bytes, .tensors = tensors,
                           .n_tensors = sizeof(tensors) / sizeof(tensors[0])};
    e->weights.token_embd = &tensors[0];
    e->weights.bound_layer_end = MINI_LAYERS - 1u;
    g_ds4_family->weights.bind_output(&e->weights, &e->model, true, false);
    for (uint32_t il = 0; il < MINI_LAYERS; il++) g_ds4_family->weights.bind_layer(&e->weights.layer[il], &e->model, il);
    g_ds4_family->weights.validate_layout(&e->weights, 0, MINI_LAYERS - 1u, true, true);
    e->backend = DS4_BACKEND_METAL;
    e->metal_ready = true;
    e->vision_kind = DS4_VISION_MUSE;
    e->vision_ready = true;
    e->vision_image_token = MINI_V - 1;
    if (setenv("DS4_METAL_MUSE_BATCH_ROWS", "1", 1) != 0) fail("enable Muse native rows");
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) fail("miniature Muse GPU model map");

    ds4_session *alone[MINI_BATCH] = {0}, *batched[MINI_BATCH] = {0};
    for (int i = 0; i < MINI_BATCH; i++)
        mini_require(ds4_session_create(&alone[i], e, MINI_CTX), "scalar session", i, "");
    if (e->session_workspace || e->session_workspace_users) fail("Muse solo controls borrowed workspace");
    e->share_session_prefill_workspace = true;
    for (int i = 0; i < MINI_BATCH; i++)
        mini_require(ds4_session_create(&batched[i], e, MINI_CTX), "batch session", i, "");
    const struct ds4_muse_graph *const shared = e->session_workspace;
    if (!shared || e->session_workspace_users != MINI_BATCH) fail("Muse batch members did not borrow one workspace");

    static const int positions[MINI_BATCH] = {1, 31, 2, 33, 9, 30, 7, 35, 22, 4, 32, 12, 5, 29, 37, 18};
    char err[256] = "";
    for (int i = 0; i < MINI_BATCH; i++) {
        int tokens[MINI_CTX];
        for (int p = 0; p < positions[i]; p++) tokens[p] = 1 + (19 * i + 7 * p) % (MINI_V - 2);
        const ds4_tokens prompt = {.v = tokens, .len = positions[i], .cap = MINI_CTX};
        const bool has_image = i == 6 || i == 14;
        ds4_vision_span image = {.token_start = 2, .embedding = {.token_count = 1}};
        if (has_image) {
            tokens[image.token_start] = e->vision_image_token;
            image.embedding.data = random_host(MINI_E, 1.0f);
            image.embedding.fingerprint[0] = (uint8_t)i;
        }
        mini_require(ds4_session_sync_multimodal(alone[i], &prompt, &image, has_image, err, sizeof(err)), "scalar prefill", i, err);
        mini_require(ds4_session_sync_multimodal(batched[i], &prompt, &image, has_image, err, sizeof(err)), "batch prefill", i, err);
        free(image.embedding.data);
    }

    static const int widths[] = {8, 9, MINI_BATCH, MINI_BATCH};
    for (int step = 0; step < (int)(sizeof(widths) / sizeof(widths[0])); step++) {
        const int width = widths[step];
        ds4_decode_item items[MINI_BATCH];
        int members[MINI_BATCH];
        for (int r = 0; r < width; r++) {
            const int i = (7 * r + 6 * step) % MINI_BATCH, token = 1 + i + MINI_BATCH * step;
            items[r] = (ds4_decode_item){batched[i], token};
            members[r] = i;
            for (int v = 0; v < MINI_V; v++) batched[i]->logits[v] = NAN;
            mini_require(ds4_session_eval(alone[i], token, err, sizeof(err)), "scalar decode", i, err);
        }
        unsigned native_rows = 0;
        mini_require(ds4_sessions_eval_batch_report(items, width, true, &native_rows, err, sizeof(err)), "native decode", width, err);
        if (native_rows != (unsigned)width) fail("Muse batch did not report every row native");

        float logits[MINI_BATCH][MINI_V];
        for (int i = 0; i < MINI_BATCH; i++) {
            float got[MINI_V];
            if (ds4_session_copy_logits(alone[i], logits[i], MINI_V) != MINI_V ||
                ds4_session_copy_logits(batched[i], got, MINI_V) != MINI_V) fail("Muse production logits read");
            for (int v = 0; v < MINI_V; v++)
                if (!isfinite(logits[i][v]) || memcmp(&logits[i][v], &got[v], sizeof(float)) != 0) {
                    fprintf(stderr, "FAIL production Muse %d rows, step %d member %d logit %d: %a vs %a\n",
                            width, step, i, v, (double)got[v], (double)logits[i][v]);
                    exit(1);
                }
            const ds4_tokens *want = ds4_session_tokens(alone[i]), *have = ds4_session_tokens(batched[i]);
            if (!ds4_session_checkpoint_valid(batched[i]) || ds4_session_pos(batched[i]) != ds4_session_pos(alone[i]) ||
                have->len != want->len || memcmp(want->v, have->v, (size_t)want->len * sizeof(int)) != 0)
                fail("Muse production batch checkpoint tokens/position");
            const bool has_image = i == 6 || i == 14;
            if (ds4_session_vision_identity_count(batched[i]) != (size_t)has_image)
                fail("Muse production batch image identity count");
            if (has_image) {
                ds4_vision_identity id;
                uint8_t fingerprint[32] = {(uint8_t)i};
                if (!ds4_session_vision_identity_at(batched[i], 0, &id) || id.token_start != 2 || id.token_count != 1 ||
                    memcmp(id.fingerprint, fingerprint, sizeof(fingerprint)) != 0) fail("Muse production batch image identity");
            }
            size_t want_len = 0, have_len = 0;
            char *want_payload = mini_payload(alone[i], &want_len, i), *have_payload = mini_payload(batched[i], &have_len, i);
            if (want_len != have_len || memcmp(want_payload, have_payload, want_len) != 0) {
                fprintf(stderr, "FAIL production Muse %d rows, step %d member %d: checkpoint payload differs\n", width, step, i);
                exit(1);
            }
            free(want_payload);
            free(have_payload);
        }
        for (int r = 0; r < width; r++)
            for (int j = 0; j < r; j++)
                if (memcmp(logits[members[r]], logits[members[j]], sizeof(logits[0])) == 0)
                    fail("Muse production batch fixture has indistinguishable member logits");
    }
    for (int i = 0; i < MINI_BATCH; i++) ds4_session_free(alone[i]);
    if (e->session_workspace != shared || e->session_workspace_users != MINI_BATCH)
        fail("Muse solo controls released shared workspace");
    for (int i = 0; i < MINI_BATCH; i++) ds4_session_free(batched[i]);
    if (e->session_workspace_users != 0) fail("Muse batch workspace still borrowed");
    ds4_engine_session_workspace_free(e);
    free(e);
    g_ds4_shape = saved_shape;
    g_ds4_family = saved_family;
    fprintf(stderr, "Muse native session rows: 8, 9 and reordered 16 match scalar logits and checkpoints\n");
}

int main(int argc, char **argv) {
    const uint64_t saved_rng = g_rng;
    g_map_bytes = MINI_MODEL_BYTES;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) fail("miniature Muse weight arena mmap");
    uint8_t *mini_map = g_map;
    if (!(argc > 1 && strcmp(argv[1], "--bench-q6k") == 0)) check_production_rows();
    g_map_used = 0;
    g_rng = saved_rng;
    const uint64_t q8_head = matrix_bytes(T_Q8_0, V, E), q6_head = matrix_bytes(T_Q6_K, V, E);
    const uint64_t iq2_experts = matrix_bytes(T_IQ2_XXS, (uint64_t)NE * FF, LAT);
    const uint32_t small[] = {T_Q2_K, T_Q4_K, T_MXFP4};
    uint64_t total = q8_head + q6_head + iq2_experts + (uint64_t)E * NE * sizeof(float) + ((uint64_t)64 << 20);
    for (size_t i = 0; i < sizeof(small) / sizeof(small[0]); i++)
        total += matrix_bytes(small[i], (uint64_t)NE_SMALL * FF, LAT) + 16384u;
    g_map_bytes = (total + 16383u) & ~16383ull;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) fail("weight arena mmap");
    const uint64_t q8 = region(T_Q8_0, q8_head), q6 = region(T_Q6_K, q6_head);
    const uint64_t iq2 = region(T_IQ2_XXS, iq2_experts);
    uint64_t small_off[sizeof(small) / sizeof(small[0])];
    for (size_t i = 0; i < sizeof(small) / sizeof(small[0]); i++)
        small_off[i] = region(small[i], matrix_bytes(small[i], (uint64_t)NE_SMALL * FF, LAT));
    const uint64_t norm_e = region_f32(E, 0.5f, 1.5f), norm_d = region_f32(D, 0.5f, 1.5f);
    const uint64_t norm_lat = region_f32(LAT, 0.5f, 1.5f), alpha = region_f32(E, 0.5f, 1.0f);
    const uint64_t beta = region_f32(E, 0.1f, 0.5f), bias = region_f32(NE, -0.3f, 0.3f);
    const uint64_t router_bf16 = region_narrow_source(true), router_e4m3 = region_narrow_source(false);
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) fail("GPU init");
    if (argc > 1 && strcmp(argv[1], "--bench-q6k") == 0) {
        check_q6k_opt_exact(q6, E, QD);
        check_q6k_opt_exact(q6, LAT, E);
        bench_q6k(q6);
        return 0;
    }

    const uint64_t q8_e = matrix_bytes(T_Q8_0, 1, E), q6_e = matrix_bytes(T_Q6_K, 1, E);
    check_q6k_opt_exact(q6 + 17u * q6_e, E, QD);
    check_q6k_opt_exact(q6 + 50000u * q6_e, LAT, E);
    check_dense("q", T_Q6_K, q6 + 17u * q6_e, E, QD);
    check_dense("attention output", T_Q6_K, q6 + 9001u * q6_e, QD, E);
    check_dense("latent down", T_Q6_K, q6 + 3u * q6_e, E, LAT);
    check_dense("latent up", T_Q6_K, q6 + 50000u * q6_e, LAT, E);
    check_dense("output head", T_Q6_K, q6, E, V);
    check_dense("q or gate", T_Q8_0, q8 + 5u * q8_e, E, QD);
    check_dense("k or v", T_Q8_0, q8 + 70000u * q8_e, E, KD);
    check_dense("attention output", T_Q8_0, q8 + 1234u * q8_e, QD, E);
    check_dense("latent down", T_Q8_0, q8 + 99u * q8_e, E, LAT);
    check_dense("latent up", T_Q8_0, q8 + 40000u * q8_e, LAT, E);
    check_dense("output head", T_Q8_0, q8, E, V);
    check_join(T_Q6_K, q6 + 200u * q6_e, q8 + 300u * q8_e, q8 + 2000u * q8_e, q8 + 5000u * q8_e, QD, KD);
    check_join(T_Q8_0, q8 + 20000u * q8_e, q8 + 300u * q8_e, q8 + 2000u * q8_e, q8 + 5000u * q8_e, QD, KD);
    check_join(T_Q6_K, q6 + 200u * q6_e, q8 + 300u * q8_e, q8 + 2000u * q8_e, q8 + 5000u * q8_e, QD / 2u, KD / 2u);
    check_join(T_Q6_K, q6 + 200u * q6_e, q8 + 300u * q8_e, q8 + 2000u * q8_e, q8 + 5000u * q8_e, 6u * (H / HK) * D, 6u * D);
    check_join(T_Q6_K, q6 + 200u * q6_e, q8 + 300u * q8_e, q8 + 2000u * q8_e, q8 + 5000u * q8_e, 5u * (H / HK) * D, 5u * D);
    check_join(T_Q8_0, q8 + 20000u * q8_e, q8 + 300u * q8_e, q8 + 2000u * q8_e, q8 + 5000u * q8_e, QD / 2u, KD / 2u);
    check_weight_norm("the attention, FFN and output norms (8192)", norm_e, E, 1);
    check_weight_norm("the q norm (128 heads of 64)", norm_d, D, H);
    check_weight_norm("the k norm (16 heads of 64)", norm_d, D, HK);
    check_weight_norm("the pre-expert norm (4096)", norm_lat, LAT, 1);
    check_plain_norm();
    check_head_gate();
    check_residual(true, UINT64_MAX, alpha, beta, norm_e);
    check_residual(true, norm_e, alpha, beta, norm_e);
    check_residual(false, norm_e, alpha, beta, 0);
    check_narrow("the narrowed router, BF16", router_bf16, true);
    check_narrow("the narrowed router, E4M3 blocks", router_e4m3, false);
    check_f32_router(region_f32((uint64_t)E * NE, -0.08f, 0.08f));
    check_router(bias);
    check_experts(T_IQ2_XXS, NE, iq2, iq2, iq2, true);
    const uint64_t q8_m = matrix_bytes(T_Q8_0, (uint64_t)NE_SMALL * FF, LAT);
    check_experts(T_Q8_0, NE_SMALL, q8, q8 + q8_m, q8 + 2u * q8_m, true);
    for (size_t i = 0; i < sizeof(small) / sizeof(small[0]); i++)
        check_experts(small[i], NE_SMALL, small_off[i], small_off[i], small_off[i], small[i] != T_Q4_K);
    check_combine(norm_lat, false);
    check_combine(norm_lat, true);
    check_softcap();
    check_embed(T_Q8_0, q8, V);
    check_embed(T_Q4_K, small_off[1], (uint32_t)(matrix_bytes(T_Q4_K, (uint64_t)NE_SMALL * FF, LAT) / matrix_bytes(T_Q4_K, 1, E)));
    check_tapes(true);
    check_tapes(false);
    const uint32_t kv_heads[] = {HK, HK / 2u, 5u};
    for (size_t i = 0; i < sizeof(kv_heads) / sizeof(kv_heads[0]); i++) {
        check_block(true, kv_heads[i]);
        check_block(false, kv_heads[i]);
    }
    ds4_gpu_cleanup();
    if (munmap(g_map, g_map_bytes) != 0) fail("Muse weight arena munmap");
    if (munmap(mini_map, MINI_MODEL_BYTES) != 0) fail("miniature Muse weight arena munmap");
    fprintf(stderr, "Muse session rows: PASS\n");
    return 0;
}
