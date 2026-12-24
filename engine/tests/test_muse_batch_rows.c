#define _DARWIN_C_SOURCE
#include <arpa/inet.h>
#include <math.h>
#include <netinet/in.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "ds4_internal.h"
#include "ds4_tp.h"
#include "models/muse/ds4_muse_gpu.h"

extern bool ds4_muse_test_attn_part_ready_contract(void);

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

static uint64_t region_bf16(uint64_t n, float lo, float hi) {
    const uint64_t off = (g_map_used + 255u) & ~255ull;
    if (off + n * sizeof(uint16_t) > g_map_bytes) fail("weight arena too small");
    uint16_t *w = (uint16_t *)(g_map + off);
    for (uint64_t i = 0; i < n; i++) {
        const float v = lo + (hi - lo) * (0.5f * rndf() + 0.5f);
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        w[i] = (uint16_t)(bits >> 16);
    }
    g_map_used = off + n * sizeof(uint16_t);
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

static void check_kslice(const char *what, uint32_t type, uint64_t off, uint32_t full_in, uint32_t k_off, uint32_t k_cnt,
                         uint32_t out) {
    FOR_ROWS(k) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * k_cnt, 1.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * out), *batched = poisoned((uint64_t)(RMAX + 1u) * out);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, k_cnt), *ov = row_of(alone, r, out);
            if (!ds4_gpu_matmul_quant_kslice_rows_tensor(ov, g_map, g_map_bytes, off, type, full_in, k_off, k_cnt,
                                                         out, xv, 1))
                fail("one-row kslice");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        bool ok = true;
        if (rows == 1u) {
            ok = ds4_gpu_matmul_quant_kslice_rows_tensor(batched, g_map, g_map_bytes, off, type, full_in, k_off, k_cnt,
                                                         out, x, 1) != 0;
        } else if (type == T_Q8_0) {
            ok = ds4_gpu_matmul_q8_0_kslice_tok_tensor(batched, g_map, g_map_bytes, off, full_in, k_off, k_cnt, out,
                                                       x, 0, k_cnt, rows) != 0;
        } else {
            for (uint32_t done = 0; ok && done < rows;) {
                const uint32_t rem = rows - done;
                const uint32_t c = rem <= 4u ? rem : rem <= 8u ? (rem + 1u) / 2u : 4u;
                ds4_gpu_tensor *pv = done == 0u && c == rows ? batched
                    : ds4_gpu_tensor_view(batched, (uint64_t)done * out * sizeof(float), (uint64_t)c * out * sizeof(float));
                ds4_gpu_tensor *xv = done == 0u && c == rows ? x
                    : ds4_gpu_tensor_view(x, (uint64_t)done * k_cnt * sizeof(float), (uint64_t)c * k_cnt * sizeof(float));
                ok = pv && xv && ds4_gpu_matmul_quant_kslice_rows_tensor(pv, g_map, g_map_bytes, off, type, full_in,
                                                                         k_off, k_cnt, out, xv, c) != 0;
                if (pv != batched) ds4_gpu_tensor_free(pv);
                if (xv != x) ds4_gpu_tensor_free(xv);
                done += c;
            }
        }
        if (!ok) fail("batched kslice");
        end();
        same_rows(what, rows, alone, batched, out);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    char line[180];
    snprintf(line, sizeof(line), "%s (%s, %u[%u:+%u] -> %u)", what, type == T_Q8_0 ? "Q8_0" : "Q6_K", full_in, k_off,
             k_cnt, out);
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
    static const uint32_t extra[] = {9, 12, 16};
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
    for (size_t k = 0; k < sizeof(extra) / sizeof(extra[0]); k++) {
        const uint32_t rows = extra[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(rows + 1u) * E, 2.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(rows + 1u) * NE);
        ds4_gpu_tensor *batched = poisoned((uint64_t)(rows + 1u) * NE);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, E), *ov = row_of(alone, r, NE);
            if (!ds4_gpu_matmul_f32_tensor(ov, g_map, g_map_bytes, off, E, NE, xv, 1)) fail("one-row F32 router 16");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        for (uint32_t done = 0u; done < rows;) {
            const uint32_t rem = rows - done;
            const uint32_t c = rem <= 8u ? rem : rem <= 16u ? (rem + 1u) / 2u : 8u;
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)done * E * sizeof(float),
                                                     (uint64_t)c * E * sizeof(float));
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(batched, (uint64_t)done * NE * sizeof(float),
                                                     (uint64_t)c * NE * sizeof(float));
            if (!xv || !ov || !ds4_gpu_matmul_f32_rows_exact_tensor(ov, g_map, g_map_bytes, off, E, NE, xv, c))
                fail("chunked F32 router rows 9..16");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
            done += c;
        }
        end();
        same_rows("the chunked F32 router 9..16", rows, alone, batched, NE);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    fprintf(stderr, "Muse session rows: the F32 router (8192 -> 256, no narrowed copy) equals one row at 2..%u and chunked 9, 12, 16\n", (unsigned)RMAX);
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
    MINI_TP_E = 512, MINI_TP_H = 8, MINI_TP_HK = 4, MINI_TP_F = 256,
    MINI_MODEL_BYTES = 16 << 20,
};

static void mini_model_shape_for(uint32_t embd, uint32_t n_head, uint32_t n_head_kv, uint32_t ff) {
    struct {
        const char *key;
        uint32_t type;
        union { uint32_t u; float f; uint8_t bytes[14]; } value;
    } values[] = {
        {"muse-spark.block_count", GGUF_VALUE_UINT32, {.u = MINI_LAYERS}},
        {"muse-spark.embedding_length", GGUF_VALUE_UINT32, {.u = embd}},
        {"muse-spark.attention.head_count", GGUF_VALUE_UINT32, {.u = n_head}},
        {"muse-spark.attention.head_count_kv", GGUF_VALUE_UINT32, {.u = n_head_kv}},
        {"muse-spark.attention.key_length", GGUF_VALUE_UINT32, {.u = D}},
        {"muse-spark.attention.value_length", GGUF_VALUE_UINT32, {.u = D}},
        {"muse-spark.attention.sliding_window", GGUF_VALUE_UINT32, {.u = MINI_WINDOW}},
        {"muse-spark.expert_count", GGUF_VALUE_UINT32, {.u = MINI_NE}},
        {"muse-spark.expert_used_count", GGUF_VALUE_UINT32, {.u = MINI_K}},
        {"muse-spark.expert_feed_forward_length", GGUF_VALUE_UINT32, {.u = ff}},
        {"muse-spark.moe_latent_size", GGUF_VALUE_UINT32, {.u = ff}},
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

static void mini_model_shape(void) {
    mini_model_shape_for(MINI_E, MINI_H, MINI_HK, MINI_F);
}

static ds4_tensor mini_tensor(const char *name, uint32_t type, uint32_t in, uint32_t out, uint32_t experts) {
    const uint32_t ndim = experts ? 3u : out ? 2u : 1u;
    const uint64_t rows = (out ? out : 1u) * (experts ? experts : 1u), elems = rows * in;
    float lo = 0.5f, hi = 1.5f;
    if (strstr(name, "resid_alpha")) hi = 1.0f;
    if (strstr(name, "resid_beta")) { lo = 0.1f; hi = 0.5f; }
    if (strstr(name, "gate_inp")) { lo = -0.08f; hi = 0.08f; }
    if (strstr(name, "exp_probs_b")) { lo = -0.3f; hi = 0.3f; }
    const uint64_t bytes = type == DS4_TENSOR_F32 ? elems * sizeof(float)
        : type == DS4_TENSOR_BF16 ? elems * sizeof(uint16_t)
        : matrix_bytes(type, rows, in);
    const uint64_t off = type == DS4_TENSOR_F32 ? region_f32(elems, lo, hi)
        : type == DS4_TENSOR_BF16 ? region_bf16(elems, -0.05f, 0.05f)
        : region(type, bytes);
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

static void mini_logits_check(const char *what, int step, int member, const float *want, const float *have,
                              uint32_t n, bool exact) {
    float max_err = 0.0f;
    for (uint32_t v = 0; v < n; v++) {
        if (!isfinite(want[v]) || !isfinite(have[v])) {
            fprintf(stderr, "FAIL %s step %d member %d logit %u: non-finite %a vs %a\n",
                    what, step, member, v, (double)have[v], (double)want[v]);
            exit(1);
        }
        if (exact) {
            if (memcmp(&want[v], &have[v], sizeof(float)) != 0) {
                fprintf(stderr, "FAIL %s step %d member %d logit %u: %a vs %a\n",
                        what, step, member, v, (double)have[v], (double)want[v]);
                exit(1);
            }
        } else {
            const float err = fabsf(have[v] - want[v]);
            const float tol = 2e-3f * (1.0f + fabsf(want[v]));
            if (err > max_err) max_err = err;
            if (err > tol) {
                fprintf(stderr, "FAIL %s step %d member %d logit %u: %a vs %a (err=%g tol=%g)\n",
                        what, step, member, v, (double)have[v], (double)want[v], (double)err, (double)tol);
                exit(1);
            }
        }
    }
    if (!exact && sample_argmax(have, n) != sample_argmax(want, n)) {
        fprintf(stderr, "FAIL %s step %d member %d argmax: %d vs %d (max_err=%g)\n",
                what, step, member, sample_argmax(have, n), sample_argmax(want, n), (double)max_err);
        exit(1);
    }
}

static void check_production_rows(bool fuse) {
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
    e->vocab.n_vocab = MINI_V;
    e->vocab.eos_id = -1;
    e->vocab.endoftext_id = -1;
    e->vocab.system_id = -1;
    e->vocab.user_id = -1;
    e->vocab.assistant_id = -1;
    e->vocab.observation_id = -1;
    e->vocab.think_start_id = -1;
    e->vocab.think_end_id = -1;
    e->vision_kind = DS4_VISION_MUSE;
    e->vision_ready = true;
    e->vision_image_token = MINI_V - 1;
    if (setenv("DS4_METAL_MUSE_BATCH_ROWS", "1", 1) != 0) fail("enable Muse native rows");
    if (!fuse) setenv("DS4_MUSE_BATCH_ATTN_FUSE", "0", 1);
    else unsetenv("DS4_MUSE_BATCH_ATTN_FUSE");
    unsetenv("DS4_MUSE_BATCH_ATTN_FUSE_MAX_K");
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
            mini_logits_check(fuse ? "production Muse fused" : "production Muse exact", step, i,
                              logits[i], got, MINI_V, !fuse);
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
            if (want_len != have_len || (!fuse && memcmp(want_payload, have_payload, want_len) != 0)) {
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
    {
        static const struct { const char *name, *val; } exact_sw[] = {
            {"DS4_MUSE_Q6K_BATCH_ROWS", "0"}, {"DS4_MUSE_JOIN_QKVG_ROWS", "0"},
        };
        static const struct { const char *name, *val; } fused_sw[] = {
            {"DS4_MUSE_BATCH_ATTN_FUSE_MAX_K", "16"}, {"DS4_MUSE_BATCH_ATTN_FUSE_MAX_K", "0"},
            {"DS4_MUSE_BATCH_ATTN_FUSE", "0"},
        };
        const size_t n_sw = fuse ? sizeof(fused_sw) / sizeof(fused_sw[0]) : sizeof(exact_sw) / sizeof(exact_sw[0]);
        for (size_t si = 0; si < n_sw; si++) {
            const char *sw_name = fuse ? fused_sw[si].name : exact_sw[si].name;
            const char *sw_val = fuse ? fused_sw[si].val : exact_sw[si].val;
            setenv(sw_name, sw_val, 1);
            ds4_decode_item items[6];
            for (int r = 0; r < 6; r++) {
                const int tok = 2 + ((int)si * 17 + 11 * r) % (MINI_V - 3);
                items[r] = (ds4_decode_item){batched[r], tok};
                mini_require(ds4_session_eval(alone[r], tok, err, sizeof(err)), sw_name, r, err);
            }
            unsigned native_rows = 0;
            mini_require(ds4_sessions_eval_batch_report(items, 6, true, &native_rows, err, sizeof(err)),
                         sw_name, 6, err);
            unsetenv(sw_name);
            if (!fuse) setenv("DS4_MUSE_BATCH_ATTN_FUSE", "0", 1);
            if (native_rows != 6u) fail("Muse rollback switch did not run native batch");
            for (int r = 0; r < 6; r++) {
                float want_l[MINI_V], have_l[MINI_V];
                if (ds4_session_copy_logits(alone[r], want_l, MINI_V) != MINI_V ||
                    ds4_session_copy_logits(batched[r], have_l, MINI_V) != MINI_V)
                    fail("Muse rollback switch logits read");
                mini_logits_check(sw_name, (int)si, r, want_l, have_l, MINI_V, !fuse);
            }
        }
    }
    {
        uint64_t rng = 0x123456789abcdef0ULL;
        ds4_decode_item items[4];
        for (int r = 0; r < 4; r++) {
            const int tok = 5 + r * 3;
            items[r] = (ds4_decode_item){batched[r], tok};
            batched[r]->logits_behind = true;
            for (int v = 0; v < MINI_V; v++) batched[r]->logits[v] = NAN;
            mini_require(ds4_session_eval(alone[r], tok, err, sizeof(err)), "logits_behind recovery scalar", r, err);
        }
        unsigned native_rows = 0;
        mini_require(ds4_sessions_eval_batch_report(items, 4, true, &native_rows, err, sizeof(err)),
                     "logits_behind recovery batch", 4, err);
        if (native_rows != 4u) fail("Muse logits_behind recovery did not run native batch");
        for (int r = 0; r < 4; r++) {
            if (batched[r]->logits_behind) fail("Muse non-argmax batch left logits_behind set");
            const int want_tok = ds4_session_sample_ignoring_stop(alone[r], 0.0f, 0, 1.0f, 0.0f, &rng, DS4_THINK_HIGH);
            const int have_tok = ds4_session_sample_ignoring_stop(batched[r], 0.0f, 0, 1.0f, 0.0f, &rng, DS4_THINK_HIGH);
            if (want_tok < 0 || have_tok != want_tok) fail("Muse non-argmax batch sample_ignoring_stop mismatch");
            float want_l[MINI_V], have_l[MINI_V];
            if (ds4_session_copy_logits(alone[r], want_l, MINI_V) != MINI_V ||
                ds4_session_copy_logits(batched[r], have_l, MINI_V) != MINI_V)
                fail("Muse logits_behind recovery logits read");
            mini_logits_check("Muse logits_behind recovery", 0, r, want_l, have_l, MINI_V, !fuse);
        }
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
        const ds4_decode_mask mask = {.exclude_stop = true, .eos_token = -1, .think_mode = DS4_THINK_HIGH};
        for (int r = 0; r < 4; r++) {
            const int tok = 11 + r * 2;
            items[r] = (ds4_decode_item){batched[r], tok};
            ds4_session_set_greedy_request(batched[r], true);
            ds4_session_set_batch_gpu_argmax(batched[r], true, &mask);
            mini_require(ds4_session_eval(alone[r], tok, err, sizeof(err)), "gpu_argmax step1 scalar", r, err);
        }
        native_rows = 0;
        mini_require(ds4_sessions_eval_batch_report(items, 4, true, &native_rows, err, sizeof(err)),
                     "gpu_argmax step1 batch", 4, err);
        for (int r = 0; r < 4; r++) {
            ds4_session_set_batch_gpu_argmax(batched[r], false, NULL);
            ds4_session_set_greedy_request(batched[r], false);
        }
        if (native_rows != 4u) fail("Muse gpu_argmax step1 did not run native batch");
        for (int r = 0; r < 4; r++) {
            if (ds4_batch_gpu_argmax_env_enabled() && (!batched[r]->batch_argmax_valid || !batched[r]->logits_behind))
                fail("Muse gpu_argmax step1 did not publish deferred batch argmax");
            const int want_tok = ds4_session_sample_ignoring_stop(alone[r], 0.0f, 0, 1.0f, 0.0f, &rng, DS4_THINK_HIGH);
            const int have_tok = ds4_session_sample_ignoring_stop(batched[r], 0.0f, 0, 1.0f, 0.0f, &rng, DS4_THINK_HIGH);
            if (want_tok < 0 || have_tok != want_tok) fail("Muse gpu_argmax step1 sample mismatch");
        }
        for (int r = 0; r < 4; r++) {
            const int tok = 21 + r * 2;
            items[r] = (ds4_decode_item){batched[r], tok};
            ds4_session_set_greedy_request(batched[r], true);
            ds4_session_set_batch_gpu_argmax(batched[r], r >= 2, &mask);
            mini_require(ds4_session_eval(alone[r], tok, err, sizeof(err)), "gpu_argmax->host scalar", r, err);
        }
        native_rows = 0;
        mini_require(ds4_sessions_eval_batch_report(items, 4, true, &native_rows, err, sizeof(err)),
                     "gpu_argmax->host batch", 4, err);
        for (int r = 0; r < 4; r++) {
            ds4_session_set_batch_gpu_argmax(batched[r], false, NULL);
            ds4_session_set_greedy_request(batched[r], false);
        }
        if (native_rows != 4u) fail("Muse gpu_argmax->host did not run native batch");
        for (int r = 0; r < 4; r++) {
            if (batched[r]->logits_behind || batched[r]->batch_argmax_valid)
                fail("Muse gpu_argmax->host left stale logits_behind or batch_argmax_valid");
            const int want_tok = ds4_session_sample_ignoring_stop(alone[r], 0.0f, 0, 1.0f, 0.0f, &rng, DS4_THINK_HIGH);
            const int have_tok = ds4_session_sample_ignoring_stop(batched[r], 0.0f, 0, 1.0f, 0.0f, &rng, DS4_THINK_HIGH);
            if (want_tok < 0 || have_tok != want_tok) fail("Muse gpu_argmax->host sample_ignoring_stop mismatch");
            float want_l[MINI_V], have_l[MINI_V];
            if (ds4_session_copy_logits(alone[r], want_l, MINI_V) != MINI_V ||
                ds4_session_copy_logits(batched[r], have_l, MINI_V) != MINI_V)
                fail("Muse gpu_argmax->host logits read");
            mini_logits_check("Muse gpu_argmax->host", 0, r, want_l, have_l, MINI_V, !fuse);
        }
        for (int r = 0; r < 4; r++) {
            const int tok = 31 + r * 2;
            items[r] = (ds4_decode_item){batched[r], tok};
            mini_require(ds4_session_eval(alone[r], tok, err, sizeof(err)), "gpu_argmax stop fallback scalar", r, err);
        }
        const int stop_tok = ds4_session_argmax(alone[0]);
        e->vocab.eos_id = stop_tok;
        const ds4_decode_mask stop_mask = {.exclude_stop = true, .eos_token = stop_tok, .think_mode = DS4_THINK_HIGH};
        for (int r = 0; r < 4; r++) {
            ds4_session_set_greedy_request(batched[r], true);
            ds4_session_set_batch_gpu_argmax(batched[r], true, &stop_mask);
        }
        native_rows = 0;
        mini_require(ds4_sessions_eval_batch_report(items, 4, true, &native_rows, err, sizeof(err)),
                     "gpu_argmax stop fallback batch", 4, err);
        for (int r = 0; r < 4; r++) {
            ds4_session_set_batch_gpu_argmax(batched[r], false, NULL);
            ds4_session_set_greedy_request(batched[r], false);
        }
        if (native_rows != 4u) fail("Muse gpu_argmax stop fallback did not run native batch");
        if (batched[0]->batch_argmax_valid || batched[0]->logits_behind)
            fail("Muse gpu_argmax stop fallback did not publish host logits");
        for (int r = 0; r < 4; r++) {
            const int want_tok = ds4_session_sample_ignoring_stop(alone[r], 0.0f, 0, 1.0f, 0.0f, &rng, DS4_THINK_HIGH);
            const int have_tok = ds4_session_sample_ignoring_stop(batched[r], 0.0f, 0, 1.0f, 0.0f, &rng, DS4_THINK_HIGH);
            if (want_tok < 0 || have_tok != want_tok) fail("Muse gpu_argmax stop fallback sample mismatch");
        }
        e->vocab.eos_id = -1;
#endif
    }
    for (int i = 0; i < MINI_BATCH; i++) ds4_session_free(alone[i]);
    if (e->session_workspace != shared || e->session_workspace_users != MINI_BATCH)
        fail("Muse solo controls released shared workspace");
    for (int i = 0; i < MINI_BATCH; i++) ds4_session_free(batched[i]);
    if (e->session_workspace_users != 0) fail("Muse batch workspace still borrowed");
    ds4_engine_session_workspace_free(e);
    free(e);
    unsetenv("DS4_MUSE_BATCH_ATTN_FUSE");
    unsetenv("DS4_MUSE_BATCH_ATTN_FUSE_MAX_K");
    g_ds4_shape = saved_shape;
    g_ds4_family = saved_family;
    fprintf(stderr, "Muse native session rows (%s): 8, 9 and reordered 16 match scalar logits and checkpoints\n",
            fuse ? "fused" : "exact");
}

static void mini_build_engine(ds4_engine **out_e, ds4_tensor *tensors, char names[][64], uint32_t embd, uint32_t n_head,
                              uint32_t n_head_kv, uint32_t ff, bool layer1_q6_out) {
    const struct { const char *name; uint32_t type, in, out, experts; } layer[] = {
        {"attn_norm.weight", DS4_TENSOR_F32, embd, 0, 0},
        {"attn_q.weight", T_Q6_K, embd, n_head * D, 0},
        {"attn_k.weight", T_Q8_0, embd, n_head_kv * D, 0},
        {"attn_v.weight", T_Q8_0, embd, n_head_kv * D, 0},
        {"attn_gate.weight", T_Q8_0, embd, n_head * D, 0},
        {"attn_output.weight", T_Q8_0, n_head * D, embd, 0},
        {"attn_q_norm.weight", DS4_TENSOR_F32, D, 0, 0},
        {"attn_k_norm.weight", DS4_TENSOR_F32, D, 0, 0},
        {"attn_resid_alpha.weight", DS4_TENSOR_F32, embd, 0, 0},
        {"attn_resid_beta.weight", DS4_TENSOR_F32, embd, 0, 0},
        {"ffn_norm.weight", DS4_TENSOR_F32, embd, 0, 0},
        {"ffn_gate_inp.weight", DS4_TENSOR_F32, embd, MINI_NE, 0},
        {"exp_probs_b.bias", DS4_TENSOR_F32, MINI_NE, 0, 0},
        {"ffn_latent_down.weight", T_Q8_0, embd, ff, 0},
        {"ffn_pre_exp_norm.weight", DS4_TENSOR_F32, ff, 0, 0},
        {"ffn_gate_exps.weight", T_IQ2_XXS, ff, ff, MINI_NE},
        {"ffn_up_exps.weight", T_IQ2_XXS, ff, ff, MINI_NE},
        {"ffn_down_exps.weight", T_IQ2_XXS, ff, ff, MINI_NE},
        {"ffn_post_exp_norm.weight", DS4_TENSOR_F32, ff, 0, 0},
        {"ffn_latent_up.weight", T_Q8_0, ff, embd, 0},
        {"post_ffw_norm.weight", DS4_TENSOR_F32, embd, 0, 0},
        {"ffn_resid_alpha.weight", DS4_TENSOR_F32, embd, 0, 0},
        {"ffn_resid_beta.weight", DS4_TENSOR_F32, embd, 0, 0},
    };
    enum { LAYER_TENSORS = sizeof(layer) / sizeof(layer[0]) };
    mini_model_shape_for(embd, n_head, n_head_kv, ff);
    tensors[0] = mini_tensor("token_embd.weight", T_Q8_0, embd, MINI_V, 0);
    tensors[1] = mini_tensor("output.weight", T_Q8_0, embd, MINI_V, 0);
    tensors[2] = mini_tensor("output_norm.weight", DS4_TENSOR_F32, embd, 0, 0);
    for (unsigned il = 0; il < MINI_LAYERS; il++)
        for (unsigned j = 0; j < LAYER_TENSORS; j++) {
            const unsigned k = il * LAYER_TENSORS + j;
            const uint32_t type = layer1_q6_out && il == 1u && j == 5u ? T_Q6_K : layer[j].type;
            snprintf(names[k], 64, "blk.%u.%s", il, layer[j].name);
            tensors[3 + k] = mini_tensor(names[k], type, layer[j].in, layer[j].out, layer[j].experts);
        }
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) fail("Muse engine allocation");
    e->model = (ds4_model){.map = g_map, .size = g_map_bytes, .tensors = tensors,
                           .n_tensors = 3 + MINI_LAYERS * LAYER_TENSORS};
    e->weights.token_embd = &tensors[0];
    e->weights.bound_layer_end = MINI_LAYERS - 1u;
    g_ds4_family->weights.bind_output(&e->weights, &e->model, true, false);
    for (uint32_t il = 0; il < MINI_LAYERS; il++) g_ds4_family->weights.bind_layer(&e->weights.layer[il], &e->model, il);
    g_ds4_family->weights.validate_layout(&e->weights, 0, MINI_LAYERS - 1u, true, true);
    e->backend = DS4_BACKEND_METAL;
    e->metal_ready = true;
    e->vocab.n_vocab = MINI_V;
    e->vocab.eos_id = -1;
    e->vocab.endoftext_id = -1;
    *out_e = e;
}

static void check_production_spec_wide(bool fuse) {
    enum {
        WIDE_N = 16, WIDE_CTX = 96, WIDE_BLOCK = 4, WIDE_STRIDE = DS4_BATCH_SPEC_MAX_TOKENS,
        DF_FF = 128, DF_H = 4, DF_HK = 2, DF_HD = 64, DF_RANK = 32, DF_TOPK = 4, DF_GROUP = 64,
        LAYER_TENSORS = 23, DF_TENSORS = 21,
    };
    ds4_tensor tensors[3 + MINI_LAYERS * LAYER_TENSORS];
    char names[MINI_LAYERS * LAYER_TENSORS][64];
    ds4_tensor df_tensors[DF_TENSORS];
    const ds4_shape saved_shape = g_ds4_shape;
    const ds4_family_ops *saved_family = g_ds4_family;
    g_map_used = 0;
    ds4_engine *e = NULL;
    mini_build_engine(&e, tensors, names, MINI_E, MINI_H, MINI_HK, MINI_F, false);

    {
        const ds4_shape saved_mini = g_ds4_shape;
        g_ds4_shape.n_embd = E;
        g_ds4_shape.n_head = H;
        g_ds4_shape.n_head_kv = HK;
        g_ds4_shape.n_head_dim = D;
        const ds4_engine_options tp_probe_opt = {
            .backend = DS4_BACKEND_METAL,
            .tp = {.role = DS4_TP_LEADER, .requested = true, .workers = 2},
        };
        const ds4_engine_options reset_opt = {.backend = DS4_BACKEND_METAL};
        if (!ds4_family_muse.tp.open(e, &tp_probe_opt, false)) fail("Muse TP probe tp.open");
        uint32_t h0 = 0, nh = 0, tot = 0, blk = 0;
        uint32_t h1 = 0, nh1 = 0, tot1 = 0, blk1 = 0;
        if (!ds4_family_muse.tp.attention_cut(e, 0u, 2u, &h0, &nh, &tot, &blk) ||
            !ds4_family_muse.tp.attention_cut(e, 1u, 2u, &h1, &nh1, &tot1, &blk1) ||
            h0 != 0u || nh != 64u || h1 != 64u || nh1 != 64u || tot != 128u || blk != 8u) {
            fprintf(stderr, "FAIL Muse TP attention_cut: got [%u+%u, %u+%u] of %u (blk=%u)\n",
                    h0, nh, h1, nh1, tot, blk);
            exit(1);
        }
        (void)ds4_family_muse.tp.open(e, &reset_opt, false);
        g_ds4_shape = saved_mini;
    }
    g_ds4_shape.n_swa = 48;

    const uint32_t groups = MINI_E / DF_GROUP;
    df_tensors[0] = mini_tensor("dflash.fc.weight", T_Q8_0, MINI_LAYERS * MINI_E, MINI_E, 0);
    df_tensors[1] = mini_tensor("dflash.hidden_norm.weight", DS4_TENSOR_F32, MINI_E, 0, 0);
    df_tensors[2] = mini_tensor("dflash.output_norm.weight", DS4_TENSOR_F32, MINI_E, 0, 0);
    df_tensors[3] = mini_tensor("dflash.selector.hidden_proj.weight", T_Q8_0, MINI_E, DF_RANK, 0);
    df_tensors[4] = mini_tensor("dflash.selector.pred_codebook", DS4_TENSOR_BF16, DF_RANK, MINI_V, 0);
    df_tensors[5] = mini_tensor("dflash.selector.succ_codebook", DS4_TENSOR_BF16, DF_RANK, MINI_V, 0);
    df_tensors[6] = mini_tensor("blk.0.attn_norm.weight", DS4_TENSOR_F32, MINI_E, 0, 0);
    df_tensors[7] = mini_tensor("blk.0.ffn_norm.weight", DS4_TENSOR_F32, MINI_E, 0, 0);
    df_tensors[8] = mini_tensor("blk.0.attn_q.weight", T_Q8_0, MINI_E, DF_H * DF_HD, 0);
    df_tensors[9] = mini_tensor("blk.0.attn_k.weight", T_Q8_0, MINI_E, DF_HK * DF_HD, 0);
    df_tensors[10] = mini_tensor("blk.0.attn_v.weight", T_Q8_0, MINI_E, DF_HK * DF_HD, 0);
    df_tensors[11] = mini_tensor("blk.0.attn_output.weight", T_Q8_0, DF_H * DF_HD, MINI_E, 0);
    df_tensors[12] = mini_tensor("blk.0.attn_q_norm.weight", DS4_TENSOR_F32, DF_HD, 0, 0);
    df_tensors[13] = mini_tensor("blk.0.attn_k_norm.weight", DS4_TENSOR_F32, DF_HD, 0, 0);
    df_tensors[14] = mini_tensor("blk.0.ffn_gate.weight", T_Q8_0, MINI_E, DF_FF, 0);
    df_tensors[15] = mini_tensor("blk.0.ffn_up.weight", T_Q8_0, MINI_E, DF_FF, 0);
    df_tensors[16] = mini_tensor("blk.0.ffn_down.weight", T_Q8_0, DF_FF, MINI_E, 0);
    df_tensors[17] = mini_tensor("blk.0.attn_conv.base", DS4_TENSOR_F32, MINI_E, 4, 0);
    df_tensors[18] = mini_tensor("blk.0.ffn_conv.base", DS4_TENSOR_F32, MINI_E, 4, 0);
    df_tensors[19] = mini_tensor("blk.0.attn_conv.proj.weight", T_Q8_0, MINI_E, 4u * groups, 0);
    df_tensors[20] = mini_tensor("blk.0.ffn_conv.proj.weight", T_Q8_0, MINI_E, 4u * groups, 0);

    e->mtp_model = (ds4_model){.map = g_map, .size = g_map_bytes, .tensors = df_tensors, .n_tensors = DF_TENSORS};
    e->dflash_weights = (ds4_dflash_weights){
        .ready = true, .has_conv = true, .n_layer = 1, .n_embd = MINI_E, .n_ff = DF_FF,
        .n_head = DF_H, .n_head_kv = DF_HK, .head_dim = DF_HD, .window = 64, .vocab = MINI_V,
        .block_size = WIDE_BLOCK, .mask_token = 1, .n_target = MINI_LAYERS, .target_layers = {0, 1},
        .target_layer_count = MINI_LAYERS, .target_embd = MINI_E, .sel_rank = DF_RANK, .sel_top_k = DF_TOPK,
        .conv_group = DF_GROUP, .eps = 1e-6f, .rope_theta = 10000.0f,
        .out_scale = 0.17677669f, .out_softcap = 20.0f,
        .fc = &df_tensors[0], .hidden_norm = &df_tensors[1], .output_norm = &df_tensors[2],
        .sel_hidden = &df_tensors[3], .sel_pred = &df_tensors[4], .sel_succ = &df_tensors[5],
        .layer = {{
            .attn_norm = &df_tensors[6], .ffn_norm = &df_tensors[7],
            .q = &df_tensors[8], .k = &df_tensors[9], .v = &df_tensors[10], .o = &df_tensors[11],
            .q_norm = &df_tensors[12], .k_norm = &df_tensors[13],
            .gate = &df_tensors[14], .up = &df_tensors[15], .down = &df_tensors[16],
            .attn_conv_base = &df_tensors[17], .ffn_conv_base = &df_tensors[18],
            .attn_conv_proj = &df_tensors[19], .ffn_conv_proj = &df_tensors[20],
        }},
    };
    e->dflash = true;
    e->support_kind = DS4_SUPPORT_DFLASH;
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) fail("Muse spec_wide GPU init");

    ds4_session *alone[WIDE_N] = {0}, *batched[WIDE_N] = {0};
    for (int i = 0; i < WIDE_N; i++)
        mini_require(ds4_session_create(&alone[i], e, WIDE_CTX), "spec solo session", i, "");
    e->share_session_prefill_workspace = true;
    for (int i = 0; i < WIDE_N; i++)
        mini_require(ds4_session_create(&batched[i], e, WIDE_CTX), "spec batch session", i, "");
    if (!e->session_workspace || e->session_workspace_users != WIDE_N)
        fail("Muse spec_wide sessions did not share one workspace");
    static const int positions[WIDE_N] = {2, 17, 5, 19, 9, 14, 7, 21, 11, 3, 16, 8, 12, 6, 20, 10};
    char err[256] = "";
    int next_tok[WIDE_N];
    for (int i = 0; i < WIDE_N; i++) {
        int tokens[WIDE_CTX];
        for (int p = 0; p < positions[i]; p++) tokens[p] = 2 + (13 * i + 5 * p) % (MINI_V - 3);
        const ds4_tokens prompt = {.v = tokens, .len = positions[i], .cap = WIDE_CTX};
        mini_require(ds4_session_sync(alone[i], &prompt, err, sizeof(err)), "spec solo prefill", i, err);
        mini_require(ds4_session_sync(batched[i], &prompt, err, sizeof(err)), "spec batch prefill", i, err);
        next_tok[i] = sample_argmax(alone[i]->logits, MINI_V);
    }

    {
        ds4_decode_item probe[2] = {{batched[0], next_tok[0]}, {batched[1], next_tok[1]}};
        int acc[2 * WIDE_STRIDE], nacc[2] = {0, 0};
        const int pos0 = ds4_session_pos(batched[0]);
        setenv("DS4_MUSE_SPEC_WIDE", "0", 1);
        const int rc = ds4_family_muse.batch.spec_wide(probe, NULL, 2, e, acc, WIDE_STRIDE, nacc, err, sizeof(err));
        unsetenv("DS4_MUSE_SPEC_WIDE");
        if (rc != DS4_BATCH_ROWS_REFUSED || ds4_session_pos(batched[0]) != pos0)
            fail("DS4_MUSE_SPEC_WIDE=0 did not refuse cleanly");
    }

    if (!fuse) setenv("DS4_MUSE_BATCH_ATTN_FUSE", "0", 1);
    else unsetenv("DS4_MUSE_BATCH_ATTN_FUSE");
    unsetenv("DS4_MUSE_BATCH_ATTN_FUSE_MAX_K");
    setenv("DS4_SPEC_WINDOW_PLAIN", "0", 1);
    setenv("DS4_SPEC_WINDOW_DEPTH", "3", 1);
    static const int widths[] = {WIDE_N, 2, 4, 12, WIDE_N};
    uint64_t total_cycles = 0;
    for (int step = 0; step < (int)(sizeof(widths) / sizeof(widths[0])); step++) {
        const int width = widths[step];
        ds4_decode_item items[WIDE_N];
        int solo_acc[WIDE_N][WIDE_STRIDE], batch_acc[WIDE_N][WIDE_STRIDE];
        int solo_n[WIDE_N] = {0}, batch_n[WIDE_N] = {0};
        uint64_t prev_fwd[WIDE_N] = {0};
        for (int r = 0; r < width; r++) {
            const int tok = next_tok[r];
            items[r] = (ds4_decode_item){batched[r], tok};
            prev_fwd[r] = batched[r]->spec_window.forwards;
            for (int v = 0; v < MINI_V; v++) batched[r]->logits[v] = NAN;
            const int solo_cap = (48 / width) < WIDE_BLOCK ? (48 / width) : WIDE_BLOCK;
            solo_n[r] = ds4_session_eval_speculative_argmax(alone[r], tok, solo_cap, -1,
                                                            solo_acc[r], WIDE_STRIDE, err, sizeof(err));
            if (solo_n[r] <= 0) {
                fprintf(stderr, "FAIL Muse spec_wide solo step %d member %d: %s\n", step, r, err);
                exit(1);
            }
        }
        int rc;
        if (step == 4)
            rc = ds4_sessions_eval_batch_speculative_argmax_wide(items, width, batch_acc, batch_n, err, sizeof(err));
        else
            rc = ds4_family_muse.batch.spec_wide(items, NULL, width, e, &batch_acc[0][0], WIDE_STRIDE, batch_n,
                                                 err, sizeof(err));
        mini_require(rc, "spec_wide", width, err);
        if (step == 3) {
            for (int r = 0; r < width; r++) {
                if (batched[r]->spec_window.forwards - prev_fwd[r] != 1u) {
                    fprintf(stderr, "FAIL Muse 12x4 (48-row) spec_wide split member %d into %llu forwards\n",
                            r, (unsigned long long)(batched[r]->spec_window.forwards - prev_fwd[r]));
                    exit(1);
                }
            }
        }
        for (int r = 0; r < width; r++) {
            if (batch_n[r] != solo_n[r]) {
                fprintf(stderr, "FAIL Muse spec_wide step %d member %d: n_accepted %d vs %d\n", step, r,
                        batch_n[r], solo_n[r]);
                exit(1);
            }
            for (int j = 0; j < solo_n[r]; j++)
                if (batch_acc[r][j] != solo_acc[r][j]) {
                    fprintf(stderr, "FAIL Muse spec_wide step %d member %d tok %d: %d vs %d\n", step, r, j,
                            batch_acc[r][j], solo_acc[r][j]);
                    exit(1);
                }
            for (int j = solo_n[r]; j < WIDE_STRIDE; j++)
                if (batch_acc[r][j] != -1) fail("Muse spec_wide did not fill unused slots with -1");
            float want_l[MINI_V], have_l[MINI_V];
            if (ds4_session_copy_logits(alone[r], want_l, MINI_V) != MINI_V ||
                ds4_session_copy_logits(batched[r], have_l, MINI_V) != MINI_V) fail("Muse spec_wide logits read");
            mini_logits_check(fuse ? "Muse spec_wide fused" : "Muse spec_wide exact", step, r,
                              want_l, have_l, MINI_V, !fuse);
            const ds4_tokens *wt = ds4_session_tokens(alone[r]), *ht = ds4_session_tokens(batched[r]);
            if (wt->len != ht->len || memcmp(wt->v, ht->v, (size_t)wt->len * sizeof(int)) != 0)
                fail("Muse spec_wide checkpoint mismatch");
            const ds4_dflash_draft *dw_a = ds4_family_muse.stage.dflash(alone[r]);
            const ds4_dflash_draft *dw_b = ds4_family_muse.stage.dflash(batched[r]);
            if (!dw_a || !dw_b || dw_a->ctx_end != dw_b->ctx_end) fail("Muse spec_wide DFlash ctx_end mismatch");
            next_tok[r] = sample_argmax(want_l, MINI_V);
        }
    }
    {
        const ds4_tokens *full = ds4_session_tokens(batched[1]);
        const int rw_pos = full->len - 2;
        int prefix_toks[WIDE_CTX];
        memcpy(prefix_toks, full->v, (size_t)rw_pos * sizeof(int));
        const int probe_tok = full->v[rw_pos];
        if (!ds4_session_can_rewind_to(batched[1], rw_pos) ||
            ds4_session_rewind(batched[1], rw_pos) != DS4_REWIND_KEPT ||
            !ds4_session_checkpoint_valid(batched[1]) || ds4_session_pos(batched[1]) != rw_pos)
            fail("Muse ds4_session_rewind failed");
        ds4_session *fresh = NULL;
        mini_require(ds4_session_create(&fresh, e, WIDE_CTX), "rewind fresh session", 1, "");
        const ds4_tokens rw_prompt = {.v = prefix_toks, .len = rw_pos, .cap = WIDE_CTX};
        mini_require(ds4_session_sync(fresh, &rw_prompt, err, sizeof(err)), "rewind fresh prefill", 1, err);
        mini_require(ds4_session_eval(fresh, probe_tok, err, sizeof(err)), "rewind fresh eval", 1, err);
        mini_require(ds4_session_eval(batched[1], probe_tok, err, sizeof(err)), "rewound eval", 1, err);
        float want_l[MINI_V], have_l[MINI_V];
        if (ds4_session_copy_logits(fresh, want_l, MINI_V) != MINI_V ||
            ds4_session_copy_logits(batched[1], have_l, MINI_V) != MINI_V) fail("Muse rewind logits read");
        mini_logits_check("Muse rewind state", 0, 1, want_l, have_l, MINI_V, false);
        ds4_session_free(fresh);
    }
    unsetenv("DS4_SPEC_WINDOW_PLAIN");
    unsetenv("DS4_SPEC_WINDOW_DEPTH");
    unsetenv("DS4_MUSE_BATCH_ATTN_FUSE");
    for (int i = 0; i < WIDE_N; i++) total_cycles += batched[i]->spec_window.cycles;
    if (total_cycles < 25u) fail("Muse spec_wide did not run verified DFlash cycles across widths");

    if (fuse) {
        ds4_session *s_w0 = NULL, *s_w10 = NULL;
        mini_require(ds4_session_create(&s_w0, e, WIDE_CTX), "w10=0 solo session", 0, "");
        mini_require(ds4_session_create(&s_w10, e, WIDE_CTX), "w10=1 solo session", 1, "");
        int ptoks[40];
        for (int p = 0; p < 40; p++) ptoks[p] = 2 + (7 * p + 3) % (MINI_V - 3);
        const ds4_tokens pp = {.v = ptoks, .len = 40, .cap = 40};

        setenv("DS4_MUSE_W10", "0", 1);
        mini_require(ds4_session_sync(s_w0, &pp, err, sizeof(err)), "w10=0 solo prefill", 0, err);
        setenv("DS4_MUSE_W10", "1", 1);
        mini_require(ds4_session_sync(s_w10, &pp, err, sizeof(err)), "w10=1 solo prefill", 1, err);
        if (memcmp(s_w0->logits, s_w10->logits, (size_t)MINI_V * sizeof(float)) != 0)
            fail("Muse DS4_MUSE_W10=1 vs 0 prefill logits were not 0-ULP bit-exact");

        setenv("DS4_SPEC_WINDOW_PLAIN", "0", 1);
        setenv("DS4_SPEC_WINDOW_DEPTH", "3", 1);
        int acc0[8][WIDE_STRIDE] = {{0}}, acc1[8][WIDE_STRIDE] = {{0}};
        int n0[8] = {0}, n1[8] = {0};
        float (*l0)[MINI_V] = calloc(8, sizeof(*l0));
        float (*l1)[MINI_V] = calloc(8, sizeof(*l1));
        if (!l0 || !l1) fail("Muse W10 solo logits alloc");

        setenv("DS4_MUSE_W10", "0", 1);
        int tok0 = sample_argmax(s_w0->logits, MINI_V);
        for (int cyc = 0; cyc < 8; cyc++) {
            n0[cyc] = ds4_session_eval_speculative_argmax(s_w0, tok0, WIDE_BLOCK, -1,
                                                          acc0[cyc], WIDE_STRIDE, err, sizeof(err));
            if (n0[cyc] <= 0 || ds4_session_copy_logits(s_w0, l0[cyc], MINI_V) != MINI_V) {
                fprintf(stderr, "FAIL Muse W10=0 solo cycle %d: n=%d (%s)\n", cyc, n0[cyc], err);
                exit(1);
            }
            tok0 = sample_argmax(l0[cyc], MINI_V);
        }

        setenv("DS4_MUSE_W10", "1", 1);
        int tok1 = sample_argmax(s_w10->logits, MINI_V);
        for (int cyc = 0; cyc < 8; cyc++) {
            for (int v = 0; v < MINI_V; v++) s_w10->logits[v] = NAN;
            n1[cyc] = ds4_session_eval_speculative_argmax(s_w10, tok1, WIDE_BLOCK, -1,
                                                          acc1[cyc], WIDE_STRIDE, err, sizeof(err));
            if (n1[cyc] != n0[cyc] ||
                memcmp(acc0[cyc], acc1[cyc], (size_t)n0[cyc] * sizeof(int)) != 0 ||
                ds4_session_copy_logits(s_w10, l1[cyc], MINI_V) != MINI_V ||
                memcmp(l0[cyc], l1[cyc], sizeof(l0[cyc])) != 0) {
                fprintf(stderr, "FAIL Muse W10=1 solo cycle %d: 0-ULP mismatch against W10=0 (%s)\n", cyc, err);
                exit(1);
            }
            tok1 = sample_argmax(l1[cyc], MINI_V);
        }
        free(l0);
        free(l1);

        if (s_w0->spec_held.taken != 0u || s_w0->spec_held.cb != NULL)
            fail("DS4_MUSE_W10=0 did not cleanly disable ds4_spec_held");
        if (!getenv("DS4_METAL_ENCODER_TIMELINE") && !getenv("DS4_METAL_UNRETAINED_COMMAND_BUFFERS")) {
            if (s_w10->spec_held.taken < 6u || s_w10->spec_held.dropped_state != 0u ||
                s_w10->spec_held.dropped_commits != 0u) {
                fprintf(stderr, "FAIL Muse W10 spec_held stats: taken=%llu dropped_state=%llu dropped_commits=%llu\n",
                        (unsigned long long)s_w10->spec_held.taken,
                        (unsigned long long)s_w10->spec_held.dropped_state,
                        (unsigned long long)s_w10->spec_held.dropped_commits);
                exit(1);
            }
        }
        unsetenv("DS4_SPEC_WINDOW_PLAIN");
        unsetenv("DS4_SPEC_WINDOW_DEPTH");

        setenv("DS4_MUSE_W10", "0", 1);
        mini_require(ds4_session_eval(s_w0, tok0, err, sizeof(err)), "w10=0 plain after held", 0, err);
        setenv("DS4_MUSE_W10", "1", 1);
        mini_require(ds4_session_eval(s_w10, tok1, err, sizeof(err)), "w10=1 plain after held", 1, err);
        if (s_w10->spec_held.cb != NULL ||
            memcmp(s_w0->logits, s_w10->logits, (size_t)MINI_V * sizeof(float)) != 0)
            fail("Muse W10 plain eval after parked spec_held CB failed 0-ULP parity");
        unsetenv("DS4_MUSE_W10");
        fprintf(stderr, "Muse W10 solo spec_held + overlapped logits + prefill same_input: 0-ULP exact (taken=%llu)\n",
                (unsigned long long)s_w10->spec_held.taken);
        ds4_session_free(s_w0);
        ds4_session_free(s_w10);
    }

    for (int i = 0; i < WIDE_N; i++) {
        ds4_session_free(alone[i]);
        ds4_session_free(batched[i]);
    }
    ds4_engine_session_workspace_free(e);
    free(e);
    g_ds4_shape = saved_shape;
    g_ds4_family = saved_family;
    fprintf(stderr, "Muse DFlash2 spec_wide (%s): 2, 4, 12 (48-row single group) and 16 sessions + rewind match serial verify (cycles=%llu)\n",
            fuse ? "fused" : "exact", (unsigned long long)total_cycles);
}

static void run_mini_tp_worker(int port) {
    enum { LAYER_TENSORS = 23 };
    unsetenv("DS4_TP_DECODE_LEADER");
    setenv("DS4_METAL_MUSE_BATCH_ROWS", "1", 1);
    setenv("DS4_MUSE_TP_BATCH", "1", 1);
    g_map_bytes = MINI_MODEL_BYTES;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) fail("TP worker mmap");
    g_map_used = 0;
    ds4_tensor tensors[3 + MINI_LAYERS * LAYER_TENSORS];
    char names[MINI_LAYERS * LAYER_TENSORS][64];
    ds4_engine *e = NULL;
    mini_build_engine(&e, tensors, names, MINI_TP_E, MINI_TP_H, MINI_TP_HK, MINI_TP_F, true);
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) fail("TP worker GPU init");
    ds4_tp_options tp_opt = {
        .role = DS4_TP_WORKER, .requested = true, .leader_host = "127.0.0.1", .leader_port = port,
        .transport = DS4_TP_TRANSPORT_TCP, .timeout_sec = 20, .workers = 2,
    };
    ds4_engine_options eng_opt = {.backend = DS4_BACKEND_METAL, .tp = tp_opt};
    if (!ds4_family_muse.tp.open(e, &eng_opt, false)) fail("TP worker tp.open");
    const int rc = ds4_tp_worker_run(e, &tp_opt);
    ds4_engine_session_workspace_free(e);
    free(e);
    ds4_gpu_cleanup();
    (void)munmap(g_map, g_map_bytes);
    exit(rc);
}

static void check_production_tp_rows(const char *argv0, bool fuse) {
    enum { TP_N = 16, LAYER_TENSORS = 23 };
    if (!fuse) setenv("DS4_MUSE_BATCH_ATTN_FUSE", "0", 1);
    else unsetenv("DS4_MUSE_BATCH_ATTN_FUSE");
    unsetenv("DS4_MUSE_BATCH_ATTN_FUSE_MAX_K");
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t alen = sizeof(addr);
    if (lfd < 0 || bind(lfd, (struct sockaddr *)&addr, alen) != 0 ||
        getsockname(lfd, (struct sockaddr *)&addr, &alen) != 0 || listen(lfd, 4) != 0)
        fail("TP loopback listen socket");
    const int port = ntohs(addr.sin_port);
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);

    const pid_t child = fork();
    if (child < 0) fail("TP worker fork");
    if (child == 0) {
        close(lfd);
        execl(argv0, argv0, "--tp-worker", port_str, (char *)NULL);
        _exit(127);
    }

    unsetenv("DS4_TP_DECODE_LEADER");
    setenv("DS4_METAL_MUSE_BATCH_ROWS", "1", 1);
    setenv("DS4_MUSE_TP_BATCH", "1", 1);
    const ds4_shape saved_shape = g_ds4_shape;
    const ds4_family_ops *saved_family = g_ds4_family;
    const uint64_t saved_rng = g_rng;
    g_map_used = 0;
    ds4_tensor tensors[3 + MINI_LAYERS * LAYER_TENSORS];
    char names[MINI_LAYERS * LAYER_TENSORS][64];
    ds4_engine *e = NULL;
    mini_build_engine(&e, tensors, names, MINI_TP_E, MINI_TP_H, MINI_TP_HK, MINI_TP_F, true);
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) fail("TP leader GPU init");

    ds4_tp_options tp_opt = {
        .role = DS4_TP_LEADER, .requested = true, .listen_host = "127.0.0.1", .listen_port = port,
        .listen_ready = true, .listen_fd = lfd, .transport = DS4_TP_TRANSPORT_TCP, .timeout_sec = 20, .workers = 2,
    };
    ds4_engine_options eng_opt = {.backend = DS4_BACKEND_METAL, .tp = tp_opt};
    if (!ds4_family_muse.tp.open(e, &eng_opt, false)) fail("TP leader tp.open");
    ds4_tp_identity id = {
        .gguf_bytes = ds4_engine_model_bytes(e), .model_id = (uint32_t)ds4_engine_model_id(e),
        .n_layer = (uint32_t)ds4_engine_tp_layer_count(e), .n_embd = (uint32_t)ds4_engine_embd_dim(e),
        .n_vocab = (uint32_t)ds4_engine_vocab_size(e), .quant_bits = (uint32_t)ds4_engine_routed_quant_bits(e),
        .world = 2,
    };
    ds4_engine_tp_gate_schedule(e, &id.gate_slot_start, &id.gate_slot_step, &id.gates_per_token, id.gate_slot_mask);
    char err[256] = "";
    ds4_tp *tp = NULL;
    if (!ds4_tp_create(&tp, &tp_opt, &id, err, sizeof(err)) || !ds4_engine_tp_bind(e, tp, err, sizeof(err))) {
        fprintf(stderr, "FAIL Muse TP bind: %s\n", err);
        exit(1);
    }

    ds4_session *alone[TP_N] = {0}, *batched[TP_N] = {0};
    for (int i = 0; i < TP_N; i++) {
        mini_require(ds4_session_create(&alone[i], e, MINI_CTX), "TP solo session", i, "");
        mini_require(ds4_session_create(&batched[i], e, MINI_CTX), "TP batch session", i, "");
    }
    static const int positions[TP_N] = {1, 21, 3, 19, 7, 15, 5, 17, 11, 2, 18, 4, 16, 8, 14, 12};
    for (int i = 0; i < TP_N; i++) {
        int tokens[MINI_CTX];
        for (int p = 0; p < positions[i]; p++) tokens[p] = 1 + (19 * i + 7 * p) % (MINI_V - 2);
        const ds4_tokens prompt = {.v = tokens, .len = positions[i], .cap = MINI_CTX};
        mini_require(ds4_session_sync(alone[i], &prompt, err, sizeof(err)), "TP solo prefill", i, err);
        mini_require(ds4_session_sync(batched[i], &prompt, err, sizeof(err)), "TP batch prefill", i, err);
    }

    static const int widths[] = {2, 4, 8, 9, TP_N};
    for (int step = 0; step < (int)(sizeof(widths) / sizeof(widths[0])); step++) {
        const int width = widths[step];
        ds4_decode_item items[TP_N];
        for (int r = 0; r < width; r++) {
            const int tok = 1 + (13 * r + 7 * step) % (MINI_V - 2);
            items[r] = (ds4_decode_item){batched[r], tok};
            for (int v = 0; v < MINI_V; v++) batched[r]->logits[v] = NAN;
            mini_require(ds4_session_eval(alone[r], tok, err, sizeof(err)), "TP solo decode", r, err);
        }
        unsigned native_rows = 0;
        mini_require(ds4_sessions_eval_batch_report(items, width, true, &native_rows, err, sizeof(err)),
                     "TP native decode", width, err);
        if (native_rows != (unsigned)width) {
            fprintf(stderr, "FAIL Muse TP batch width=%d: native_rows=%u\n", width, native_rows);
            exit(1);
        }
        for (int r = 0; r < width; r++) {
            const int want_top = ds4_session_argmax(alone[r]);
            const int have_top = ds4_session_argmax(batched[r]);
            if (want_top < 0 || want_top != have_top) {
                fprintf(stderr, "FAIL Muse TP %d rows, step %d member %d argmax: %d vs %d\n",
                        width, step, r, have_top, want_top);
                exit(1);
            }
            float want_l[MINI_V], have_l[MINI_V];
            if (ds4_session_copy_logits(alone[r], want_l, MINI_V) != MINI_V ||
                ds4_session_copy_logits(batched[r], have_l, MINI_V) != MINI_V) fail("Muse TP logits read");
            mini_logits_check(fuse ? "Muse TP fused" : "Muse TP exact", step, r, want_l, have_l, MINI_V, !fuse);
            const ds4_tokens *wt = ds4_session_tokens(alone[r]), *ht = ds4_session_tokens(batched[r]);
            if (!ds4_session_checkpoint_valid(batched[r]) || wt->len != ht->len ||
                memcmp(wt->v, ht->v, (size_t)wt->len * sizeof(int)) != 0) fail("Muse TP checkpoint mismatch");
        }
    }

    {
        ds4_decode_item items[4];
        for (int r = 0; r < 4; r++) {
            const int tok = 5 + r;
            items[r] = (ds4_decode_item){batched[r], tok};
            mini_require(ds4_session_eval(alone[r], tok, err, sizeof(err)), "TP rollback solo", r, err);
        }
        unsigned native_rows = 99;
        setenv("DS4_MUSE_TP_BATCH", "0", 1);
        if (ds4_sessions_eval_batch_report(items, 4, true, &native_rows, err, sizeof(err)) != DS4_BATCH_ROWS_REFUSED)
            fail("DS4_MUSE_TP_BATCH=0 did not refuse rows-only TP batch");
        mini_require(ds4_sessions_eval_batch_report(items, 4, false, &native_rows, err, sizeof(err)),
                     "TP rollback batch", 4, err);
        unsetenv("DS4_MUSE_TP_BATCH");
        if (native_rows != 0u) fail("DS4_MUSE_TP_BATCH=0 ran native TP batch");
        for (int r = 0; r < 4; r++) {
            float want_l[MINI_V], have_l[MINI_V];
            if (ds4_session_copy_logits(alone[r], want_l, MINI_V) != MINI_V ||
                ds4_session_copy_logits(batched[r], have_l, MINI_V) != MINI_V) fail("Muse TP rollback logits");
            mini_logits_check(fuse ? "Muse TP rollback fused" : "Muse TP rollback exact", 0, r,
                              want_l, have_l, MINI_V, !fuse);
        }
    }

    for (int i = 0; i < TP_N; i++) {
        ds4_session_free(alone[i]);
        ds4_session_free(batched[i]);
    }
    if (!ds4_tp_send_stop(tp)) fail("Muse TP stop");
    ds4_engine_tp_unbind(e);
    ds4_tp_free(tp);
    ds4_gpu_core_moe_set_expert_window(0, 0);
    ds4_engine_options reset_opt = {.backend = DS4_BACKEND_METAL};
    ds4_family_muse.tp.open(e, &reset_opt, false);
    ds4_engine_session_workspace_free(e);
    free(e);
    int status = 0;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FAIL Muse TP worker exit status=0x%x\n", status);
        exit(1);
    }
    unsetenv("DS4_MUSE_BATCH_ATTN_FUSE");
    g_ds4_shape = saved_shape;
    g_ds4_family = saved_family;
    g_rng = saved_rng;
    fprintf(stderr, "Muse native TP session rows (%s): 2, 4, 8, 9 and 16 (2-rank loopback, Q8_0+Q6_K kslice) match scalar TP\n",
            fuse ? "fused" : "exact");
}

static void check_q6k_batch_rows_mid(uint64_t off, uint32_t in, uint32_t out) {
    static const uint32_t widths[] = {5, 6, 7, 8, 9, 12, 16};
    for (size_t k = 0; k < sizeof(widths) / sizeof(widths[0]); k++) {
        const uint32_t rows = widths[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(rows + 1u) * in, 1.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(rows + 1u) * out);
        ds4_gpu_tensor *batched = poisoned((uint64_t)(rows + 1u) * out);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, in), *ov = row_of(alone, r, out);
            if (!ds4_gpu_matmul_quant_tensor(ov, g_map, g_map_bytes, off, T_Q6_K, in, out, xv, 1))
                fail("one-row Q6_K");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        if (!ds4_gpu_matmul_q6_K_batch_rows_tensor(batched, g_map, g_map_bytes, off, in, out, x, rows, false))
            fail("Q6_K batch rows 5..16");
        end();
        same_rows("Q6_K batch rows 5..16", rows, alone, batched, out);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    fprintf(stderr, "Muse session rows: Q6_K batch_rows (%u -> %u) match scalar bit-for-bit at 5..8, 9, 12 and 16 rows\n",
            in, out);
}

static void check_b16_argmax_and_q8(uint64_t q8_off, uint32_t in, uint32_t out) {
    static const uint32_t widths[] = {9, 12, 16};
    for (size_t k = 0; k < sizeof(widths) / sizeof(widths[0]); k++) {
        const uint32_t rows = widths[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(rows + 1u) * in, 1.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(rows + 1u) * out);
        ds4_gpu_tensor *batched = poisoned((uint64_t)(rows + 1u) * out);
        ds4_gpu_tensor *arg = ds4_gpu_tensor_alloc((uint64_t)rows * sizeof(int32_t));
        if (!arg) fail("B16 argmax alloc");
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, in), *ov = row_of(alone, r, out);
            if (!ds4_gpu_matmul_quant_tensor(ov, g_map, g_map_bytes, q8_off, T_Q8_0, in, out, xv, 1))
                fail("one-row Q8_0 16");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        if (!ds4_gpu_matmul_q8_0_batch_rows_tensor(batched, g_map, g_map_bytes, q8_off, in, out, x, rows) ||
            !ds4_gpu_rows_argmax_tensor(arg, batched, out, rows))
            fail("Q8_0 batch_rows + argmax 9..16");
        end();
        same_rows("Q8_0 batch_rows 9..16", rows, alone, batched, out);
        int32_t got[16];
        float *host = malloc((size_t)rows * out * sizeof(float));
        if (!host || !ds4_gpu_tensor_read(arg, 0, got, (uint64_t)rows * sizeof(int32_t)) ||
            !ds4_gpu_tensor_read(batched, 0, host, (uint64_t)rows * out * sizeof(float)))
            fail("B16 argmax readback");
        for (uint32_t r = 0; r < rows; r++) {
            int32_t best = 0;
            float best_v = host[(size_t)r * out];
            for (uint32_t c = 1u; c < out; c++) {
                const float v = host[(size_t)r * out + c];
                if (v > best_v) { best_v = v; best = (int32_t)c; }
            }
            if (got[r] != best) {
                fprintf(stderr, "FAIL Muse GPU argmax rows=%u row=%u: got=%d want=%d\n", rows, r, got[r], best);
                exit(1);
            }
        }
        free(host);
        ds4_gpu_tensor_free(arg);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    fprintf(stderr, "Muse session rows: Q8_0 batch_rows + GPU rows_argmax (%u -> %u) match scalar at 9, 12 and 16 rows\n",
            in, out);
}

static void check_join_rows_q8(uint64_t q_off, uint64_t k_off, uint64_t v_off, uint64_t g_off, uint32_t qd, uint32_t kd) {
    static const uint32_t widths[] = {2, 4, 8};
    const uint32_t outs[4] = {qd, kd, kd, qd};
    const uint64_t offs[4] = {q_off, k_off, v_off, g_off};
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        const uint32_t rows = widths[wi];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * E, 1.0f);
        ds4_gpu_tensor *alone[4], *batched[4];
        for (int i = 0; i < 4; i++) {
            alone[i] = poisoned((uint64_t)(RMAX + 1u) * outs[i]);
            batched[i] = poisoned((uint64_t)(RMAX + 1u) * outs[i]);
        }
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, E);
            for (int i = 0; i < 4; i++) {
                ds4_gpu_tensor *ov = row_of(alone[i], r, outs[i]);
                if (!ds4_gpu_matmul_quant_tensor(ov, g_map, g_map_bytes, offs[i], T_Q8_0, E, outs[i], xv, 1))
                    fail("one-row join_rows ref");
                ds4_gpu_tensor_free(ov);
            }
            ds4_gpu_tensor_free(xv);
        }
        const ds4_gpu_matvec_join_item all4[4] = {
            {batched[0], offs[0], T_Q8_0, outs[0], NULL},
            {batched[1], offs[1], T_Q8_0, outs[1], NULL},
            {batched[2], offs[2], T_Q8_0, outs[2], NULL},
            {batched[3], offs[3], T_Q8_0, outs[3], NULL},
        };
        if (ds4_gpu_matmul_join_rows_takes(all4, 4, E, rows)) {
            if (!ds4_gpu_matmul_join_rows_tensor(all4, 4, g_map, g_map_bytes, E, x, rows))
                fail("4-way Q8_0 join_rows");
        } else if (ds4_gpu_matmul_join_rows_takes(all4 + 1, 3, E, rows)) {
            if (!ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(batched[0], g_map, g_map_bytes, offs[0], E, outs[0], x, rows) ||
                !ds4_gpu_matmul_join_rows_tensor(all4 + 1, 3, g_map, g_map_bytes, E, x, rows))
                fail("3-way Q8_0 join_rows");
        } else if (ds4_gpu_matmul_join_rows_takes(all4 + 1, 2, E, rows)) {
            if (!ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(batched[0], g_map, g_map_bytes, offs[0], E, outs[0], x, rows) ||
                !ds4_gpu_matmul_join_rows_tensor(all4 + 1, 2, g_map, g_map_bytes, E, x, rows) ||
                !ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(batched[3], g_map, g_map_bytes, offs[3], E, outs[3], x, rows))
                fail("2-way Q8_0 join_rows");
        } else {
            for (int i = 0; i < 4; i++)
                if (!ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(batched[i], g_map, g_map_bytes, offs[i], E, outs[i], x, rows))
                    fail("fallback Q8_0 rows");
        }
        end();
        for (int i = 0; i < 4; i++) same_rows("Q8_0 join_rows", rows, alone[i], batched[i], outs[i]);
        ds4_gpu_tensor_free(x);
        for (int i = 0; i < 4; i++) {
            ds4_gpu_tensor_free(alone[i]);
            ds4_gpu_tensor_free(batched[i]);
        }
    }
    fprintf(stderr, "Muse session rows: cascading Q8_0 QKVG join_rows (%u/%u) match scalar bit-for-bit at 2, 4 and 8 rows\n",
            qd, kd);
}

static void check_fused_attn_case(const char *label, uint64_t norm_d, bool sliding, uint32_t swa, uint32_t cap,
                                  uint32_t total_kv, uint32_t kv0, uint32_t hkr, const uint32_t *pos, uint32_t n) {
    const uint32_t hr = hkr * (H / HK);
    const uint32_t qdr = hr * D, kdr = hkr * D;
    const float eps = 1e-6f;
    const float freq_base = 1000000.0f;
    const uint64_t kv_elem = (uint64_t)total_kv * cap * D;
    const uint64_t kv_bytes = kv_elem * sizeof(uint16_t);
    const uint64_t slice_off = (uint64_t)kv0 * cap * D * sizeof(uint16_t);
    const uint64_t slice_bytes = (uint64_t)hkr * cap * D * sizeof(uint16_t);

    ds4_gpu_tensor *q = random_rows((uint64_t)n * qdr, 1.0f);
    ds4_gpu_tensor *k = random_rows((uint64_t)n * kdr, 1.0f);
    ds4_gpu_tensor *v = random_rows((uint64_t)n * kdr, 1.0f);
    ds4_gpu_tensor *gate = random_rows((uint64_t)n * qdr, 1.0f);
    ds4_gpu_tensor *qn_ref = poisoned((uint64_t)n * qdr);
    ds4_gpu_tensor *kn_ref = poisoned((uint64_t)n * kdr);
    ds4_gpu_tensor *qn_f = poisoned((uint64_t)n * qdr);
    ds4_gpu_tensor *qn_1 = poisoned((uint64_t)n * qdr);
    ds4_gpu_tensor *hd_ref = poisoned((uint64_t)n * qdr);
    ds4_gpu_tensor *hd_batch = poisoned((uint64_t)n * qdr);
    ds4_gpu_tensor *hd_alone = poisoned((uint64_t)n * qdr);
    ds4_gpu_tensor *mask = ds4_gpu_tensor_alloc((uint64_t)cap * sizeof(uint16_t));
    if (!mask) fail("fused attn mask alloc");

    uint16_t *init_k[48] = {0}, *init_v[48] = {0};
    ds4_gpu_tensor *kc_ref[48] = {0}, *vc_ref[48] = {0}, *kc_b[48] = {0}, *vc_b[48] = {0}, *kc_1[48] = {0}, *vc_1[48] = {0};
    ds4_gpu_tensor *kc_rv[48] = {0}, *vc_rv[48] = {0}, *kc_bv[48] = {0}, *vc_bv[48] = {0}, *kc_1v[48] = {0}, *vc_1v[48] = {0};
    for (uint32_t r = 0; r < n; r++) {
        init_k[r] = malloc(kv_bytes);
        init_v[r] = malloc(kv_bytes);
        if (!init_k[r] || !init_v[r]) fail("fused attn init_kv malloc");
        for (uint64_t i = 0; i < kv_elem; i++) {
            const __fp16 h = (__fp16)(rndf() * 0.5f);
            memcpy(init_k[r] + i, &h, 2);
        }
        kc_ref[r] = ds4_gpu_tensor_alloc(kv_bytes);
        vc_ref[r] = ds4_gpu_tensor_alloc(kv_bytes);
        kc_b[r] = ds4_gpu_tensor_alloc(kv_bytes);
        vc_b[r] = ds4_gpu_tensor_alloc(kv_bytes);
        kc_1[r] = ds4_gpu_tensor_alloc(kv_bytes);
        vc_1[r] = ds4_gpu_tensor_alloc(kv_bytes);
        if (!kc_ref[r] || !vc_ref[r] || !kc_b[r] || !vc_b[r] || !kc_1[r] || !vc_1[r] ||
            !ds4_gpu_tensor_write(kc_ref[r], 0, init_k[r], kv_bytes) ||
            !ds4_gpu_tensor_write(kc_b[r], 0, init_k[r], kv_bytes) ||
            !ds4_gpu_tensor_write(kc_1[r], 0, init_k[r], kv_bytes))
            fail("fused attn k_cache init");
        for (uint64_t i = 0; i < kv_elem; i++) {
            const __fp16 h = (__fp16)(rndf() * 0.5f);
            memcpy(init_v[r] + i, &h, 2);
        }
        if (!ds4_gpu_tensor_write(vc_ref[r], 0, init_v[r], kv_bytes) ||
            !ds4_gpu_tensor_write(vc_b[r], 0, init_v[r], kv_bytes) ||
            !ds4_gpu_tensor_write(vc_1[r], 0, init_v[r], kv_bytes))
            fail("fused attn v_cache init");
        kc_rv[r] = ds4_gpu_tensor_view(kc_ref[r], slice_off, slice_bytes);
        vc_rv[r] = ds4_gpu_tensor_view(vc_ref[r], slice_off, slice_bytes);
        kc_bv[r] = ds4_gpu_tensor_view(kc_b[r], slice_off, slice_bytes);
        vc_bv[r] = ds4_gpu_tensor_view(vc_b[r], slice_off, slice_bytes);
        kc_1v[r] = ds4_gpu_tensor_view(kc_1[r], slice_off, slice_bytes);
        vc_1v[r] = ds4_gpu_tensor_view(vc_1[r], slice_off, slice_bytes);
        if (!kc_rv[r] || !vc_rv[r] || !kc_bv[r] || !vc_bv[r] || !kc_1v[r] || !vc_1v[r])
            fail("fused attn cache view");
    }

    uint32_t max_splits = 1u;
    ds4_muse_attn_row b_rows[48];
    for (uint32_t r = 0; r < n; r++) {
        b_rows[r] = (ds4_muse_attn_row){kc_bv[r], vc_bv[r], pos[r], cap, r};
        const uint32_t rs = ds4_gpu_muse_attn_row_splits(pos[r], cap, swa, sliding ? 1 : 0);
        if (rs > max_splits) max_splits = rs;
    }
    const uint64_t part_bytes = ds4_gpu_muse_attn_part_bytes(n, hr, max_splits);
    ds4_gpu_tensor *part = part_bytes ? ds4_gpu_tensor_alloc(part_bytes) : NULL;
    if (part_bytes && !part) fail("fused attn part alloc");

    begin();
    if (!ds4_gpu_rms_norm_weight_rows_tensor(qn_ref, q, g_map, g_map_bytes, norm_d, D, n * hr, eps) ||
        !ds4_gpu_rms_norm_weight_rows_tensor(kn_ref, k, g_map, g_map_bytes, norm_d, D, n * hkr, eps))
        fail("fused attn ref qk norm");
    for (uint32_t r = 0; r < n; r++) {
        ds4_gpu_tensor *qnv = row_of(qn_ref, r, qdr), *knv = row_of(kn_ref, r, kdr);
        ds4_gpu_tensor *vv = row_of(v, r, kdr), *hdv = row_of(hd_ref, r, qdr);
        const uint32_t n_keys = sliding && pos[r] + 1u > cap ? cap : pos[r] + 1u;
        if (sliding &&
            (!ds4_gpu_rope_tail_tensor(qnv, 1, hr, D, D, pos[r], 262144, false, freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) ||
             !ds4_gpu_rope_tail_tensor(knv, 1, hkr, D, D, pos[r], 262144, false, freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)))
            fail("fused attn ref rope");
        if (!ds4_gpu_core_kv_store_tensor(kc_rv[r], vc_rv[r], knv, vv, 1, hkr, D, cap, pos[r], sliding))
            fail("fused attn ref kv store");
        if (sliding && !ds4_gpu_core_window_mask_tensor(mask, 1, cap, swa, pos[r], n_keys))
            fail("fused attn ref mask");
        if (!ds4_gpu_core_attention_tensor(hdv, qnv, kc_rv[r], vc_rv[r], sliding ? mask : NULL,
                                           1, pos[r], n_keys, cap, hr, hkr, D))
            fail("fused attn ref core_attention");
        ds4_gpu_tensor_free(qnv);
        ds4_gpu_tensor_free(knv);
        ds4_gpu_tensor_free(vv);
        ds4_gpu_tensor_free(hdv);
    }
    if (!ds4_gpu_core_rms_norm_gate_rows_tensor(hd_ref, gate, n * hr, D, eps))
        fail("fused attn ref head norm gate");

    ds4_gpu_set_verify_concurrent(1);
    if (!ds4_gpu_muse_attn_prep_rows_tensor(qn_f, q, k, v, g_map, g_map_bytes, norm_d, norm_d,
                                            b_rows, n, hr, hkr, D, sliding ? 1 : 0, eps, freq_base) ||
        !ds4_gpu_muse_attn_decode_rows_tensor(hd_batch, qn_f, gate, part,
                                              b_rows, n, hr, hkr, D, swa, sliding ? 1 : 0, eps))
        fail("fused attn batched");
    ds4_gpu_set_verify_concurrent(0);

    for (uint32_t r = 0; r < n; r++) {
        const ds4_muse_attn_row one = {kc_1v[r], vc_1v[r], pos[r], cap, r};
        if (!ds4_gpu_muse_attn_prep_rows_tensor(qn_1, q, k, v, g_map, g_map_bytes, norm_d, norm_d,
                                                &one, 1, hr, hkr, D, sliding ? 1 : 0, eps, freq_base) ||
            !ds4_gpu_muse_attn_decode_rows_tensor(hd_alone, qn_1, gate, part,
                                                  &one, 1, hr, hkr, D, swa, sliding ? 1 : 0, eps))
            fail("fused attn single");
    }
    end();

    const uint64_t total_out = (uint64_t)n * qdr;
    float *f_q = malloc(total_out * sizeof(float));
    float *f_k = malloc((uint64_t)n * kdr * sizeof(float));
    float *f_v = malloc((uint64_t)n * kdr * sizeof(float));
    float *f_g = malloc(total_out * sizeof(float));
    float *f_cpu = malloc(total_out * sizeof(float));
    float *f_qn_ref = malloc(total_out * sizeof(float));
    float *f_qn_f = malloc(total_out * sizeof(float));
    float *f_ref = malloc(total_out * sizeof(float));
    float *f_bat = malloc(total_out * sizeof(float));
    float *f_one = malloc(total_out * sizeof(float));
    if (!f_q || !f_k || !f_v || !f_g || !f_cpu || !f_qn_ref || !f_qn_f || !f_ref || !f_bat || !f_one ||
        !ds4_gpu_tensor_read(q, 0, f_q, total_out * sizeof(float)) ||
        !ds4_gpu_tensor_read(k, 0, f_k, (uint64_t)n * kdr * sizeof(float)) ||
        !ds4_gpu_tensor_read(v, 0, f_v, (uint64_t)n * kdr * sizeof(float)) ||
        !ds4_gpu_tensor_read(gate, 0, f_g, total_out * sizeof(float)) ||
        !ds4_gpu_tensor_read(qn_ref, 0, f_qn_ref, total_out * sizeof(float)) ||
        !ds4_gpu_tensor_read(qn_f, 0, f_qn_f, total_out * sizeof(float)) ||
        !ds4_gpu_tensor_read(hd_ref, 0, f_ref, total_out * sizeof(float)) ||
        !ds4_gpu_tensor_read(hd_batch, 0, f_bat, total_out * sizeof(float)) ||
        !ds4_gpu_tensor_read(hd_alone, 0, f_one, total_out * sizeof(float)))
        fail("fused attn readback");
    for (uint64_t i = 0; i < total_out; i++) {
        const float err_q = fabsf(f_qn_f[i] - f_qn_ref[i]);
        const float tol_q = 1e-4f * (1.0f + fabsf(f_qn_ref[i]));
        if (!isfinite(f_qn_f[i]) || err_q > tol_q) {
            fprintf(stderr, "FAIL fused attn %s qn mismatch at %llu: got=%g ref=%g err=%g tol=%g\n",
                    label, (unsigned long long)i, f_qn_f[i], f_qn_ref[i], err_q, tol_q);
            exit(1);
        }
    }
    free(f_qn_ref);
    free(f_qn_f);
    const float *nw = (const float *)(g_map + norm_d);
    const uint32_t gqa = hr / hkr;
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t slot_w = sliding ? (pos[r] % cap) : pos[r];
        for (uint32_t kh = 0; kh < hkr; kh++) {
            const float *kr = f_k + ((uint64_t)r * hkr + kh) * D;
            const float *vr = f_v + ((uint64_t)r * hkr + kh) * D;
            double ss = 0.0;
            for (uint32_t d = 0; d < D; d++) ss += (double)kr[d] * kr[d];
            const double sc = 1.0 / sqrt(ss / (double)D + (double)eps);
            const uint64_t dst = ((uint64_t)(kv0 + kh) * cap + slot_w) * D;
            for (uint32_t d = 0; d < D; d += 2u) {
                double x0 = kr[d] * sc * nw[d];
                double x1 = kr[d + 1u] * sc * nw[d + 1u];
                if (sliding) {
                    const float theta = (float)pos[r] * powf(freq_base, -(float)d / (float)D);
                    const double c = (double)cosf(theta), s = (double)sinf(theta);
                    const double rx0 = x0 * c - x1 * s, rx1 = x0 * s + x1 * c;
                    x0 = rx0; x1 = rx1;
                }
                const __fp16 h0 = (__fp16)(float)x0, h1 = (__fp16)(float)x1;
                const __fp16 v0 = (__fp16)vr[d], v1 = (__fp16)vr[d + 1u];
                memcpy(init_k[r] + dst + d, &h0, 2);
                memcpy(init_k[r] + dst + d + 1u, &h1, 2);
                memcpy(init_v[r] + dst + d, &v0, 2);
                memcpy(init_v[r] + dst + d + 1u, &v1, 2);
            }
        }
        const uint32_t total_k = pos[r] + 1u;
        const uint32_t win = sliding ? (swa < cap ? swa : cap) : cap;
        const uint32_t k_len = total_k > win ? win : total_k;
        const uint32_t p0 = total_k - k_len;
        for (uint32_t h = 0; h < hr; h++) {
            const uint32_t kh = h / gqa;
            const float *qr = f_q + ((uint64_t)r * hr + h) * D;
            const float *gr = f_g + ((uint64_t)r * hr + h) * D;
            double qn[D];
            double ss = 0.0;
            for (uint32_t d = 0; d < D; d++) ss += (double)qr[d] * qr[d];
            const double sc = 1.0 / sqrt(ss / (double)D + (double)eps);
            for (uint32_t d = 0; d < D; d += 2u) {
                double x0 = qr[d] * sc * nw[d];
                double x1 = qr[d + 1u] * sc * nw[d + 1u];
                if (sliding) {
                    const float theta = (float)pos[r] * powf(freq_base, -(float)d / (float)D);
                    const double c = (double)cosf(theta), s = (double)sinf(theta);
                    const double rx0 = x0 * c - x1 * s, rx1 = x0 * s + x1 * c;
                    x0 = rx0; x1 = rx1;
                }
                qn[d] = x0; qn[d + 1u] = x1;
            }
            const uint16_t *kbase = init_k[r] + (uint64_t)(kv0 + kh) * cap * D;
            const uint16_t *vbase = init_v[r] + (uint64_t)(kv0 + kh) * cap * D;
            double max_s = -INFINITY;
            double scores[1200];
            for (uint32_t j = 0; j < k_len; j++) {
                const uint32_t sl = sliding ? ((p0 + j) % cap) : (p0 + j);
                double dot = 0.0;
                for (uint32_t d = 0; d < D; d++) {
                    __fp16 khv;
                    memcpy(&khv, kbase + (uint64_t)sl * D + d, 2);
                    dot += qn[d] * (double)(float)khv;
                }
                scores[j] = dot / sqrt((double)D);
                if (scores[j] > max_s) max_s = scores[j];
            }
            double lsum = 0.0, acc[D] = {0};
            for (uint32_t j = 0; j < k_len; j++) {
                const double w = exp(scores[j] - max_s);
                lsum += w;
                const uint32_t sl = sliding ? ((p0 + j) % cap) : (p0 + j);
                for (uint32_t d = 0; d < D; d++) {
                    __fp16 vhv;
                    memcpy(&vhv, vbase + (uint64_t)sl * D + d, 2);
                    acc[d] += w * (double)(float)vhv;
                }
            }
            double oss = 0.0;
            for (uint32_t d = 0; d < D; d++) {
                acc[d] /= lsum;
                oss += acc[d] * acc[d];
            }
            const double inv = 1.0 / sqrt(oss / (double)D + (double)eps);
            float *out = f_cpu + ((uint64_t)r * hr + h) * D;
            for (uint32_t d = 0; d < D; d++) {
                const double gsig = 1.0 / (1.0 + exp(-(double)gr[d]));
                out[d] = (float)(acc[d] * inv * gsig);
            }
        }
    }
    float max_err_cpu = 0.0f, max_err_gpu = 0.0f;
    for (uint64_t i = 0; i < total_out; i++) {
        if (!isfinite(f_bat[i]) || memcmp(&f_bat[i], &f_one[i], sizeof(float)) != 0) {
            fprintf(stderr, "FAIL fused attn %s B=1 vs B=%u mismatch at %llu: %a vs %a\n",
                    label, n, (unsigned long long)i, (double)f_bat[i], (double)f_one[i]);
            exit(1);
        }
        const float err_cpu = fabsf(f_bat[i] - f_cpu[i]);
        const float tol_cpu = 1e-3f * (1.0f + fabsf(f_cpu[i]));
        if (err_cpu > max_err_cpu) max_err_cpu = err_cpu;
        if (!isfinite(f_cpu[i]) || err_cpu > tol_cpu) {
            fprintf(stderr, "FAIL fused attn %s FP64 CPU mismatch at %llu: got=%g cpu=%g err=%g tol=%g\n",
                    label, (unsigned long long)i, f_bat[i], f_cpu[i], err_cpu, tol_cpu);
            exit(1);
        }
        const float err_gpu = fabsf(f_bat[i] - f_ref[i]);
        const float tol_gpu = 5e-3f * (1.0f + fabsf(f_ref[i]));
        if (err_gpu > max_err_gpu) max_err_gpu = err_gpu;
        if (!isfinite(f_ref[i]) || err_gpu > tol_gpu) {
            fprintf(stderr, "FAIL fused attn %s GPU ref mismatch at %llu: got=%g ref=%g err=%g tol=%g\n",
                    label, (unsigned long long)i, f_bat[i], f_ref[i], err_gpu, tol_gpu);
            exit(1);
        }
    }
    free(f_q); free(f_k); free(f_v); free(f_g); free(f_cpu);
    free(f_ref); free(f_bat); free(f_one);
    for (uint32_t r = 0; r < n; r++) { free(init_k[r]); free(init_v[r]); }

    uint16_t *k_r = malloc(kv_bytes), *k_b = malloc(kv_bytes), *v_r = malloc(kv_bytes), *v_b = malloc(kv_bytes);
    if (!k_r || !k_b || !v_r || !v_b) fail("fused attn kv verify malloc");
    for (uint32_t r = 0; r < n; r++) {
        if (!ds4_gpu_tensor_read(kc_ref[r], 0, k_r, kv_bytes) ||
            !ds4_gpu_tensor_read(kc_b[r], 0, k_b, kv_bytes) ||
            !ds4_gpu_tensor_read(vc_ref[r], 0, v_r, kv_bytes) ||
            !ds4_gpu_tensor_read(vc_b[r], 0, v_b, kv_bytes))
            fail("fused attn kv verify read");
        if (memcmp(v_r, v_b, kv_bytes) != 0) fail("fused attn v_cache mismatch");
        for (uint64_t i = 0; i < kv_elem; i++) {
            __fp16 ha, hb;
            memcpy(&ha, k_r + i, 2);
            memcpy(&hb, k_b + i, 2);
            if (fabsf((float)ha - (float)hb) > 2e-3f * (1.0f + fabsf((float)ha))) {
                fprintf(stderr, "FAIL fused attn %s k_cache row %u idx %llu: %g vs %g\n",
                        label, r, (unsigned long long)i, (float)hb, (float)ha);
                exit(1);
            }
        }
    }
    free(k_r);
    free(k_b);
    free(v_r);
    free(v_b);

    for (uint32_t r = 0; r < n; r++) {
        ds4_gpu_tensor_free(kc_rv[r]); ds4_gpu_tensor_free(vc_rv[r]);
        ds4_gpu_tensor_free(kc_bv[r]); ds4_gpu_tensor_free(vc_bv[r]);
        ds4_gpu_tensor_free(kc_1v[r]); ds4_gpu_tensor_free(vc_1v[r]);
        ds4_gpu_tensor_free(kc_ref[r]); ds4_gpu_tensor_free(vc_ref[r]);
        ds4_gpu_tensor_free(kc_b[r]); ds4_gpu_tensor_free(vc_b[r]);
        ds4_gpu_tensor_free(kc_1[r]); ds4_gpu_tensor_free(vc_1[r]);
    }
    ds4_gpu_tensor_free(part);
    ds4_gpu_tensor_free(mask);
    ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(k); ds4_gpu_tensor_free(v); ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(qn_ref); ds4_gpu_tensor_free(kn_ref); ds4_gpu_tensor_free(qn_f); ds4_gpu_tensor_free(qn_1);
    ds4_gpu_tensor_free(hd_ref); ds4_gpu_tensor_free(hd_batch); ds4_gpu_tensor_free(hd_alone);
    fprintf(stderr, "Muse fused attn (%s, max_splits=%u): B=1==B=%u 0-ULP, max_err_fp64=%.2e, max_err_fa16=%.2e\n",
            label, max_splits, n, max_err_cpu, max_err_gpu);
}

static void check_fused_attn(uint64_t norm_d) {
    static const uint32_t pos_short[8] = {0, 7, 15, 63, 127, 199, 254, 255};
    static const uint32_t pos_mixed[8] = {15, 127, 255, 256, 319, 511, 700, 1023};
    static const uint32_t pos_b16[16] = {0, 7, 15, 63, 127, 199, 255, 256, 280, 319, 384, 420, 511, 550, 600, 639};
    uint32_t pos_b48[48];
    for (uint32_t i = 0; i < 48u; i++) pos_b48[i] = (i * 11u + 3u) % 300u;
    check_fused_attn_case("sliding short+wrap", norm_d, true, 128u, 256u, HK, 0u, HK, pos_short, 8u);
    check_fused_attn_case("global short", norm_d, false, 0u, 320u, HK, 0u, HK, pos_short, 8u);
    check_fused_attn_case("sliding mixed splits+wrap", norm_d, true, 600u, 1200u, HK, 0u, HK, pos_mixed, 8u);
    check_fused_attn_case("global mixed splits", norm_d, false, 0u, 1200u, HK, 0u, HK, pos_mixed, 8u);
    check_fused_attn_case("TP cache_whole mixed splits", norm_d, true, 600u, 1200u, HK, 8u, 8u, pos_mixed, 8u);
    check_fused_attn_case("sliding B=16 mixed splits+wrap", norm_d, true, 320u, 640u, HK, 0u, HK, pos_b16, 16u);
    check_fused_attn_case("global B=16 mixed splits", norm_d, false, 0u, 640u, HK, 0u, HK, pos_b16, 16u);
    check_fused_attn_case("sliding B=48 mixed splits+wrap", norm_d, true, 160u, 320u, HK, 0u, HK, pos_b48, 48u);
    check_fused_attn_case("global B=48 mixed splits", norm_d, false, 0u, 320u, HK, 0u, HK, pos_b48, 48u);

    {
        const uint32_t s4k = ds4_gpu_muse_attn_decode_nax_splits(8u, 4096u, 4104u, WINDOW, 0);
        const uint32_t s32k = ds4_gpu_muse_attn_decode_nax_splits(8u, 32772u, 32780u, WINDOW, 0);
        const uint32_t s64k = ds4_gpu_muse_attn_decode_nax_splits(8u, 65520u, 65528u, WINDOW, 0);
        if (s4k == 0u || s32k > 128u || s64k > 128u) {
            fprintf(stderr, "FAIL Muse NAX split bounds: 4K=%u 32K=%u 64K=%u\n", s4k, s32k, s64k);
            exit(1);
        }
        if (!ds4_muse_test_attn_part_ready_contract()) {
            fail("Muse attn_part_ready >32K context split pre-sizing and active CB reopen contract");
        }
    }
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--tp-worker") == 0) run_mini_tp_worker(atoi(argv[2]));
    const uint64_t saved_rng = g_rng;
    g_map_bytes = MINI_MODEL_BYTES;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) fail("miniature Muse weight arena mmap");
    uint8_t *mini_map = g_map;
    if (!(argc > 1 && strcmp(argv[1], "--bench-q6k") == 0)) {
        check_production_tp_rows(argv[0], false);
        g_map_used = 0;
        g_rng = saved_rng;
        check_production_tp_rows(argv[0], true);
        g_map_used = 0;
        g_rng = saved_rng;
        check_production_rows(false);
        g_map_used = 0;
        g_rng = saved_rng;
        check_production_rows(true);
        g_map_used = 0;
        g_rng = saved_rng;
        check_production_spec_wide(false);
        g_map_used = 0;
        g_rng = saved_rng;
        check_production_spec_wide(true);
    }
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
    check_q6k_batch_rows_mid(q6 + 17u * q6_e, E, QD);
    check_q6k_batch_rows_mid(q6 + 50000u * q6_e, LAT, E);
    check_b16_argmax_and_q8(q8 + 5u * q8_e, E, QD);
    check_join_rows_q8(q8 + 20000u * q8_e, q8 + 300u * q8_e, q8 + 2000u * q8_e, q8 + 5000u * q8_e, QD, KD);
    check_join_rows_q8(q8 + 20000u * q8_e, q8 + 300u * q8_e, q8 + 2000u * q8_e, q8 + 5000u * q8_e, QD / 2u, KD / 2u);
    check_fused_attn(norm_d);
    check_dense("q", T_Q6_K, q6 + 17u * q6_e, E, QD);
    check_dense("attention output", T_Q6_K, q6 + 9001u * q6_e, QD, E);
    check_dense("latent down", T_Q6_K, q6 + 3u * q6_e, E, LAT);
    check_dense("latent up", T_Q6_K, q6 + 50000u * q6_e, LAT, E);
    check_dense("output head", T_Q6_K, q6, E, V);
    check_dense("q or gate", T_Q8_0, q8 + 5u * q8_e, E, QD);
    check_dense("k or v", T_Q8_0, q8 + 70000u * q8_e, E, KD);
    check_dense("attention output", T_Q8_0, q8 + 1234u * q8_e, QD, E);
    check_kslice("tp attention output rank 0", T_Q8_0, q8 + 1234u * q8_e, QD, 0, QD / 2u, E);
    check_kslice("tp attention output rank 1", T_Q8_0, q8 + 1234u * q8_e, QD, QD / 2u, QD / 2u, E);
    check_kslice("tp attention output rank 0", T_Q6_K, q6 + 9001u * q6_e, QD, 0, QD / 2u, E);
    check_kslice("tp attention output rank 1", T_Q6_K, q6 + 9001u * q6_e, QD, QD / 2u, QD / 2u, E);
    check_kslice("tp attention output 5/16", T_Q6_K, q6 + 9001u * q6_e, QD, 3u * (H / HK) * D, 5u * (H / HK) * D, E);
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
