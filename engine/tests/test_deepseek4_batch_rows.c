#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum { RMAX = 16, N_HC = 4, SPLIT = 2 * N_HC + N_HC * N_HC, T_Q2_K = 10, T_Q4_K = 12, T_IQ2_XXS = 16 };

typedef struct {
    const char *name;
    uint32_t embd, lora_q, head, head_dim, out_group, lora_o, ff, vocab;
} v4_shape;

static const v4_shape g_shapes[] = {
    {"V4 Flash", 4096, 1024, 64, 512, 8, 1024, 2048, 129280},
    {"V4 Pro", 7168, 1536, 128, 512, 16, 1024, 3072, 129280},
};

static const uint32_t g_rows[] = {1, 2, 3, 4, 8, 9, 12, 16};

static uint32_t chunk_step(uint32_t rem) {
    return rem <= 8u ? rem : rem <= 16u ? (rem + 1u) / 2u : 8u;
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint8_t *g_map;
static uint64_t g_map_bytes;

static uint32_t rnd32(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_rng >> 32);
}

static float rndf(void) { return (float)((double)rnd32() / 4294967296.0 * 2.0 - 1.0); }

static void fail(const char *what) {
    fprintf(stderr, "FAIL %s\n", what);
    exit(1);
}

static void build_q8_arena(uint64_t blocks) {
    g_map_bytes = (blocks * 34u + 16383u) & ~16383ull;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) fail("weight arena mmap");
    for (uint64_t b = 0; b < blocks; b++) {
        uint8_t *blk = g_map + b * 34u;
        const __fp16 d = (__fp16)(0.0009765625f * (1.0f + (float)(rnd32() % 61u) / 17.0f));
        memcpy(blk, &d, 2);
        for (uint32_t i = 0; i < 32u; i += 4u) {
            const uint32_t q = rnd32();
            memcpy(blk + 2u + i, &q, 4);
        }
    }
}

static uint64_t q8_offset(uint64_t block) { return block * 34u; }

static ds4_gpu_tensor *poisoned(uint64_t floats) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(floats * sizeof(float));
    if (!t || !ds4_gpu_tensor_fill_f32(t, NAN, floats)) fail("output allocation");
    return t;
}

static ds4_gpu_tensor *random_rows(uint64_t floats, float scale) {
    float *h = malloc(floats * sizeof(float));
    if (!h) fail("input allocation");
    for (uint64_t i = 0; i < floats; i++) h[i] = rndf() * scale;
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(floats * sizeof(float));
    if (!t || !ds4_gpu_tensor_write(t, 0, h, floats * sizeof(float))) fail("input upload");
    free(h);
    return t;
}

static ds4_gpu_tensor *row_of(ds4_gpu_tensor *t, uint32_t row, uint64_t width) {
    ds4_gpu_tensor *v = ds4_gpu_tensor_view(t, (uint64_t)row * width * sizeof(float), width * sizeof(float));
    if (!v) fail("row view");
    return v;
}

static uint32_t *words_of(ds4_gpu_tensor *t, uint64_t floats) {
    uint32_t *h = malloc(floats * sizeof(uint32_t));
    if (!h || !ds4_gpu_tensor_read(t, 0, h, floats * sizeof(uint32_t))) fail("readback");
    return h;
}

static void same_rows(const char *what, const v4_shape *s, uint32_t rows, ds4_gpu_tensor *alone,
                      ds4_gpu_tensor *batched, uint64_t width) {
    uint32_t *a = words_of(alone, (uint64_t)(RMAX + 1u) * width);
    uint32_t *b = words_of(batched, (uint64_t)(RMAX + 1u) * width);
    float nan_value = NAN;
    uint32_t poison;
    memcpy(&poison, &nan_value, sizeof(poison));
    for (uint64_t i = 0; i < (uint64_t)(RMAX + 1u) * width; i++) {
        const uint32_t r = (uint32_t)(i / width);
        const bool live = r < rows;
        if (live && a[i] != b[i]) {
            fprintf(stderr, "FAIL %s %s: %u sessions batched, row %u word %llu: batched 0x%08x alone 0x%08x\n",
                    s->name, what, rows, r, (unsigned long long)(i % width), b[i], a[i]);
            exit(1);
        }
        if (live && (a[i] & 0x7f800000u) == 0x7f800000u) {
            fprintf(stderr, "FAIL %s %s: %u sessions, row %u word %llu is not finite (0x%08x)\n",
                    s->name, what, rows, r, (unsigned long long)(i % width), a[i]);
            exit(1);
        }
        if (!live && b[i] != poison) {
            fprintf(stderr, "FAIL %s %s: %u sessions batched wrote row %u word %llu past its rows\n",
                    s->name, what, rows, r, (unsigned long long)(i % width));
            exit(1);
        }
    }
    free(a);
    free(b);
}

static void begin(void) {
    if (!ds4_gpu_begin_commands()) fail("begin commands");
}

static void end(void) {
    if (!ds4_gpu_end_commands()) fail("end commands");
}

static void check_q8_matvec(const v4_shape *s, const char *what, uint64_t weight_block, uint32_t in,
                            uint32_t out) {
    for (size_t k = 0; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * in, 1.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * out);
        ds4_gpu_tensor *batched = poisoned((uint64_t)(RMAX + 1u) * out);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, in), *ov = row_of(alone, r, out);
            if (!ds4_gpu_matmul_q8_0_tensor(ov, g_map, g_map_bytes, q8_offset(weight_block), in, out, xv, 1))
                fail("one-row Q8_0 matvec");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        const int ok = rows > 8u
            ? ds4_gpu_matmul_q8_0_batch_rows_tensor(batched, g_map, g_map_bytes, q8_offset(weight_block),
                                                    in, out, x, rows)
            : ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(batched, g_map, g_map_bytes, q8_offset(weight_block),
                                                           in, out, x, rows);
        if (!ok) fail("Q8_0 batch/decode rows");
        end();
        same_rows(what, s, rows, alone, batched, out);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    fprintf(stderr, "V4 session rows: %s %s (%u -> %u) equal one row at 1, 2, 3, 4, 8, 9, 12 and 16 rows\n",
            s->name, what, in, out);
}

static void check_attention_low(const v4_shape *s, uint64_t weight_block) {
    const uint32_t group_dim = s->head_dim * (s->head / s->out_group);
    const uint64_t heads_w = (uint64_t)s->out_group * group_dim, low_w = (uint64_t)s->out_group * s->lora_o;
    for (size_t k = 0; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *heads = random_rows((uint64_t)(RMAX + 1u) * heads_w, 1.0f);
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * low_w);
        ds4_gpu_tensor *batched = poisoned((uint64_t)(RMAX + 1u) * low_w);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *hv = row_of(heads, r, heads_w), *lv = row_of(alone, r, low_w);
            if (!ds4_gpu_attention_output_low_q8_tensor(lv, g_map, g_map_bytes, q8_offset(weight_block), group_dim,
                                                        s->lora_o, s->out_group, hv))
                fail("one-row attention output low");
            ds4_gpu_tensor_free(hv);
            ds4_gpu_tensor_free(lv);
        }
        if (rows >= 2u) {
            for (uint32_t done = 0u; done < rows;) {
                const uint32_t c = chunk_step(rows - done);
                ds4_gpu_tensor *lv = ds4_gpu_tensor_view(batched, (uint64_t)done * low_w * sizeof(float),
                                                         (uint64_t)c * low_w * sizeof(float));
                ds4_gpu_tensor *hv = ds4_gpu_tensor_view(heads, (uint64_t)done * heads_w * sizeof(float),
                                                         (uint64_t)c * heads_w * sizeof(float));
                if (!lv || !hv || !ds4_gpu_attention_output_low_q8_rows_tensor(lv, g_map, g_map_bytes,
                                                                               q8_offset(weight_block), group_dim,
                                                                               s->lora_o, s->out_group, hv, c))
                    fail("attention output low rows");
                ds4_gpu_tensor_free(lv);
                ds4_gpu_tensor_free(hv);
                done += c;
            }
        } else if (!ds4_gpu_attention_output_low_q8_decode_rows_tensor(batched, g_map, g_map_bytes,
                                                                q8_offset(weight_block), group_dim, s->lora_o,
                                                                s->out_group, heads, rows)) {
            fail("attention output low decode rows");
        }
        end();
        same_rows("attention output a", s, rows, alone, batched, low_w);
        ds4_gpu_tensor_free(heads);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    fprintf(stderr, "V4 session rows: %s attention output a (%u groups, %u -> %u) equal one row "
            "at 1, 2, 3, 4, 8, 9, 12 and 16 rows\n", s->name, s->out_group, group_dim, s->lora_o);
}

static void check_attention_expand(const v4_shape *s, uint64_t weight_block) {
    const uint32_t in = s->out_group * s->lora_o;
    const uint64_t hc_w = (uint64_t)N_HC * s->embd;
    for (size_t k = 0; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *low = random_rows((uint64_t)(RMAX + 1u) * in, 1.0f);
        ds4_gpu_tensor *res = random_rows((uint64_t)(RMAX + 1u) * hc_w, 1.0f);
        ds4_gpu_tensor *split = random_rows((uint64_t)(RMAX + 1u) * SPLIT, 0.5f);
        ds4_gpu_tensor *alone_hc = poisoned((uint64_t)(RMAX + 1u) * hc_w);
        ds4_gpu_tensor *alone_block = poisoned((uint64_t)(RMAX + 1u) * s->embd);
        ds4_gpu_tensor *batched_hc = poisoned((uint64_t)(RMAX + 1u) * hc_w);
        ds4_gpu_tensor *batched_block = poisoned((uint64_t)(RMAX + 1u) * s->embd);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *lv = row_of(low, r, in), *rv = row_of(res, r, hc_w), *sv = row_of(split, r, SPLIT);
            ds4_gpu_tensor *hv = row_of(alone_hc, r, hc_w), *bv = row_of(alone_block, r, s->embd);
            if (!ds4_gpu_matmul_q8_0_hc_expand_tensor(hv, bv, g_map, g_map_bytes, q8_offset(weight_block), in,
                                                      s->embd, lv, rv, sv, s->embd, N_HC))
                fail("one-row attention output b HC expand");
            ds4_gpu_tensor *v[] = {lv, rv, sv, hv, bv};
            for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
        }
        bool wo_ok = rows >= 2u;
        for (uint32_t done = 0u; wo_ok && done < rows;) {
            const uint32_t c = chunk_step(rows - done);
            ds4_gpu_tensor *hv = ds4_gpu_tensor_view(batched_hc, (uint64_t)done * hc_w * sizeof(float),
                                                     (uint64_t)c * hc_w * sizeof(float));
            ds4_gpu_tensor *bv = ds4_gpu_tensor_view(batched_block, (uint64_t)done * s->embd * sizeof(float),
                                                     (uint64_t)c * s->embd * sizeof(float));
            ds4_gpu_tensor *lv = ds4_gpu_tensor_view(low, (uint64_t)done * in * sizeof(float),
                                                     (uint64_t)c * in * sizeof(float));
            ds4_gpu_tensor *rv = ds4_gpu_tensor_view(res, (uint64_t)done * hc_w * sizeof(float),
                                                     (uint64_t)c * hc_w * sizeof(float));
            ds4_gpu_tensor *sv = ds4_gpu_tensor_view(split, (uint64_t)done * SPLIT * sizeof(float),
                                                     (uint64_t)c * SPLIT * sizeof(float));
            wo_ok = hv && bv && lv && rv && sv &&
                    ds4_gpu_matmul_q8_0_hc_expand_rows_tensor(hv, bv, g_map, g_map_bytes, q8_offset(weight_block),
                                                              in, s->embd, lv, rv, sv, s->embd, N_HC, c) != 0;
            ds4_gpu_tensor_free(hv); ds4_gpu_tensor_free(bv); ds4_gpu_tensor_free(lv);
            ds4_gpu_tensor_free(rv); ds4_gpu_tensor_free(sv);
            done += c;
        }
        if (!wo_ok && !ds4_gpu_matmul_q8_0_hc_expand_decode_rows_tensor(batched_hc, batched_block, g_map, g_map_bytes,
                                                               q8_offset(weight_block), in, s->embd, low, res,
                                                               split, s->embd, N_HC, rows)) {
            fail("attention output b HC expand decode rows");
        }
        end();
        same_rows("attention output b block", s, rows, alone_block, batched_block, s->embd);
        same_rows("attention output b HC stream", s, rows, alone_hc, batched_hc, hc_w);
        ds4_gpu_tensor *v[] = {low, res, split, alone_hc, alone_block, batched_hc, batched_block};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    fprintf(stderr, "V4 session rows: %s attention output b and its HC expand (%u -> %u) equal one row "
            "at 1, 2, 3, 4, 8, 9, 12 and 16 rows\n", s->name, in, s->embd);
}

static void check_shared_gate_up(const v4_shape *s, uint64_t gate_block, uint64_t up_block) {
    for (size_t k = 0; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * s->embd, 4.0f);
        ds4_gpu_tensor *alone[3], *batched[3];
        for (int i = 0; i < 3; i++) {
            alone[i] = poisoned((uint64_t)(RMAX + 1u) * s->ff);
            batched[i] = poisoned((uint64_t)(RMAX + 1u) * s->ff);
        }
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, s->embd);
            ds4_gpu_tensor *gv = row_of(alone[0], r, s->ff), *uv = row_of(alone[1], r, s->ff);
            ds4_gpu_tensor *mv = row_of(alone[2], r, s->ff);
            if (!ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(gv, uv, mv, g_map, g_map_bytes, q8_offset(gate_block),
                                                           q8_offset(up_block), s->embd, s->ff, xv, 10.0f))
                fail("one-row shared gate/up");
            ds4_gpu_tensor *v[] = {xv, gv, uv, mv};
            for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
        }
        if (rows >= 2u) {
            for (uint32_t done = 0u; done < rows;) {
                const uint32_t c = chunk_step(rows - done);
                ds4_gpu_tensor *gv = ds4_gpu_tensor_view(batched[0], (uint64_t)done * s->ff * sizeof(float),
                                                         (uint64_t)c * s->ff * sizeof(float));
                ds4_gpu_tensor *uv = ds4_gpu_tensor_view(batched[1], (uint64_t)done * s->ff * sizeof(float),
                                                         (uint64_t)c * s->ff * sizeof(float));
                ds4_gpu_tensor *mv = ds4_gpu_tensor_view(batched[2], (uint64_t)done * s->ff * sizeof(float),
                                                         (uint64_t)c * s->ff * sizeof(float));
                ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)done * s->embd * sizeof(float),
                                                         (uint64_t)c * s->embd * sizeof(float));
                if (!gv || !uv || !mv || !xv ||
                    !ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(gv, uv, mv, g_map, g_map_bytes,
                                                                           q8_offset(gate_block), q8_offset(up_block),
                                                                           s->embd, s->ff, xv, c, 10.0f))
                    fail("shared gate/up weight-once rows");
                ds4_gpu_tensor_free(gv); ds4_gpu_tensor_free(uv); ds4_gpu_tensor_free(mv); ds4_gpu_tensor_free(xv);
                done += c;
            }
        } else if (!ds4_gpu_shared_gate_up_swiglu_q8_0_decode_rows_tensor(batched[0], batched[1], batched[2], g_map,
                                                                   g_map_bytes, q8_offset(gate_block),
                                                                   q8_offset(up_block), s->embd, s->ff, x, rows,
                                                                   10.0f)) {
            fail("shared gate/up decode rows");
        }
        end();
        same_rows("shared gate", s, rows, alone[0], batched[0], s->ff);
        same_rows("shared up", s, rows, alone[1], batched[1], s->ff);
        same_rows("shared SwiGLU", s, rows, alone[2], batched[2], s->ff);
        ds4_gpu_tensor_free(x);
        for (int i = 0; i < 3; i++) {
            ds4_gpu_tensor_free(alone[i]);
            ds4_gpu_tensor_free(batched[i]);
        }
    }
    fprintf(stderr, "V4 session rows: %s shared gate, up and SwiGLU (%u -> %u) equal one row at 1, 2, "
            "3, 4, 8, 9, 12 and 16 rows\n", s->name, s->embd, s->ff);
}

static void check_shared_down(const v4_shape *s, uint64_t weight_block) {
    const uint64_t hc_w = (uint64_t)N_HC * s->embd;
    for (size_t k = 0; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *mid = random_rows((uint64_t)(RMAX + 1u) * s->ff, 1.0f);
        ds4_gpu_tensor *routed = random_rows((uint64_t)(RMAX + 1u) * s->embd, 1.0f);
        ds4_gpu_tensor *res = random_rows((uint64_t)(RMAX + 1u) * hc_w, 1.0f);
        ds4_gpu_tensor *split = random_rows((uint64_t)(RMAX + 1u) * SPLIT, 0.5f);
        ds4_gpu_tensor *alone_hc = poisoned((uint64_t)(RMAX + 1u) * hc_w);
        ds4_gpu_tensor *alone_out = poisoned((uint64_t)(RMAX + 1u) * s->embd);
        ds4_gpu_tensor *batched_hc = poisoned((uint64_t)(RMAX + 1u) * hc_w);
        ds4_gpu_tensor *batched_out = poisoned((uint64_t)(RMAX + 1u) * s->embd);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *mv = row_of(mid, r, s->ff), *ov = row_of(routed, r, s->embd);
            ds4_gpu_tensor *rv = row_of(res, r, hc_w), *sv = row_of(split, r, SPLIT);
            ds4_gpu_tensor *hv = row_of(alone_hc, r, hc_w), *bv = row_of(alone_out, r, s->embd);
            if (!ds4_gpu_shared_down_hc_expand_q8_0_tensor(hv, bv, g_map, g_map_bytes, q8_offset(weight_block),
                                                           s->ff, s->embd, mv, ov, rv, sv, s->embd, N_HC))
                fail("one-row shared down HC expand");
            ds4_gpu_tensor *v[] = {mv, ov, rv, sv, hv, bv};
            for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
        }
        if (rows >= 2u) {
            for (uint32_t done = 0u; done < rows;) {
                const uint32_t c = chunk_step(rows - done);
                ds4_gpu_tensor *hv = ds4_gpu_tensor_view(batched_hc, (uint64_t)done * hc_w * sizeof(float),
                                                         (uint64_t)c * hc_w * sizeof(float));
                ds4_gpu_tensor *bv = ds4_gpu_tensor_view(batched_out, (uint64_t)done * s->embd * sizeof(float),
                                                         (uint64_t)c * s->embd * sizeof(float));
                ds4_gpu_tensor *mv = ds4_gpu_tensor_view(mid, (uint64_t)done * s->ff * sizeof(float),
                                                         (uint64_t)c * s->ff * sizeof(float));
                ds4_gpu_tensor *ov = ds4_gpu_tensor_view(routed, (uint64_t)done * s->embd * sizeof(float),
                                                         (uint64_t)c * s->embd * sizeof(float));
                ds4_gpu_tensor *rv = ds4_gpu_tensor_view(res, (uint64_t)done * hc_w * sizeof(float),
                                                         (uint64_t)c * hc_w * sizeof(float));
                ds4_gpu_tensor *sv = ds4_gpu_tensor_view(split, (uint64_t)done * SPLIT * sizeof(float),
                                                         (uint64_t)c * SPLIT * sizeof(float));
                if (!hv || !bv || !mv || !ov || !rv || !sv ||
                    !ds4_gpu_shared_down_hc_expand_rows_tensor(hv, bv, g_map, g_map_bytes, q8_offset(weight_block),
                                                               s->ff, s->embd, mv, ov, rv, sv, s->embd, N_HC, c))
                    fail("shared down HC expand weight-once rows");
                ds4_gpu_tensor_free(hv); ds4_gpu_tensor_free(bv); ds4_gpu_tensor_free(mv);
                ds4_gpu_tensor_free(ov); ds4_gpu_tensor_free(rv); ds4_gpu_tensor_free(sv);
                done += c;
            }
        } else if (!ds4_gpu_shared_down_hc_expand_decode_rows_tensor(batched_hc, batched_out, g_map, g_map_bytes,
                                                              q8_offset(weight_block), s->ff, s->embd, mid,
                                                              routed, res, split, s->embd, N_HC, rows)) {
            fail("shared down HC expand decode rows");
        }
        end();
        same_rows("shared down", s, rows, alone_out, batched_out, s->embd);
        same_rows("shared down HC stream", s, rows, alone_hc, batched_hc, hc_w);
        ds4_gpu_tensor *v[] = {mid, routed, res, split, alone_hc, alone_out, batched_hc, batched_out};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    fprintf(stderr, "V4 session rows: %s shared down and its HC expand (%u -> %u) equal one row at 1, "
            "2, 3, 4, 8, 9, 12 and 16 rows\n", s->name, s->ff, s->embd);
}

static void check_tp_qb_slice(const v4_shape *s, uint64_t weight_block) {
    const uint32_t half_heads = s->head / 2u;
    const uint32_t slice_out = half_heads * s->head_dim;
    const uint32_t full_out = s->head * s->head_dim;
    const uint64_t row_bytes = (uint64_t)(s->lora_q / 32u) * 34u;
    for (uint32_t rank = 0; rank < 2u; rank++) {
        const uint64_t off = q8_offset(weight_block) + (uint64_t)(rank * slice_out) * row_bytes;
        for (size_t k = 1; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
            const uint32_t rows = g_rows[k];
            ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * s->lora_q, 1.0f);
            ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * full_out);
            ds4_gpu_tensor *batched = poisoned((uint64_t)(RMAX + 1u) * full_out);
            begin();
            for (uint32_t r = 0; r < rows; r++) {
                ds4_gpu_tensor *xv = row_of(x, r, s->lora_q);
                ds4_gpu_tensor *ov = ds4_gpu_tensor_view(alone, (uint64_t)r * full_out * sizeof(float),
                                                         (uint64_t)slice_out * sizeof(float));
                if (!ov || !ds4_gpu_matmul_q8_0_tensor(ov, g_map, g_map_bytes, off, s->lora_q, slice_out, xv, 1))
                    fail("one-row TP q_b");
                ds4_gpu_tensor_free(xv);
                ds4_gpu_tensor_free(ov);
            }
            for (uint32_t done = 0u; done < rows;) {
                const uint32_t c = chunk_step(rows - done);
                ds4_gpu_tensor *bv = done == 0u && c == rows ? batched
                    : ds4_gpu_tensor_view(batched, (uint64_t)done * full_out * sizeof(float),
                                          (uint64_t)c * full_out * sizeof(float));
                if (!bv || !ds4_gpu_matmul_q8_0_kslice_tok_strided_tensor(bv, g_map, g_map_bytes, off,
                                                                          s->lora_q, 0, s->lora_q, slice_out,
                                                                          x, (uint64_t)done * s->lora_q,
                                                                          s->lora_q, full_out, c))
                    fail("batched TP q_b");
                if (bv != batched) ds4_gpu_tensor_free(bv);
                done += c;
            }
            end();
            uint32_t *a = words_of(alone, (uint64_t)(RMAX + 1u) * full_out);
            uint32_t *b = words_of(batched, (uint64_t)(RMAX + 1u) * full_out);
            float nan_v = NAN;
            uint32_t poison;
            memcpy(&poison, &nan_v, sizeof(poison));
            for (uint32_t r = 0; r <= RMAX; r++) {
                for (uint32_t c = 0; c < full_out; c++) {
                    const uint64_t idx = (uint64_t)r * full_out + c;
                    if (r < rows && c < slice_out) {
                        if (a[idx] != b[idx] || (a[idx] & 0x7f800000u) == 0x7f800000u) {
                            fprintf(stderr, "FAIL %s TP q_b rank %u rows=%u r=%u c=%u: 0x%08x vs 0x%08x\n",
                                    s->name, rank, rows, r, c, b[idx], a[idx]);
                            exit(1);
                        }
                    } else if (b[idx] != poison) {
                        fprintf(stderr, "FAIL %s TP q_b rank %u rows=%u wrote past slice at r=%u c=%u\n",
                                s->name, rank, rows, r, c);
                        exit(1);
                    }
                }
            }
            free(a);
            free(b);
            ds4_gpu_tensor_free(x);
            ds4_gpu_tensor_free(alone);
            ds4_gpu_tensor_free(batched);
        }
    }
    fprintf(stderr, "V4 session rows: %s TP q_b slice (%u -> %u/%u) matches one row at 2, 3, 4, 8, 9, 12 and 16 rows\n",
            s->name, s->lora_q, slice_out, full_out);
}

static void check_tp_shared_slice(const v4_shape *s, uint64_t gate_block, uint64_t up_block, uint64_t down_block) {
    const uint32_t sh_rows = s->ff / 2u;
    const uint64_t sh_row_bytes = (uint64_t)(s->embd / 32u) * 34u;
    for (uint32_t rank = 0; rank < 2u; rank++) {
        const uint32_t sh_row0 = rank * sh_rows;
        for (size_t k = 1; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
            const uint32_t rows = g_rows[k];
            ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * s->embd, 2.0f);
            ds4_gpu_tensor *sg_a = poisoned((uint64_t)(RMAX + 1u) * sh_rows);
            ds4_gpu_tensor *su_a = poisoned((uint64_t)(RMAX + 1u) * sh_rows);
            ds4_gpu_tensor *sm_a = poisoned((uint64_t)(RMAX + 1u) * sh_rows);
            ds4_gpu_tensor *so_a = poisoned((uint64_t)(RMAX + 1u) * s->embd);
            ds4_gpu_tensor *sg_b = poisoned((uint64_t)(RMAX + 1u) * sh_rows);
            ds4_gpu_tensor *su_b = poisoned((uint64_t)(RMAX + 1u) * sh_rows);
            ds4_gpu_tensor *sm_b = poisoned((uint64_t)(RMAX + 1u) * sh_rows);
            ds4_gpu_tensor *so_b = poisoned((uint64_t)(RMAX + 1u) * s->embd);
            begin();
            for (uint32_t r = 0; r < rows; r++) {
                ds4_gpu_tensor *xv = row_of(x, r, s->embd);
                ds4_gpu_tensor *gv = row_of(sg_a, r, sh_rows), *uv = row_of(su_a, r, sh_rows);
                ds4_gpu_tensor *mv = row_of(sm_a, r, sh_rows), *ov = row_of(so_a, r, s->embd);
                if (!ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(gv, uv, mv, g_map, g_map_bytes,
                                                               q8_offset(gate_block) + (uint64_t)sh_row0 * sh_row_bytes,
                                                               q8_offset(up_block) + (uint64_t)sh_row0 * sh_row_bytes,
                                                               s->embd, sh_rows, xv, 10.0f) ||
                    !ds4_gpu_matmul_quant_kslice_rows_tensor(ov, g_map, g_map_bytes, q8_offset(down_block), 8,
                                                             s->ff, sh_row0, sh_rows, s->embd, mv, 1))
                    fail("one-row TP shared FFN");
                ds4_gpu_tensor *v[] = {xv, gv, uv, mv, ov};
                for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
            }
            for (uint32_t done = 0u; done < rows;) {
                const uint32_t c = chunk_step(rows - done);
                ds4_gpu_tensor *gv = ds4_gpu_tensor_view(sg_b, (uint64_t)done * sh_rows * sizeof(float),
                                                         (uint64_t)c * sh_rows * sizeof(float));
                ds4_gpu_tensor *uv = ds4_gpu_tensor_view(su_b, (uint64_t)done * sh_rows * sizeof(float),
                                                         (uint64_t)c * sh_rows * sizeof(float));
                ds4_gpu_tensor *mv = ds4_gpu_tensor_view(sm_b, (uint64_t)done * sh_rows * sizeof(float),
                                                         (uint64_t)c * sh_rows * sizeof(float));
                ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)done * s->embd * sizeof(float),
                                                         (uint64_t)c * s->embd * sizeof(float));
                ds4_gpu_tensor *ov = ds4_gpu_tensor_view(so_b, (uint64_t)done * s->embd * sizeof(float),
                                                         (uint64_t)c * s->embd * sizeof(float));
                if (!gv || !uv || !mv || !xv || !ov ||
                    !ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(
                        gv, uv, mv, g_map, g_map_bytes,
                        q8_offset(gate_block) + (uint64_t)sh_row0 * sh_row_bytes,
                        q8_offset(up_block) + (uint64_t)sh_row0 * sh_row_bytes,
                        s->embd, sh_rows, xv, c, 10.0f) ||
                    !ds4_gpu_matmul_q8_0_kslice_tok_tensor(
                        ov, g_map, g_map_bytes, q8_offset(down_block),
                        s->ff, sh_row0, sh_rows, s->embd, sm_b, (uint64_t)done * sh_rows, sh_rows, c))
                    fail("batched TP shared FFN");
                ds4_gpu_tensor_free(gv); ds4_gpu_tensor_free(uv); ds4_gpu_tensor_free(mv);
                ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(ov);
                done += c;
            }
            end();
            same_rows("TP shared down", s, rows, so_a, so_b, s->embd);
            ds4_gpu_tensor *v[] = {x, sg_a, su_a, sm_a, so_a, sg_b, su_b, sm_b, so_b};
            for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
        }
    }
    fprintf(stderr, "V4 session rows: %s TP shared FFN slice (%u -> %u -> %u) matches one row at 2, 3, 4, 8, 9, 12 and 16 rows\n",
            s->name, s->embd, sh_rows, s->embd);
}

static void check_tp_vocab_slice(const v4_shape *s) {
    const uint32_t half = (s->vocab / 2u) & ~31u;
    const uint64_t row_bytes = (uint64_t)(s->embd / 32u) * 34u;
    for (uint32_t rank = 0; rank < 2u; rank++) {
        const uint32_t v0 = rank == 0u ? 0u : half;
        const uint32_t nv = rank == 0u ? half : s->vocab - half;
        for (size_t k = 0; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
            const uint32_t rows = g_rows[k];
            ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * s->embd, 1.0f);
            ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * nv);
            ds4_gpu_tensor *batched = poisoned((uint64_t)(RMAX + 1u) * nv);
            begin();
            for (uint32_t r = 0; r < rows; r++) {
                ds4_gpu_tensor *xv = row_of(x, r, s->embd), *ov = row_of(alone, r, nv);
                if (!ds4_gpu_matmul_q8_0_tensor(ov, g_map, g_map_bytes, (uint64_t)v0 * row_bytes, s->embd, nv, xv, 1))
                    fail("one-row TP vocab head");
                ds4_gpu_tensor_free(xv);
                ds4_gpu_tensor_free(ov);
            }
            const int ok = rows > 8u
                ? ds4_gpu_matmul_q8_0_batch_rows_tensor(batched, g_map, g_map_bytes, (uint64_t)v0 * row_bytes,
                                                        s->embd, nv, x, rows)
                : ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(batched, g_map, g_map_bytes, (uint64_t)v0 * row_bytes,
                                                               s->embd, nv, x, rows);
            if (!ok) fail("batched TP vocab head");
            end();
            same_rows("TP vocab head", s, rows, alone, batched, nv);
            ds4_gpu_tensor_free(x);
            ds4_gpu_tensor_free(alone);
            ds4_gpu_tensor_free(batched);
        }
    }
    fprintf(stderr, "V4 session rows: %s TP vocab head slice (%u -> %u/%u) matches one row at 1, 2, 3, 4, 8, 9, 12 and 16 rows\n",
            s->name, s->embd, half, s->vocab);
}

static uint64_t quant_block_bytes(uint32_t type) {
    switch (type) {
    case T_Q2_K: return 84u;
    case T_Q4_K: return 144u;
    case T_IQ2_XXS: return 66u;
    default: fail("unsupported MoE quant type"); return 0u;
    }
}

static void fill_quant_blocks(uint8_t *base, uint64_t blocks, uint32_t type) {
    const uint64_t bb = quant_block_bytes(type);
    for (uint64_t i = 0; i + 4u <= blocks * bb; i += 4u) {
        const uint32_t r = rnd32();
        memcpy(base + i, &r, 4);
    }
    for (uint64_t b = 0; b < blocks; b++) {
        uint8_t *blk = base + b * bb;
        const __fp16 d = (__fp16)(0.0005f + 0.0015f * (0.5f * rndf() + 0.5f));
        const __fp16 dm = (__fp16)(0.0002f + 0.0004f * (0.5f * rndf() + 0.5f));
        if (type == T_Q4_K) { memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2); }
        else if (type == T_Q2_K) { memcpy(blk + 80, &d, 2); memcpy(blk + 82, &dm, 2); }
        else if (type == T_IQ2_XXS) { memcpy(blk, &d, 2); }
    }
}

static void check_routed_moe_tiled_case(const char *label, uint32_t gate_type, uint32_t down_type,
                                        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                                        uint32_t ne, uint32_t k_used, float clamp) {
    const uint64_t gate_row_b = (uint64_t)(in_dim / 256u) * quant_block_bytes(gate_type);
    const uint64_t gate_exp_b = (uint64_t)mid_dim * gate_row_b;
    const uint64_t down_row_b = (uint64_t)(mid_dim / 256u) * quant_block_bytes(down_type);
    const uint64_t down_exp_b = (uint64_t)out_dim * down_row_b;
    const uint64_t gate_off = 0u;
    const uint64_t up_off = (ne * gate_exp_b + 16383u) & ~16383ull;
    const uint64_t down_off = (up_off + ne * gate_exp_b + 16383u) & ~16383ull;
    const uint64_t total = (down_off + ne * down_exp_b + 16383u) & ~16383ull;
    uint8_t *arena = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (arena == MAP_FAILED) fail("MoE arena mmap");
    fill_quant_blocks(arena + gate_off, ne * (uint64_t)mid_dim * (in_dim / 256u), gate_type);
    fill_quant_blocks(arena + up_off, ne * (uint64_t)mid_dim * (in_dim / 256u), gate_type);
    fill_quant_blocks(arena + down_off, ne * (uint64_t)out_dim * (mid_dim / 256u), down_type);
    if (!ds4_gpu_set_model_map(arena, total)) fail("MoE arena model map");

    ds4_gpu_tensor *g_tmp = ds4_gpu_tensor_alloc((uint64_t)k_used * mid_dim * sizeof(float));
    ds4_gpu_tensor *u_tmp = ds4_gpu_tensor_alloc((uint64_t)k_used * mid_dim * sizeof(float));
    ds4_gpu_tensor *m_tmp = ds4_gpu_tensor_alloc((uint64_t)(RMAX + 1u) * k_used * mid_dim * sizeof(float));
    ds4_gpu_tensor *d_tmp = ds4_gpu_tensor_alloc((uint64_t)k_used * out_dim * sizeof(float));
    if (!g_tmp || !u_tmp || !m_tmp || !d_tmp) fail("MoE scratch alloc");

    float nan_v = NAN;
    uint32_t poison;
    memcpy(&poison, &nan_v, sizeof(poison));
    float max_err = 0.0f;
    for (size_t ri = 1; ri < sizeof(g_rows) / sizeof(g_rows[0]); ri++) {
        const uint32_t rows = g_rows[ri];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * in_dim, 1.5f);
        int32_t sel_h[(RMAX + 1u) * 16];
        float wt_h[(RMAX + 1u) * 16];
        for (uint32_t r = 0; r <= RMAX; r++) {
            float sum = 0.0f;
            for (uint32_t s = 0; s < k_used; s++) {
                int32_t id;
                bool dup;
                do {
                    id = (int32_t)(rnd32() % ne);
                    dup = false;
                    for (uint32_t p = 0; p < s; p++) if (sel_h[r * k_used + p] == id) dup = true;
                } while (dup);
                sel_h[r * k_used + s] = id;
                wt_h[r * k_used + s] = 0.05f + 0.25f * (0.5f * rndf() + 0.5f);
                sum += wt_h[r * k_used + s];
            }
            for (uint32_t s = 0; s < k_used; s++) wt_h[r * k_used + s] /= sum;
        }
        ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)(RMAX + 1u) * k_used * sizeof(int32_t));
        ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)(RMAX + 1u) * k_used * sizeof(float));
        if (!sel || !wt ||
            !ds4_gpu_tensor_write(sel, 0, sel_h, (uint64_t)(RMAX + 1u) * k_used * sizeof(int32_t)) ||
            !ds4_gpu_tensor_write(wt, 0, wt_h, (uint64_t)(RMAX + 1u) * k_used * sizeof(float)))
            fail("MoE router upload");
        ds4_gpu_tensor *alone = poisoned((uint64_t)(RMAX + 1u) * out_dim);
        ds4_gpu_tensor *batched = poisoned((uint64_t)(RMAX + 1u) * out_dim);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, in_dim);
            ds4_gpu_tensor *ov = row_of(alone, r, out_dim);
            ds4_gpu_tensor *sv = ds4_gpu_tensor_view(sel, (uint64_t)r * k_used * sizeof(int32_t),
                                                     (uint64_t)k_used * sizeof(int32_t));
            ds4_gpu_tensor *wv = row_of(wt, r, k_used);
            ds4_gpu_tensor *mv = ds4_gpu_tensor_view(m_tmp, 0, (uint64_t)k_used * mid_dim * sizeof(float));
            if (!sv || !mv || !ds4_gpu_routed_moe_one_tensor(
                    ov, g_tmp, u_tmp, mv, d_tmp, arena, total, gate_off, up_off, down_off,
                    gate_type, down_type, gate_exp_b, gate_row_b, down_exp_b, down_row_b,
                    in_dim, mid_dim, out_dim, sv, wv, ne, k_used, clamp, xv, NULL, 0, false))
                fail("one-row routed MoE");
            ds4_gpu_tensor *v[] = {xv, ov, sv, wv, mv};
            for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
        }
        if (!ds4_gpu_core_moe_tiled_tensor(
                batched, m_tmp, arena, total, gate_off, up_off, down_off,
                gate_type, gate_type, down_type, in_dim, mid_dim, out_dim,
                sel, wt, ne, k_used, clamp, 0, x, rows, DS4_GPU_MOE_SUM_F32))
            fail("tiled routed MoE");
        end();
        uint32_t *wa = words_of(alone, (uint64_t)(RMAX + 1u) * out_dim);
        uint32_t *wb = words_of(batched, (uint64_t)(RMAX + 1u) * out_dim);
        for (uint32_t r = 0; r <= RMAX; r++) {
            for (uint32_t c = 0; c < out_dim; c++) {
                const uint64_t idx = (uint64_t)r * out_dim + c;
                if (r < rows) {
                    float fa, fb;
                    memcpy(&fa, &wa[idx], 4);
                    memcpy(&fb, &wb[idx], 4);
                    const float err = fabsf(fa - fb);
                    const float tol = 2e-3f * (1.0f + fabsf(fa));
                    if (err > max_err) max_err = err;
                    if (!isfinite(fa) || !isfinite(fb) || err > tol) {
                        fprintf(stderr, "FAIL %s rows=%u r=%u c=%u: ref=%g got=%g tol=%g\n",
                                label, rows, r, c, fa, fb, tol);
                        exit(1);
                    }
                } else if (wb[idx] != poison) {
                    fprintf(stderr, "FAIL %s rows=%u wrote past tail at r=%u c=%u\n", label, rows, r, c);
                    exit(1);
                }
            }
        }
        free(wa);
        free(wb);
        ds4_gpu_tensor *v[] = {x, sel, wt, alone, batched};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    ds4_gpu_tensor *t[] = {g_tmp, u_tmp, m_tmp, d_tmp};
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) ds4_gpu_tensor_free(t[i]);
    if (!ds4_gpu_set_model_map(g_map, g_map_bytes)) fail("restore Q8 model map");
    if (munmap(arena, total) != 0) fail("MoE arena munmap");
    fprintf(stderr, "V4 session rows: tiled MoE %s (%u->%u->%u, E=%u, K=%u, clamp=%.1f) matches one-row at 2, 3, 4, 8, 9, 12 and 16 rows (max_err=%.2e)\n",
            label, in_dim, mid_dim, out_dim, ne, k_used, clamp, max_err);
}

static void check_qa_kv_pair_rows(const v4_shape *s, uint64_t qa_block, uint64_t kv_block) {
    for (size_t k = 1; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * s->embd, 1.0f);
        ds4_gpu_tensor *qa_a = poisoned((uint64_t)(RMAX + 1u) * s->lora_q);
        ds4_gpu_tensor *kv_a = poisoned((uint64_t)(RMAX + 1u) * s->head_dim);
        ds4_gpu_tensor *qa_b = poisoned((uint64_t)(RMAX + 1u) * s->lora_q);
        ds4_gpu_tensor *kv_b = poisoned((uint64_t)(RMAX + 1u) * s->head_dim);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, s->embd);
            ds4_gpu_tensor *qav = row_of(qa_a, r, s->lora_q);
            ds4_gpu_tensor *kvv = row_of(kv_a, r, s->head_dim);
            if (!ds4_gpu_matmul_q8_0_tensor(qav, g_map, g_map_bytes, q8_offset(qa_block), s->embd, s->lora_q, xv, 1) ||
                !ds4_gpu_matmul_q8_0_tensor(kvv, g_map, g_map_bytes, q8_offset(kv_block), s->embd, s->head_dim, xv, 1))
                fail("one-row q_a/kv_raw");
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(qav);
            ds4_gpu_tensor_free(kvv);
        }
        if (rows > 8u) {
            if (!ds4_gpu_matmul_q8_0_batch_rows_tensor(qa_b, g_map, g_map_bytes, q8_offset(qa_block),
                                                       s->embd, s->lora_q, x, rows) ||
                !ds4_gpu_matmul_q8_0_batch_rows_tensor(kv_b, g_map, g_map_bytes, q8_offset(kv_block),
                                                       s->embd, s->head_dim, x, rows))
                fail("batch_rows q_a/kv_raw 9..16");
        } else if (!ds4_gpu_matmul_q8_0_pair_rows_tensor(qa_b, kv_b, g_map, g_map_bytes, q8_offset(qa_block),
                                                         q8_offset(kv_block), s->embd, s->lora_q, s->head_dim, x, rows)) {
            if (!ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(qa_b, g_map, g_map_bytes, q8_offset(qa_block),
                                                              s->embd, s->lora_q, x, rows) ||
                !ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(kv_b, g_map, g_map_bytes, q8_offset(kv_block),
                                                              s->embd, s->head_dim, x, rows))
                fail("fallback q_a/kv_raw rows");
        }
        end();
        same_rows("q_a pair", s, rows, qa_a, qa_b, s->lora_q);
        same_rows("kv_raw pair", s, rows, kv_a, kv_b, s->head_dim);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(qa_a);
        ds4_gpu_tensor_free(kv_a);
        ds4_gpu_tensor_free(qa_b);
        ds4_gpu_tensor_free(kv_b);
    }
    fprintf(stderr, "V4 session rows: %s q_a+kv_raw pair/batch (%u -> %u+%u) equal one row at 2, 3, 4, 8, 9, 12 and 16 rows\n",
            s->name, s->embd, s->lora_q, s->head_dim);
}

static void check_f16_comp_and_indexer_rows(const v4_shape *s) {
    const uint32_t cwidth = 2u * s->head_dim;
    const uint32_t iq_dim = 64u * 128u;
    const uint64_t comp_bytes = (uint64_t)cwidth * s->embd * sizeof(uint16_t);
    const uint64_t iq_bytes = (uint64_t)iq_dim * s->lora_q * sizeof(uint16_t);
    const uint64_t off_a = 0u;
    const uint64_t off_b = (comp_bytes + 16383u) & ~16383ull;
    const uint64_t off_iq = (off_b + comp_bytes + 16383u) & ~16383ull;
    const uint64_t total = (off_iq + iq_bytes + 16383u) & ~16383ull;
    uint8_t *arena = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (arena == MAP_FAILED) fail("F16 arena mmap");
    uint16_t *h = (uint16_t *)arena;
    for (uint64_t i = 0; i < total / 2u; i++) {
        const __fp16 v = (__fp16)(rndf() * 0.25f);
        memcpy(h + i, &v, 2);
    }
    if (!ds4_gpu_set_model_map(arena, total)) fail("F16 arena model map");
    for (size_t k = 1; k < sizeof(g_rows) / sizeof(g_rows[0]); k++) {
        const uint32_t rows = g_rows[k];
        ds4_gpu_tensor *x = random_rows((uint64_t)(RMAX + 1u) * s->embd, 1.0f);
        ds4_gpu_tensor *ca_a = poisoned((uint64_t)(RMAX + 1u) * cwidth);
        ds4_gpu_tensor *cb_a = poisoned((uint64_t)(RMAX + 1u) * cwidth);
        ds4_gpu_tensor *ca_b = poisoned((uint64_t)(RMAX + 1u) * cwidth);
        ds4_gpu_tensor *cb_b = poisoned((uint64_t)(RMAX + 1u) * cwidth);
        ds4_gpu_tensor *qrx = random_rows((uint64_t)(RMAX + 1u) * s->lora_q, 1.0f);
        ds4_gpu_tensor *iq_a = poisoned((uint64_t)(RMAX + 1u) * iq_dim);
        ds4_gpu_tensor *iq_b = poisoned((uint64_t)(RMAX + 1u) * iq_dim);
        begin();
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = row_of(x, r, s->embd);
            ds4_gpu_tensor *av = row_of(ca_a, r, cwidth), *bv = row_of(cb_a, r, cwidth);
            ds4_gpu_tensor *qv = row_of(qrx, r, s->lora_q), *iv = row_of(iq_a, r, iq_dim);
            if (!ds4_gpu_matmul_f16_pair_tensor(av, bv, arena, total, off_a, off_b, s->embd, cwidth, xv, 1) ||
                !ds4_gpu_matmul_f16_tensor(iv, arena, total, off_iq, s->lora_q, iq_dim, qv, 1))
                fail("one-row F16 comp/indexer");
            ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(av); ds4_gpu_tensor_free(bv);
            ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(iv);
        }
        for (uint32_t done = 0u; done < rows;) {
            const uint32_t c = chunk_step(rows - done);
            ds4_gpu_tensor *av = ds4_gpu_tensor_view(ca_b, (uint64_t)done * cwidth * sizeof(float),
                                                     (uint64_t)c * cwidth * sizeof(float));
            ds4_gpu_tensor *bv = ds4_gpu_tensor_view(cb_b, (uint64_t)done * cwidth * sizeof(float),
                                                     (uint64_t)c * cwidth * sizeof(float));
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)done * s->embd * sizeof(float),
                                                     (uint64_t)c * s->embd * sizeof(float));
            ds4_gpu_tensor *iv = ds4_gpu_tensor_view(iq_b, (uint64_t)done * iq_dim * sizeof(float),
                                                     (uint64_t)c * iq_dim * sizeof(float));
            ds4_gpu_tensor *qv = ds4_gpu_tensor_view(qrx, (uint64_t)done * s->lora_q * sizeof(float),
                                                     (uint64_t)c * s->lora_q * sizeof(float));
            if (!av || !bv || !xv || !iv || !qv ||
                !ds4_gpu_matmul_f16_pair_rows_tensor(av, bv, cwidth, arena, total, off_a, off_b,
                                                     s->embd, cwidth, xv, c) ||
                !ds4_gpu_matmul_f16_rows_exact_tensor(iv, iq_dim, arena, total, off_iq,
                                                      s->lora_q, iq_dim, qv, c))
                fail("batched F16 comp/indexer rows");
            ds4_gpu_tensor_free(av); ds4_gpu_tensor_free(bv); ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(iv); ds4_gpu_tensor_free(qv);
            done += c;
        }
        end();
        same_rows("F16 comp kv", s, rows, ca_a, ca_b, cwidth);
        same_rows("F16 comp gate", s, rows, cb_a, cb_b, cwidth);
        same_rows("F16 indexer q_b", s, rows, iq_a, iq_b, iq_dim);
        ds4_gpu_tensor *v[] = {x, ca_a, cb_a, ca_b, cb_b, qrx, iq_a, iq_b};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    if (!ds4_gpu_set_model_map(g_map, g_map_bytes)) fail("restore Q8 model map after F16");
    if (munmap(arena, total) != 0) fail("F16 arena munmap");
    fprintf(stderr, "V4 session rows: %s F16 compressor pair (%u -> 2x%u) and indexer q_b (%u -> %u) match scalar at 2, 3, 4, 8, 9, 12 and 16 rows\n",
            s->name, s->embd, cwidth, s->lora_q, iq_dim);
}

static void check_moe_tiled_rollback_fork(void) {
    if (!ds4_gpu_core_moe_mv_tiled_supported(T_IQ2_XXS, T_Q2_K, 256, 2, 6, 4096, 2048) ||
        !ds4_gpu_core_moe_mv_tiled_supported(T_IQ2_XXS, T_Q2_K, 256, 16, 6, 4096, 2048) ||
        !ds4_gpu_core_moe_mv_tiled_supported(T_Q4_K, T_Q4_K, 256, 8, 8, 7168, 2048) ||
        !ds4_gpu_core_moe_mv_tiled_supported(T_Q4_K, T_Q4_K, 256, 16, 8, 7168, 2048) ||
        ds4_gpu_core_moe_mv_tiled_supported(T_Q4_K, T_Q4_K, 256, 1, 8, 7168, 2048))
        fail("tiled MoE support predicate");
    const pid_t pid = fork();
    if (pid < 0) fail("fork for DS4_METAL_MOE_TILED=0 rollback");
    if (pid == 0) {
        setenv("DS4_METAL_MOE_TILED", "0", 1);
        _exit(ds4_gpu_core_moe_mv_tiled_enabled() ? 2 : 0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        fail("DS4_METAL_MOE_TILED=0 did not disable tiled MoE");
}

int main(void) {
    check_moe_tiled_rollback_fork();
    uint64_t blocks = 0;
    for (size_t i = 0; i < sizeof(g_shapes) / sizeof(g_shapes[0]); i++) {
        const uint64_t head = (uint64_t)g_shapes[i].vocab * g_shapes[i].embd / 32u;
        if (head > blocks) blocks = head;
    }
    blocks += 4096u;
    build_q8_arena(blocks);
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) fail("GPU init");
    for (size_t i = 0; i < sizeof(g_shapes) / sizeof(g_shapes[0]); i++) {
        const v4_shape *s = &g_shapes[i];
        check_q8_matvec(s, "q_a", 17, s->embd, s->lora_q);
        check_q8_matvec(s, "kv", 523, s->embd, s->head_dim);
        check_q8_matvec(s, "q_b", 1031, s->lora_q, s->head * s->head_dim);
        check_q8_matvec(s, "output head", 0, s->embd, s->vocab);
        check_attention_low(s, 2053);
        check_attention_expand(s, 4099);
        setenv("DS4_METAL_DISABLE_M5_Q8_HC_VEC", "1", 1);
        check_attention_expand(s, 4099);
        unsetenv("DS4_METAL_DISABLE_M5_Q8_HC_VEC");
        check_shared_gate_up(s, 61, 3001);
        check_shared_down(s, 509);
        check_qa_kv_pair_rows(s, 17, 523);
        check_f16_comp_and_indexer_rows(s);
        check_tp_qb_slice(s, 1031);
        check_tp_shared_slice(s, 61, 3001, 509);
        check_tp_vocab_slice(s);
    }
    check_routed_moe_tiled_case("V4 Flash IQ2_XXS+Q2_K", T_IQ2_XXS, T_Q2_K, 4096, 2048, 4096, 32, 6, 10.0f);
    check_routed_moe_tiled_case("V4 Flash Q4_K+Q4_K", T_Q4_K, T_Q4_K, 4096, 2048, 4096, 32, 6, 10.0f);
    check_routed_moe_tiled_case("V4 Flash IQ2_XXS+IQ2_XXS", T_IQ2_XXS, T_IQ2_XXS, 4096, 2048, 4096, 32, 6, 10.0f);
    check_routed_moe_tiled_case("V4 Pro Q4_K+Q4_K", T_Q4_K, T_Q4_K, 7168, 2048, 7168, 32, 8, 10.0f);
    fprintf(stderr, "V4 session rows: PASS\n");
    return 0;
}
