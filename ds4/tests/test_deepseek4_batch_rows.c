#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum { RMAX = 8, N_HC = 4, SPLIT = 2 * N_HC + N_HC * N_HC };

typedef struct {
    const char *name;
    uint32_t embd, lora_q, head, head_dim, out_group, lora_o, ff, vocab;
} v4_shape;

static const v4_shape g_shapes[] = {
    {"V4 Flash", 4096, 1024, 64, 512, 8, 1024, 2048, 129280},
    {"V4 Pro", 7168, 1536, 128, 512, 16, 1024, 3072, 129280},
};

static const uint32_t g_rows[] = {1, 2, 3, 4, 8};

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
        if (!ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(batched, g_map, g_map_bytes, q8_offset(weight_block),
                                                          in, out, x, rows))
            fail("Q8_0 decode rows");
        end();
        same_rows(what, s, rows, alone, batched, out);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    fprintf(stderr, "V4 session rows: %s %s (%u -> %u) equal one row at a time at 1, 2, 3, 4 and 8 rows\n",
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
        if (!ds4_gpu_attention_output_low_q8_decode_rows_tensor(batched, g_map, g_map_bytes,
                                                                q8_offset(weight_block), group_dim, s->lora_o,
                                                                s->out_group, heads, rows))
            fail("attention output low decode rows");
        end();
        same_rows("attention output a", s, rows, alone, batched, low_w);
        ds4_gpu_tensor_free(heads);
        ds4_gpu_tensor_free(alone);
        ds4_gpu_tensor_free(batched);
    }
    fprintf(stderr, "V4 session rows: %s attention output a (%u groups, %u -> %u) equal one row at a time "
            "at 1, 2, 3, 4 and 8 rows\n", s->name, s->out_group, group_dim, s->lora_o);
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
        if (!ds4_gpu_matmul_q8_0_hc_expand_decode_rows_tensor(batched_hc, batched_block, g_map, g_map_bytes,
                                                              q8_offset(weight_block), in, s->embd, low, res,
                                                              split, s->embd, N_HC, rows))
            fail("attention output b HC expand decode rows");
        end();
        same_rows("attention output b block", s, rows, alone_block, batched_block, s->embd);
        same_rows("attention output b HC stream", s, rows, alone_hc, batched_hc, hc_w);
        ds4_gpu_tensor *v[] = {low, res, split, alone_hc, alone_block, batched_hc, batched_block};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    fprintf(stderr, "V4 session rows: %s attention output b and its HC expand (%u -> %u) equal one row at a "
            "time at 1, 2, 3, 4 and 8 rows\n", s->name, in, s->embd);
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
        if (!ds4_gpu_shared_gate_up_swiglu_q8_0_decode_rows_tensor(batched[0], batched[1], batched[2], g_map,
                                                                   g_map_bytes, q8_offset(gate_block),
                                                                   q8_offset(up_block), s->embd, s->ff, x, rows,
                                                                   10.0f))
            fail("shared gate/up decode rows");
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
    fprintf(stderr, "V4 session rows: %s shared gate, up and SwiGLU (%u -> %u) equal one row at a time at 1, 2, "
            "3, 4 and 8 rows\n", s->name, s->embd, s->ff);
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
        if (!ds4_gpu_shared_down_hc_expand_decode_rows_tensor(batched_hc, batched_out, g_map, g_map_bytes,
                                                              q8_offset(weight_block), s->ff, s->embd, mid,
                                                              routed, res, split, s->embd, N_HC, rows))
            fail("shared down HC expand decode rows");
        end();
        same_rows("shared down", s, rows, alone_out, batched_out, s->embd);
        same_rows("shared down HC stream", s, rows, alone_hc, batched_hc, hc_w);
        ds4_gpu_tensor *v[] = {mid, routed, res, split, alone_hc, alone_out, batched_hc, batched_out};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
    }
    fprintf(stderr, "V4 session rows: %s shared down and its HC expand (%u -> %u) equal one row at a time at 1, "
            "2, 3, 4 and 8 rows\n", s->name, s->ff, s->embd);
}

int main(void) {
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
    }
    fprintf(stderr, "V4 session rows: PASS\n");
    return 0;
}
