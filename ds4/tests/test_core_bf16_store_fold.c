#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum {
    GUARD = 64,
    MAX_ROWS = 8192,
    EMBD = 5120,
    HC = 4,
    SPLIT = 2 * HC + HC * HC,
    FF = 2304,
    LORA_Q = 1280,
    HEAD_DIM = 512,
    HEADS = 64,
    GROUPS = 8,
    GROUP_DIM = 4096,
    RANK = 1024,
    LOW = GROUPS * RANK,
    TOP_K = 512,
};

static const uint32_t POISON = 0x7fc0deadu;
static const uint32_t ROWS[] = {1, 2, 3, 4, 5, 6, 7, 8, 32, 2048, 7788, 8192};
static const char *FOLD_OFF = "DS4_METAL_DISABLE_BF16_STORE_FOLD";

static uint32_t g_rng = 0x2545f491u;
static uint32_t *g_host_a, *g_host_b;
static uint64_t g_host_words;

static float frand(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xffffffu) / 8388608.0f) - 1.0f;
}

static void need(int ok, const char *what) {
    if (!ok) {
        printf("FAIL %s\n", what);
        exit(1);
    }
}

static void host_words(uint64_t words) {
    if (words <= g_host_words) return;
    free(g_host_a);
    free(g_host_b);
    g_host_a = malloc(words * 4);
    g_host_b = malloc(words * 4);
    need(g_host_a && g_host_b, "host scratch");
    g_host_words = words;
}

static ds4_gpu_tensor *upload(const float *data, uint64_t floats) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(floats * 4);
    need(t && (!data || ds4_gpu_tensor_write(t, 0, data, floats * 4)), "input upload");
    return t;
}

static float *random_floats(uint64_t n, float scale, float bias) {
    float *v = malloc(n * 4);
    need(v != NULL, "host input");
    for (uint64_t i = 0; i < n; i++) v[i] = frand() * scale + bias;
    return v;
}

static ds4_gpu_tensor *random_tensor(uint64_t n, float scale, float bias) {
    float *v = random_floats(n, scale, bias);
    ds4_gpu_tensor *t = upload(v, n);
    free(v);
    return t;
}

static ds4_gpu_tensor *random_bf16_tensor(uint64_t n, float scale) {
    float *v = random_floats(n, scale, 0.0f);
    for (uint64_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, v + i, 4);
        bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
        memcpy(v + i, &bits, 4);
    }
    ds4_gpu_tensor *t = upload(v, n);
    free(v);
    return t;
}

typedef struct {
    ds4_gpu_tensor *buf, *view;
    uint64_t floats;
} guarded;

static guarded guarded_alloc(uint64_t floats) {
    guarded g = {ds4_gpu_tensor_alloc((floats + 2u * GUARD) * 4), NULL, floats};
    need(g.buf != NULL, "output allocation");
    g.view = ds4_gpu_tensor_view(g.buf, GUARD * 4, floats * 4);
    need(g.view != NULL, "output view");
    return g;
}

static void guarded_free(guarded *g) {
    ds4_gpu_tensor_free(g->view);
    ds4_gpu_tensor_free(g->buf);
    g->buf = g->view = NULL;
}

static void guarded_poison(guarded *g, const float *interior) {
    const uint64_t words = g->floats + 2u * GUARD;
    host_words(words);
    for (uint64_t i = 0; i < words; i++) g_host_a[i] = POISON;
    if (interior) memcpy(g_host_a + GUARD, interior, g->floats * 4);
    need(ds4_gpu_tensor_write(g->buf, 0, g_host_a, words * 4), "poison write");
}

static void guarded_compare(const char *name, uint32_t rows, const guarded *want, const guarded *got) {
    const uint64_t words = want->floats + 2u * GUARD;
    host_words(words);
    need(ds4_gpu_tensor_read(want->buf, 0, g_host_a, words * 4) &&
         ds4_gpu_tensor_read(got->buf, 0, g_host_b, words * 4), "output read");
    for (uint64_t i = 0; i < words; i++) {
        const bool guard = i < GUARD || i >= GUARD + want->floats;
        if (guard && (g_host_a[i] != POISON || g_host_b[i] != POISON)) {
            printf("FAIL %s rows=%u guard word %llu: separate pass 0x%08x, folded 0x%08x, poison 0x%08x\n",
                   name, rows, (unsigned long long)i, g_host_a[i], g_host_b[i], POISON);
            exit(1);
        }
        if (!guard && memcmp(g_host_a + i, g_host_b + i, 4) != 0) {
            printf("FAIL %s rows=%u float %llu: got 0x%08x want 0x%08x\n",
                   name, rows, (unsigned long long)(i - GUARD), g_host_b[i], g_host_a[i]);
            exit(1);
        }
    }
}

typedef int (*producer_fn)(void *ctx, int folded, ds4_gpu_tensor *out, uint32_t rows);

typedef struct {
    uint32_t fold_from, cases, folded;
    uint64_t values;
    char untaken[128];
} tally;

static void run_rows(const char *name, producer_fn fn, void *ctx, uint32_t rows, uint64_t floats,
                     const float *in_place, tally *t) {
    guarded want = guarded_alloc(floats), got = guarded_alloc(floats);
    guarded_poison(&want, in_place);
    guarded_poison(&got, in_place);

    setenv(FOLD_OFF, "1", 1);
    need(ds4_gpu_begin_commands(), "begin commands");
    int ok = fn(ctx, 0, want.view, rows) &&
             ds4_gpu_core_quantize(want.view, (uint32_t)floats, 1, DS4_GPU_ACT_BF16);
    need(ds4_gpu_end_commands() && ok, name);
    unsetenv(FOLD_OFF);

    need(ds4_gpu_begin_commands(), "begin commands");
    ds4_gpu_core_store_bf16_begin();
    ok = fn(ctx, 1, got.view, rows);
    const int taken = ds4_gpu_core_store_bf16_end();
    if (ok && !taken) ok = ds4_gpu_core_quantize(got.view, (uint32_t)floats, 1, DS4_GPU_ACT_BF16);
    need(ds4_gpu_end_commands() && ok, name);

    guarded_compare(name, rows, &want, &got);
    guarded_free(&want);
    guarded_free(&got);
    t->cases++;
    t->values += floats;
    if (taken) {
        t->folded++;
    } else if (rows >= t->fold_from) {
        printf("FAIL %s rows=%u: untaken, the producer did not round its own store\n", name, rows);
        exit(1);
    } else {
        const size_t used = strlen(t->untaken);
        snprintf(t->untaken + used, sizeof(t->untaken) - used, "%s%u", used ? ", " : "", rows);
    }
}

static void report(const char *name, const tally *t) {
    printf("PASS %s: %u row counts, %llu values bit for bit, rounded by the producer's own store in %u",
           name, t->cases, (unsigned long long)t->values, t->folded);
    if (t->untaken[0]) printf("; UNTAKEN, the separate pass, at rows %s", t->untaken);
    printf("\n");
}

static uint32_t tensor_fold_from(void) {
    return ds4_gpu_dsv41_tensor_ops_available() ? 32u : UINT32_MAX;
}

typedef struct {
    uint8_t *map;
    uint64_t bytes, cursor;
} model;

static uint64_t place(model *m, uint64_t bytes) {
    const uint64_t at = m->cursor;
    m->cursor = (at + bytes + 16383u) & ~(uint64_t)16383u;
    return at;
}

typedef struct { uint16_t d; int8_t qs[32]; } q8_block;

static void fill_q8(model *m, uint64_t off, uint32_t in, uint32_t out) {
    q8_block *b = (q8_block *)(m->map + off);
    const uint64_t n = (uint64_t)in / 32u * out;
    for (uint64_t i = 0; i < n; i++) {
        __fp16 d = (__fp16)(1.5e-3f + 2.5e-4f * (float)(i % 7u));
        memcpy(&b[i].d, &d, 2);
        for (int j = 0; j < 32; j++) b[i].qs[j] = (int8_t)(frand() * 127.0f);
    }
}

static void fill_f32(model *m, uint64_t off, uint64_t n, float scale, float bias) {
    float *f = (float *)(m->map + off);
    for (uint64_t i = 0; i < n; i++) f[i] = frand() * scale + bias;
}

typedef struct {
    model *m;
    uint64_t weight;
    uint32_t width;
    bool in_place;
    ds4_gpu_tensor *x;
} norm_ctx;

static int norm_call(void *p, int folded, ds4_gpu_tensor *out, uint32_t rows) {
    norm_ctx *c = p;
    (void)folded;
    return ds4_gpu_rms_norm_weight_rows_tensor(out, c->in_place ? out : c->x, c->m->map, c->m->bytes,
                                               c->weight, c->width, rows, 1.0e-20f);
}

static void check_norm(model *m, const char *name, uint64_t weight, uint32_t width, bool in_place) {
    norm_ctx c = {m, weight, width, in_place, NULL};
    float *host = random_floats((uint64_t)MAX_ROWS * width, 3.0f, 0.0f);
    if (!in_place) c.x = upload(host, (uint64_t)MAX_ROWS * width);
    tally t = {.fold_from = 1};
    for (unsigned r = 0; r < sizeof(ROWS) / sizeof(*ROWS); r++)
        run_rows(name, norm_call, &c, ROWS[r], (uint64_t)ROWS[r] * width, in_place ? host : NULL, &t);
    report(name, &t);
    ds4_gpu_tensor_free(c.x);
    free(host);
}

typedef struct {
    ds4_gpu_tensor *residual, *pre, *split, *block, *a, *b;
} hc_ctx;

static int weighted_sum_call(void *p, int folded, ds4_gpu_tensor *out, uint32_t rows) {
    hc_ctx *c = p;
    (void)folded; (void)rows;
    return ds4_gpu_hc_weighted_sum_tensor(out, c->residual, c->pre, EMBD, HC);
}

static int weighted_sum_split_call(void *p, int folded, ds4_gpu_tensor *out, uint32_t rows) {
    hc_ctx *c = p;
    (void)folded; (void)rows;
    return ds4_gpu_hc_weighted_sum_split_tensor(out, c->residual, c->split, EMBD, HC);
}

static int expand_call(void *p, int folded, ds4_gpu_tensor *out, uint32_t rows) {
    hc_ctx *c = p;
    (void)folded; (void)rows;
    return ds4_gpu_hc_expand_split_tensor(out, c->block, c->residual, c->split, EMBD, HC);
}

static int add_call(void *p, int folded, ds4_gpu_tensor *out, uint32_t rows) {
    hc_ctx *c = p;
    (void)folded;
    return ds4_gpu_add_tensor(out, c->a, c->b, rows * EMBD);
}

static int swiglu_call(void *p, int folded, ds4_gpu_tensor *out, uint32_t rows) {
    hc_ctx *c = p;
    (void)folded;
    return ds4_gpu_swiglu_tensor(out, c->a, c->b, rows * FF, 10.0f, 1.0f);
}

static void check_rows_producer(const char *name, producer_fn fn, hc_ctx *c, uint32_t width) {
    tally t = {.fold_from = 1};
    for (unsigned r = 0; r < sizeof(ROWS) / sizeof(*ROWS); r++)
        run_rows(name, fn, c, ROWS[r], (uint64_t)ROWS[r] * width, NULL, &t);
    report(name, &t);
}

static void check_hc_and_elementwise(void) {
    hc_ctx c = {0};
    c.residual = random_tensor((uint64_t)MAX_ROWS * HC * EMBD, 2.0f, 0.0f);
    c.pre = random_tensor((uint64_t)MAX_ROWS * HC, 0.5f, 0.5f);
    c.split = random_tensor((uint64_t)MAX_ROWS * SPLIT, 0.5f, 0.5f);
    c.block = random_bf16_tensor((uint64_t)MAX_ROWS * EMBD, 2.0f);
    check_rows_producer("hc weighted sum (5120 x 4 -> 5120)", weighted_sum_call, &c, EMBD);
    check_rows_producer("hc weighted sum, split (5120 x 4 -> 5120)", weighted_sum_split_call, &c, EMBD);
    check_rows_producer("hc expand, split (5120 -> 5120 x 4)", expand_call, &c, EMBD * HC);

    const uint64_t n = (uint64_t)MAX_ROWS * EMBD;
    float *a = random_floats(n, 4.0f, 0.0f), *b = random_floats(n, 4.0f, 0.0f);
    static const uint32_t edges[] = {
        0x3f808000u, 0x3f818000u, 0xbf808000u, 0x3f80ffffu, 0x7f7fffffu, 0x7f7f8000u, 0x7f800000u,
        0xff800000u, 0x7fc00001u, 0x00000001u, 0x80008000u, 0x00018000u, 0x80000000u, 0x00000000u,
    };
    for (uint64_t i = 0, e = 0; i < n; i += 997u, e++) {
        memcpy(a + i, &edges[e % (sizeof(edges) / sizeof(*edges))], 4);
        b[i] = 0.0f;
    }
    c.a = upload(a, n);
    c.b = upload(b, n);
    check_rows_producer("add, routed + shared (5120, rounding edges)", add_call, &c, EMBD);
    ds4_gpu_tensor_free(c.a);
    ds4_gpu_tensor_free(c.b);
    free(a);
    free(b);
    c.a = random_tensor((uint64_t)MAX_ROWS * FF, 12.0f, 0.0f);
    c.b = random_tensor((uint64_t)MAX_ROWS * FF, 12.0f, 0.0f);
    check_rows_producer("swiglu, shared mid (2304, clamp 10)", swiglu_call, &c, FF);
    ds4_gpu_tensor *all[] = {c.residual, c.pre, c.split, c.block, c.a, c.b};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
}

typedef struct {
    model *m;
    uint64_t weight;
    uint32_t in, out;
    ds4_gpu_tensor *x;
} matmul_ctx;

static int matmul_call(void *p, int folded, ds4_gpu_tensor *out, uint32_t rows) {
    matmul_ctx *c = p;
    (void)folded;
    return ds4_gpu_matmul_q8_0_tensor(out, c->m->map, c->m->bytes, c->weight, c->in, c->out, c->x, rows);
}

static void check_matmul(model *m, const char *name, uint64_t weight, uint32_t in, uint32_t out) {
    matmul_ctx c = {m, weight, in, out, random_tensor((uint64_t)MAX_ROWS * in, 0.5f, 0.0f)};
    tally t = {.fold_from = tensor_fold_from()};
    for (unsigned r = 0; r < sizeof(ROWS) / sizeof(*ROWS); r++)
        run_rows(name, matmul_call, &c, ROWS[r], (uint64_t)ROWS[r] * out, NULL, &t);
    report(name, &t);
    ds4_gpu_tensor_free(c.x);
}

typedef struct {
    model *m;
    uint64_t out_a, out_b;
    ds4_gpu_tensor *heads;
    guarded low[2];
} attn_out_ctx;

static int attn_out_call(void *p, int folded, ds4_gpu_tensor *out, uint32_t rows) {
    attn_out_ctx *c = p;
    return ds4_gpu_dsv41_attention_output_batch(out, c->low[folded].view, c->m->map, c->m->bytes,
                                                c->out_a, c->out_b, c->heads, rows);
}

static void check_attention_output(model *m, uint64_t out_a, uint64_t out_b) {
    const char *name = "attention output, low (8 x 4096 -> 8192) and out_b (8192 -> 5120)";
    attn_out_ctx c = {m, out_a, out_b, random_tensor((uint64_t)MAX_ROWS * GROUPS * GROUP_DIM, 0.25f, 0.0f), {{0}}};
    tally t = {.fold_from = tensor_fold_from()};
    for (unsigned r = 0; r < sizeof(ROWS) / sizeof(*ROWS); r++) {
        const uint32_t rows = ROWS[r];
        for (int i = 0; i < 2; i++) {
            c.low[i] = guarded_alloc((uint64_t)rows * LOW);
            guarded_poison(&c.low[i], NULL);
        }
        run_rows(name, attn_out_call, &c, rows, (uint64_t)rows * EMBD, NULL, &t);
        guarded_compare("attention output low", rows, &c.low[0], &c.low[1]);
        for (int i = 0; i < 2; i++) guarded_free(&c.low[i]);
    }
    report(name, &t);
    ds4_gpu_tensor_free(c.heads);
}

enum { ATTN_RAW, ATTN_MIXED, ATTN_INDEXED };

typedef struct {
    model *m;
    uint64_t sinks;
    int kind;
    uint32_t start, ratio;
    ds4_gpu_tensor *q, *raw, *comp, *topk;
} attn_ctx;

static uint32_t attn_past(const attn_ctx *c) {
    return c->start < 127u ? c->start : 127u;
}

static uint32_t attn_comp(const attn_ctx *c, uint32_t rows) {
    return c->kind == ATTN_RAW ? 0u : (c->start + rows) / c->ratio;
}

static int attn_call(void *p, int folded, ds4_gpu_tensor *out, uint32_t rows) {
    attn_ctx *c = p;
    (void)folded;
    const uint32_t n_raw = attn_past(c) + rows, n_comp = attn_comp(c, rows);
    if (c->kind == ATTN_RAW)
        return ds4_gpu_attention_decode_raw_batch_heads_tensor(out, c->m->map, c->m->bytes, c->sinks, c->q, c->raw,
            rows, c->start, n_raw, n_raw, 0, 128, HEADS, HEAD_DIM);
    if (c->kind == ATTN_MIXED)
        return ds4_gpu_attention_decode_mixed_batch_heads_tensor(out, c->m->map, c->m->bytes, c->sinks, c->q, c->raw,
            c->comp, DS4_GPU_COMP_KV_F16, NULL, 0, rows, c->start, n_raw, n_raw, 0, n_comp, 128, c->ratio,
            HEADS, HEAD_DIM);
    return ds4_gpu_attention_indexed_mixed_batch_heads_tensor(out, c->m->map, c->m->bytes, c->sinks, c->q, c->raw,
        c->comp, DS4_GPU_COMP_KV_F16, c->topk, rows, c->start, n_raw, n_raw, 0, n_comp, TOP_K, 128, c->ratio,
        HEADS, HEAD_DIM);
}

static void check_attention(model *m, uint64_t sinks, const char *name, int kind, uint32_t start, uint32_t ratio,
                            bool quality) {
    attn_ctx c = {m, sinks, kind, start, ratio, NULL, NULL, NULL, NULL};
    const uint32_t n_raw = attn_past(&c) + MAX_ROWS, n_comp = attn_comp(&c, MAX_ROWS);
    c.q = random_tensor((uint64_t)MAX_ROWS * HEADS * HEAD_DIM, 0.25f, 0.0f);
    c.raw = random_tensor((uint64_t)n_raw * HEAD_DIM, 0.25f, 0.0f);
    if (kind != ATTN_RAW) {
        __fp16 *h = malloc((uint64_t)n_comp * HEAD_DIM * 2);
        need(h != NULL, "comp rows");
        for (uint64_t i = 0; i < (uint64_t)n_comp * HEAD_DIM; i++) h[i] = (__fp16)(frand() * 0.25f);
        c.comp = ds4_gpu_tensor_alloc((uint64_t)n_comp * HEAD_DIM * 2);
        need(c.comp && ds4_gpu_tensor_write(c.comp, 0, h, (uint64_t)n_comp * HEAD_DIM * 2), "comp upload");
        free(h);
    }
    if (kind == ATTN_INDEXED) {
        int32_t *ids = malloc((uint64_t)MAX_ROWS * TOP_K * 4);
        need(ids != NULL, "top-k ids");
        for (uint32_t t = 0; t < MAX_ROWS; t++) {
            const uint32_t visible = (start + t + 1u) / ratio;
            for (uint32_t j = 0; j < TOP_K; j++)
                ids[(uint64_t)t * TOP_K + j] = j % 31u == 7u ? -1 :
                    (int32_t)((j * 2654435761u + t * 40503u) % (visible > 1u ? visible : 1u));
        }
        c.topk = ds4_gpu_tensor_alloc((uint64_t)MAX_ROWS * TOP_K * 4);
        need(c.topk && ds4_gpu_tensor_write(c.topk, 0, ids, (uint64_t)MAX_ROWS * TOP_K * 4), "top-k upload");
        free(ids);
    }
    ds4_gpu_set_quality(quality);
    tally t = {.fold_from = kind == ATTN_INDEXED ? 2u : 1u};
    for (unsigned r = 0; r < sizeof(ROWS) / sizeof(*ROWS); r++)
        run_rows(name, attn_call, &c, ROWS[r], (uint64_t)ROWS[r] * HEADS * HEAD_DIM, NULL, &t);
    ds4_gpu_set_quality(false);
    report(name, &t);
    ds4_gpu_tensor *all[] = {c.q, c.raw, c.comp, c.topk};
    for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
}

int main(void) {
    need(ds4_gpu_init(), "GPU initialization");
    unsetenv(FOLD_OFF);
    setenv("DS4_METAL_V4_ATTN_NAX", "0", 1);
    ds4_gpu_set_quality(false);

    model m = {0};
    const uint64_t norm5120 = place(&m, EMBD * 4), norm1280 = place(&m, LORA_Q * 4);
    const uint64_t norm512 = place(&m, HEAD_DIM * 4), sinks = place(&m, HEADS * 4);
    const uint64_t q_a = place(&m, (uint64_t)EMBD / 32 * 34 * LORA_Q);
    const uint64_t kv = place(&m, (uint64_t)EMBD / 32 * 34 * HEAD_DIM);
    const uint64_t gate = place(&m, (uint64_t)EMBD / 32 * 34 * FF);
    const uint64_t down = place(&m, (uint64_t)FF / 32 * 34 * EMBD);
    const uint64_t out_a = place(&m, (uint64_t)GROUP_DIM / 32 * 34 * LOW);
    const uint64_t out_b = place(&m, (uint64_t)LOW / 32 * 34 * EMBD);
    m.bytes = (m.cursor + (uint64_t)getpagesize() - 1u) / (uint64_t)getpagesize() * (uint64_t)getpagesize();
    need(posix_memalign((void **)&m.map, (size_t)getpagesize(), m.bytes) == 0, "model allocation");
    memset(m.map, 0, m.bytes);
    fill_f32(&m, norm5120, EMBD, 0.5f, 1.0f);
    fill_f32(&m, norm1280, LORA_Q, 0.5f, 1.0f);
    fill_f32(&m, norm512, HEAD_DIM, 0.5f, 1.0f);
    fill_f32(&m, sinks, HEADS, 1.0f, 0.0f);
    fill_q8(&m, q_a, EMBD, LORA_Q);
    fill_q8(&m, kv, EMBD, HEAD_DIM);
    fill_q8(&m, gate, EMBD, FF);
    fill_q8(&m, down, FF, EMBD);
    fill_q8(&m, out_a, GROUP_DIM, LOW);
    fill_q8(&m, out_b, LOW, EMBD);
    need(ds4_gpu_set_model_map(m.map, m.bytes), "model map");

    printf("BF16 store fold: each producer's own rounded store against the producer and the separate pass\n");
    check_norm(&m, "rms norm, attn/ffn (5120)", norm5120, EMBD, false);
    check_norm(&m, "rms norm in place, q_a (1280)", norm1280, LORA_Q, true);
    check_norm(&m, "rms norm in place, kv (512)", norm512, HEAD_DIM, true);
    check_hc_and_elementwise();
    check_matmul(&m, "Q8_0 matmul, q_a (5120 -> 1280)", q_a, EMBD, LORA_Q);
    check_matmul(&m, "Q8_0 matmul, kv (5120 -> 512)", kv, EMBD, HEAD_DIM);
    check_matmul(&m, "Q8_0 matmul, shared gate/up (5120 -> 2304)", gate, EMBD, FF);
    check_matmul(&m, "Q8_0 matmul, shared down (2304 -> 5120)", down, FF, EMBD);
    check_attention_output(&m, out_a, out_b);
    check_attention(&m, sinks, "attention heads, raw window (64 x 512)", ATTN_RAW, 300u, 4u, false);
    check_attention(&m, sinks, "attention heads, mixed (64 x 512, ratio 128)", ATTN_MIXED, 1000u, 128u, false);
    check_attention(&m, sinks, "attention heads, indexed (64 x 512, ratio 4)", ATTN_INDEXED, 4096u, 4u, false);
    check_attention(&m, sinks, "attention heads, indexed, eight-head kernel", ATTN_INDEXED, 4096u, 4u, true);
    printf("all BF16 store fold tests passed\n");
    free(g_host_a);
    free(g_host_b);
    free(m.map);
    return 0;
}
